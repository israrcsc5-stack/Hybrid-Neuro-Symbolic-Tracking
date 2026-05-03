"""
Association Module for Aerial MOT
Provides cost matrix computation and Hungarian assignment for track-detection matching.
"""

import numpy as np
from typing import Tuple, List, Optional
from scipy.optimize import linear_sum_assignment

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.geometry import obb_iou, obb_distance


def compute_iou_cost_matrix(
    tracks: list,
    detections: list,
    use_predicted: bool = True,
    max_distance_factor: float = 3.0,  # Max distance = factor * bbox diagonal
) -> np.ndarray:
    """
    Compute IoU-based cost matrix for track-detection association.
    
    This function creates a cost matrix where each entry (i, j) represents the cost
    of assigning detection j to track i. The cost is computed as 1 minus the IoU 
    (Intersection over Union) between the track's bounding box and the detection.
    A lower cost indicates a better match.
    
    Distance gating is applied to prevent ID swaps - matches that are too far
    apart are given infinite cost regardless of IoU.
    
    Args:
        tracks: List of Track objects
        detections: List of detections, each containing 'corners' or 'bbox' key
        use_predicted: If True, use Kalman-predicted positions for tracks
        max_distance_factor: Maximum distance as factor of bbox diagonal
    
    Returns:
        Cost matrix of shape (num_tracks, num_detections) where values are in [0, 1].
        Lower values indicate better matches.
    """
    num_tracks = len(tracks)
    num_detections = len(detections)
    
    if num_tracks == 0 or num_detections == 0:
        return np.zeros((num_tracks, num_detections))
    
    cost_matrix = np.ones((num_tracks, num_detections))
    
    for i, track in enumerate(tracks):
        # Get track bbox (cx, cy, w, h, angle)
        track_bbox = track.bbox
        track_cx, track_cy = track_bbox[0], track_bbox[1]
        track_w, track_h = track_bbox[2], track_bbox[3]
        track_diag = np.sqrt(track_w**2 + track_h**2)
        
        for j, det in enumerate(detections):
            # Get detection bbox
            if 'bbox' in det:
                det_bbox = det['bbox']
                # Handle both numpy array and tuple
                if hasattr(det_bbox, '__len__'):
                    det_cx, det_cy = float(det_bbox[0]), float(det_bbox[1])
                    det_w, det_h = float(det_bbox[2]), float(det_bbox[3])
                else:
                    continue
            elif 'corners' in det and det['corners'] is not None:
                corners = det['corners']
                det_cx = np.mean(corners[:, 0])
                det_cy = np.mean(corners[:, 1])
                edge1 = np.linalg.norm(corners[1] - corners[0])
                edge2 = np.linalg.norm(corners[3] - corners[0])
                det_w, det_h = max(edge1, edge2), min(edge1, edge2)
            else:
                continue
            
            # DISTANCE GATING: Prevent matches that are too far apart
            det_diag = np.sqrt(det_w**2 + det_h**2)
            avg_diag = (track_diag + det_diag) / 2
            max_distance = max_distance_factor * max(avg_diag, 50.0)  # Min 50 pixels
            
            distance = np.sqrt((track_cx - det_cx)**2 + (track_cy - det_cy)**2)
            
            if distance > max_distance:
                # Too far - make cost very high to prevent matching
                cost_matrix[i, j] = 1e6
                continue
            
            # Compute axis-aligned IoU
            # Convert to xyxy format
            t_x1 = track_cx - track_w / 2
            t_y1 = track_cy - track_h / 2
            t_x2 = track_cx + track_w / 2
            t_y2 = track_cy + track_h / 2
            
            d_x1 = det_cx - det_w / 2
            d_y1 = det_cy - det_h / 2
            d_x2 = det_cx + det_w / 2
            d_y2 = det_cy + det_h / 2
            
            # Intersection
            inter_x1 = max(t_x1, d_x1)
            inter_y1 = max(t_y1, d_y1)
            inter_x2 = min(t_x2, d_x2)
            inter_y2 = min(t_y2, d_y2)
            
            inter_w = max(0, inter_x2 - inter_x1)
            inter_h = max(0, inter_y2 - inter_y1)
            inter_area = inter_w * inter_h
            
            # Union
            track_area = track_w * track_h
            det_area = det_w * det_h
            union_area = track_area + det_area - inter_area
            
            if union_area > 0:
                iou = inter_area / union_area
            else:
                iou = 0.0
            
            # Add distance penalty to IoU cost (smaller = better)
            # Normalize distance penalty to [0, 0.3] range
            distance_penalty = min(0.3, distance / max_distance * 0.3)
            
            cost_matrix[i, j] = (1.0 - iou) + distance_penalty
    
    return cost_matrix


def compute_motion_cost_matrix(
    tracks: list,
    detections: list,
    max_distance: float = 100.0,
) -> np.ndarray:
    """
    Compute motion-based cost matrix using Kalman filter predictions.
    
    This cost matrix measures how well each detection matches the predicted position
    of each track based on Kalman filter motion modeling. The cost is the normalized
    Euclidean distance between the predicted track position and the detection position.
    Distances larger than max_distance are capped at 1.0 (maximum cost).
    
    Motion-based association is particularly valuable when IoU alone is insufficient.
    This can happen when objects are small (low IoU even for correct matches) or when
    objects are moving fast (position change causes low IoU with previous frame).
    By predicting where objects should be based on their velocity, we can maintain
    associations even through significant position changes.
    
    Args:
        tracks: List of Track objects with Kalman filters
        detections: List of detections with 'bbox' or position information
        max_distance: Maximum distance for normalization (pixels)
    
    Returns:
        Cost matrix of shape (num_tracks, num_detections) where values are in [0, 1].
        A value of 0 means the detection is exactly at the predicted position.
        A value of 1 means the detection is at or beyond max_distance from prediction.
    """
    num_tracks = len(tracks)
    num_detections = len(detections)
    
    if num_tracks == 0 or num_detections == 0:
        return np.zeros((num_tracks, num_detections))
    
    cost_matrix = np.ones((num_tracks, num_detections))
    
    for i, track in enumerate(tracks):
        # Get predicted position (already predicted in the tracking loop)
        pred_x, pred_y = track.get_position()
        
        for j, det in enumerate(detections):
            # Get detection position
            if 'bbox' in det:
                det_x, det_y = det['bbox'][0], det['bbox'][1]
            elif 'corners' in det:
                corners = det['corners']
                det_x = np.mean(corners[:, 0])
                det_y = np.mean(corners[:, 1])
            else:
                continue
            
            # Compute Euclidean distance
            distance = np.sqrt((pred_x - det_x)**2 + (pred_y - det_y)**2)
            
            # Normalize to [0, 1]
            cost_matrix[i, j] = min(distance / max_distance, 1.0)
    
    return cost_matrix


def compute_combined_cost_matrix(
    tracks: list,
    detections: list,
    iou_weight: float = 0.5,
    motion_weight: float = 0.3,
    size_weight: float = 0.2,
    max_distance: float = 100.0,
) -> np.ndarray:
    """
    Compute a combined cost matrix using multiple cues for robust association.
    
    This function creates a weighted combination of different cost metrics to
    achieve more reliable track-detection association. The combination of IoU,
    motion prediction, and size similarity provides robustness against various
    challenging scenarios. When one cue fails (for example, IoU fails for fast-moving
    objects), other cues can still maintain the correct association.
    
    The weights should sum to approximately 1.0 for interpretability, though
    this is not strictly required. Higher weights give more importance to that
    particular cue. Typical configurations give most weight to IoU (the most
    reliable cue for stationary or slow objects) with motion and size as supporting
    cues that help in challenging cases.
    
    Args:
        tracks: List of Track objects
        detections: List of detections
        iou_weight: Weight for IoU-based cost
        motion_weight: Weight for motion-based cost
        size_weight: Weight for size similarity cost
        max_distance: Maximum distance for motion cost normalization
    
    Returns:
        Combined cost matrix of shape (num_tracks, num_detections)
    """
    num_tracks = len(tracks)
    num_detections = len(detections)
    
    if num_tracks == 0 or num_detections == 0:
        return np.zeros((num_tracks, num_detections))
    
    # Compute individual cost matrices
    iou_cost = compute_iou_cost_matrix(tracks, detections)
    motion_cost = compute_motion_cost_matrix(tracks, detections, max_distance)
    size_cost = compute_size_cost_matrix(tracks, detections)
    
    # Weighted combination
    combined = (iou_weight * iou_cost + 
                motion_weight * motion_cost + 
                size_weight * size_cost)
    
    return combined


def compute_size_cost_matrix(
    tracks: list,
    detections: list,
) -> np.ndarray:
    """
    Compute size similarity cost matrix.
    
    This cost matrix measures how similar the sizes of tracks and detections are.
    Size similarity is computed as the ratio of the smaller area to the larger area,
    which ranges from 0 (identical size) to 1 (completely different size). This
    helps prevent incorrect associations between objects of different sizes, which
    is particularly useful when multiple vehicles of different types (bikes, cars,
    buses) are in close proximity.
    
    Args:
        tracks: List of Track objects
        detections: List of detections
    
    Returns:
        Cost matrix of shape (num_tracks, num_detections)
    """
    num_tracks = len(tracks)
    num_detections = len(detections)
    
    if num_tracks == 0 or num_detections == 0:
        return np.zeros((num_tracks, num_detections))
    
    cost_matrix = np.ones((num_tracks, num_detections))
    
    for i, track in enumerate(tracks):
        track_w, track_h = track.get_size()
        track_area = track_w * track_h
        
        for j, det in enumerate(detections):
            if 'bbox' in det:
                det_w, det_h = det['bbox'][2], det['bbox'][3]
            elif 'corners' in det:
                # Compute size from corners
                corners = det['corners']
                edge1 = np.linalg.norm(corners[1] - corners[0])
                edge2 = np.linalg.norm(corners[3] - corners[0])
                det_w, det_h = max(edge1, edge2), min(edge1, edge2)
            else:
                continue
            
            det_area = det_w * det_h
            
            # Size similarity: 1 - (min_area / max_area)
            if track_area > 0 and det_area > 0:
                size_sim = min(track_area, det_area) / max(track_area, det_area)
                cost_matrix[i, j] = 1.0 - size_sim
    
    return cost_matrix


def hungarian_assignment(
    cost_matrix: np.ndarray,
    cost_threshold: float = 0.6,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Perform Hungarian (optimal) assignment with cost threshold gating.
    
    This function solves the linear assignment problem to find the optimal 
    one-to-one matching between tracks and detections that minimizes total cost.
    The Hungarian algorithm guarantees an optimal solution in O(n³) time, making
    it suitable for real-time tracking with moderate numbers of objects.
    
    A cost threshold is applied after assignment to reject matches that are
    too expensive. Even if the Hungarian algorithm assigns a track to a detection,
    we reject that assignment if the cost exceeds the threshold. This prevents
    clearly incorrect associations that might occur when there are more tracks
    or detections than valid matches.
    
    The function returns three lists: matched pairs, unmatched track indices,
    and unmatched detection indices. Unmatched tracks may need to be predicted
    (maintained through occlusion) and unmatched detections may initialize
    new tracks.
    
    Args:
        cost_matrix: Cost matrix of shape (num_tracks, num_detections)
        cost_threshold: Maximum cost for a valid assignment
    
    Returns:
        Tuple containing:
        - matches: List of (track_idx, detection_idx) pairs
        - unmatched_tracks: List of track indices not matched to any detection
        - unmatched_detections: List of detection indices not matched to any track
    
    Example:
        >>> matches, unmatched_t, unmatched_d = hungarian_assignment(cost_matrix)
        >>> for track_idx, det_idx in matches:
        ...     tracks[track_idx].update(detections[det_idx])
    """
    num_tracks, num_detections = cost_matrix.shape
    
    if num_tracks == 0:
        return [], [], list(range(num_detections))
    
    if num_detections == 0:
        return [], list(range(num_tracks)), []
    
    # Use scipy's linear_sum_assignment (Hungarian algorithm)
    # It returns row indices and column indices of optimal assignment
    row_indices, col_indices = linear_sum_assignment(cost_matrix)
    
    # Extract matches and apply threshold
    matches = []
    unmatched_tracks = set(range(num_tracks))
    unmatched_detections = set(range(num_detections))
    
    for track_idx, det_idx in zip(row_indices, col_indices):
        if cost_matrix[track_idx, det_idx] <= cost_threshold:
            matches.append((int(track_idx), int(det_idx)))
            unmatched_tracks.discard(track_idx)
            unmatched_detections.discard(det_idx)
    
    return matches, list(unmatched_tracks), list(unmatched_detections)


def cascade_matching(
    tracks: list,
    detections: list,
    cost_threshold: float = 0.7,
    max_age_levels: int = 3,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Perform cascade matching prioritizing recently seen tracks.
    
    Cascade matching, introduced in DeepSORT, gives priority to tracks that were
    recently detected over tracks that have been missing for longer. The intuition
    is that recently-seen tracks have more reliable state estimates and should get
    first choice of detections. Tracks that have been occluded longer have more
    uncertain states and may need to accept less optimal matches or remain unmatched.
    
    This approach helps maintain correct associations when multiple tracks compete
    for the same detection. By letting well-tracked objects match first, we reduce
    the chance that an occluded track "steals" a detection from an active track.
    
    The matching is performed in age levels, where level 0 contains tracks seen in
    the current frame, level 1 contains tracks missed for 1 frame, and so on. Each
    level matches only with detections not yet claimed by previous levels.
    
    Args:
        tracks: List of Track objects
        detections: List of detections
        cost_threshold: Maximum cost for valid assignment
        max_age_levels: Number of age levels for cascade (older tracks are grouped)
    
    Returns:
        Same as hungarian_assignment: (matches, unmatched_tracks, unmatched_detections)
    """
    if len(tracks) == 0 or len(detections) == 0:
        return [], list(range(len(tracks))), list(range(len(detections)))
    
    # Group tracks by time since last update
    track_groups = [[] for _ in range(max_age_levels)]
    for i, track in enumerate(tracks):
        age_level = min(track.time_since_update, max_age_levels - 1)
        track_groups[age_level].append(i)
    
    matches = []
    unmatched_detections = list(range(len(detections)))
    unmatched_tracks = []
    
    # Match each age level in order
    for level, track_indices in enumerate(track_groups):
        if len(track_indices) == 0 or len(unmatched_detections) == 0:
            unmatched_tracks.extend(track_indices)
            continue
        
        # Get subset of tracks for this level
        level_tracks = [tracks[i] for i in track_indices]
        
        # Get subset of detections still available
        level_dets = [detections[i] for i in unmatched_detections]
        
        # Compute cost matrix for this subset
        cost_matrix = compute_iou_cost_matrix(level_tracks, level_dets)
        
        # Run Hungarian assignment
        level_matches, level_unmatched_t, level_unmatched_d = hungarian_assignment(
            cost_matrix, cost_threshold
        )
        
        # Map back to original indices
        for t_local, d_local in level_matches:
            t_global = track_indices[t_local]
            d_global = unmatched_detections[d_local]
            matches.append((t_global, d_global))
        
        for t_local in level_unmatched_t:
            unmatched_tracks.append(track_indices[t_local])
        
        # Update remaining detections (remove matched ones)
        matched_d_local = set(d_local for _, d_local in level_matches)
        unmatched_detections = [
            unmatched_detections[i] 
            for i in range(len(unmatched_detections)) 
            if i not in matched_d_local
        ]
    
    return matches, unmatched_tracks, unmatched_detections


def _bbox_to_corners(
    cx: float, 
    cy: float, 
    w: float, 
    h: float, 
    angle: float
) -> np.ndarray:
    """Convert bbox parameters to corner points."""
    hw, hh = w / 2, h / 2
    
    corners_local = np.array([
        [-hw, -hh],
        [hw, -hh],
        [hw, hh],
        [-hw, hh]
    ])
    
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rot_matrix = np.array([
        [cos_a, -sin_a],
        [sin_a, cos_a]
    ])
    
    corners = corners_local @ rot_matrix.T + np.array([cx, cy])
    return corners
