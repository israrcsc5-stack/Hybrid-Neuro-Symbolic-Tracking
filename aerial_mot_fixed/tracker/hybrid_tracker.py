"""
Enhanced Hybrid Tracker for Aerial MOT - Version 5 (FIXED)
Completely rewritten with proven logic from Mahjong tracker.

Key Fixes in this version:
1. Motion-assisted matching with fallback (from Mahjong tracker)
2. MUCH more lenient thresholds for ID persistence
3. Grace period handling for brief detection gaps
4. Proper missed counter (not time_since_update)
5. Immediate lost bank storage when tracks deleted
6. Detection caching for accurate OBB visualization
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path
import time
from collections import deque
from scipy.optimize import linear_sum_assignment

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.tracker import TrackerConfig, get_tracker_config
from .track import Track, TrackState
from .kalman_filter import KalmanFilterOBB
from utils.timer import Timer, FPSCounter
from utils.logging_utils import get_logger
from utils.io_utils import TrackResult


@dataclass
class LostTarget:
    """Stores information about a recently lost track for potential re-identification."""
    track_id: int
    class_id: int
    class_name: str
    last_bbox: Tuple[float, float, float, float, float]
    last_velocity: Tuple[float, float]
    last_position: Tuple[float, float]
    trajectory: List[Tuple[float, float]] = field(default_factory=list)
    lost_time: float = field(default_factory=time.time)
    lost_frame: int = 0
    hits: int = 0
    age: int = 0
    confidence: float = 1.0
    last_corners: Optional[np.ndarray] = None
    
    def predict_position(self, frames_elapsed: int, velocity_decay: float = 0.95) -> Tuple[float, float]:
        decay = velocity_decay ** frames_elapsed
        pred_x = self.last_position[0] + self.last_velocity[0] * frames_elapsed * decay
        pred_y = self.last_position[1] + self.last_velocity[1] * frames_elapsed * decay
        return (pred_x, pred_y)
    
    def get_size(self) -> Tuple[float, float]:
        return (self.last_bbox[2], self.last_bbox[3])


class HybridTracker:
    """Enhanced Hybrid Multi-Object Tracker with proven ID persistence from Mahjong tracker."""
    
    # ===== CRITICAL PARAMETERS (from Mahjong tracker) =====
    # Matching thresholds - MUCH more lenient than before
    MIN_IOU_THRESHOLD = 0.15  # Allow very loose IoU if motion fits
    BASE_IOU_THRESHOLD = 0.25  # Base threshold for matching
    MOTION_FALLBACK_THRESHOLD = 0.6  # If motion score >= this, accept low IoU match
    
    # Lost bank configuration
    LOST_BANK_MAX_SIZE = 200
    LOST_BANK_TTL_SECONDS = 5.0  # Keep for 5 seconds (from Mahjong)
    LOST_BANK_MIN_CONFIDENCE = 0.3  # Lowered from 0.55
    LOST_BANK_MIN_SEEN_FRAMES = 3  # Lowered from 5
    
    # Track persistence
    MAX_MISSED_FRAMES = 30  # ~1 sec at 30 FPS (from Mahjong)
    GRACE_AFTER_OCCLUSION_FRAMES = 20
    
    # Recovery thresholds - MORE lenient
    RECOVERY_MAX_DISTANCE = 300.0  # Increased from 200
    RECOVERY_MIN_SIZE_RATIO = 0.3  # Lowered from 0.5
    RECOVERY_MIN_SCORE = 0.20  # Lowered from 0.35
    
    def __init__(
        self,
        config: Optional[TrackerConfig] = None,
        class_names: Optional[List[str]] = None,
    ):
        self.config = config or get_tracker_config("full")
        self.class_names = class_names or ["bike", "bus", "car", "other_vehicle", "taxi", "truck"]
        self.logger = get_logger()
        self.tracks: List[Track] = []
        self.frame_count = 0
        
        # Lost bank using deque (from Mahjong)
        self.lost_bank: deque = deque(maxlen=self.LOST_BANK_MAX_SIZE)
        
        # Detection caches for accurate visualization
        self._detection_corners_cache: Dict[int, np.ndarray] = {}
        self._detection_position_cache: Dict[int, Tuple[float, float]] = {}
        
        # Grace period tracking
        self._frames_since_any_detection = 0
        self._in_grace_period = False
        
        Track.reset_id_counter(self.config.management.start_track_id)
        
        self.timer = Timer("tracking")
        self.fps_counter = FPSCounter(window_size=30)
        self.stats = {
            "total_tracks_created": 0,
            "total_tracks_deleted": 0,
            "total_associations": 0,
            "total_lost_recoveries": 0,
            "lost_bank_size": 0,
        }
    
    def _prune_lost_bank(self):
        """Remove expired entries from lost bank."""
        now = time.time()
        while self.lost_bank and (now - self.lost_bank[0]['time']) > self.LOST_BANK_TTL_SECONDS:
            self.lost_bank.popleft()
        self.stats["lost_bank_size"] = len(self.lost_bank)
    
    def _add_to_lost_bank(self, track: Track):
        """Add track to lost bank for potential re-identification."""
        # Only store if track was seen enough and has reasonable confidence
        if track.hits < self.LOST_BANK_MIN_SEEN_FRAMES:
            return
        if track.confidence < self.LOST_BANK_MIN_CONFIDENCE:
            return
        
        try:
            position = track.get_position()
            velocity = track.get_velocity()
            size = track.get_size()
        except:
            position = (track.bbox[0], track.bbox[1])
            velocity = (0.0, 0.0)
            size = (track.bbox[2], track.bbox[3])
        
        self.lost_bank.append({
            'track_id': track.track_id,
            'class_id': track.class_id,
            'class_name': self.class_names[track.class_id] if track.class_id < len(self.class_names) else "unknown",
            'bbox': (position[0], position[1], size[0], size[1]),
            'position': position,
            'velocity': velocity,
            'confidence': track.confidence,
            'time': time.time(),
            'frame': self.frame_count,
            'hits': track.hits,
            'corners': track.corners.copy() if track.corners is not None else None,
        })
        self.stats["lost_bank_size"] = len(self.lost_bank)
        self.logger.debug(f"Added track {track.track_id} to lost bank (size: {len(self.lost_bank)})")
    
    def _find_matching_lost_target(self, det_bbox, det_class_id: int) -> Optional[Dict]:
        """Find best matching lost target using Mahjong tracker logic."""
        self._prune_lost_bank()
        if not self.lost_bank:
            return None
        
        det_cx, det_cy = det_bbox[0], det_bbox[1]
        det_w, det_h = det_bbox[2], det_bbox[3]
        det_size = max(det_w, det_h)
        
        best_match = None
        best_score = self.RECOVERY_MIN_SCORE
        now = time.time()
        
        for item in self.lost_bank:
            # Get lost target info
            lost_cx, lost_cy = item['position']
            lost_w, lost_h = item['bbox'][2], item['bbox'][3]
            lost_size = max(lost_w, lost_h)
            
            # Distance score (Gaussian decay)
            distance = np.sqrt((det_cx - lost_cx)**2 + (det_cy - lost_cy)**2)
            if distance > self.RECOVERY_MAX_DISTANCE:
                continue
            
            # Use velocity to predict position
            frames_elapsed = self.frame_count - item['frame']
            vx, vy = item['velocity']
            pred_cx = lost_cx + vx * frames_elapsed * (0.95 ** frames_elapsed)
            pred_cy = lost_cy + vy * frames_elapsed * (0.95 ** frames_elapsed)
            
            dist_to_pred = np.sqrt((det_cx - pred_cx)**2 + (det_cy - pred_cy)**2)
            best_dist = min(distance, dist_to_pred)
            
            # Distance score using Gaussian
            sigma = max(lost_size * 3, 50)
            dist_score = np.exp(-(best_dist**2) / (2 * sigma**2))
            
            # Size similarity
            size_ratio = min(det_size, lost_size) / max(det_size, lost_size) if lost_size > 0 else 0.5
            if size_ratio < self.RECOVERY_MIN_SIZE_RATIO:
                continue
            
            # Time decay
            time_elapsed = now - item['time']
            time_decay = np.exp(-time_elapsed / 2.0)  # 2 second decay constant
            
            # Class bonus
            class_bonus = 0.1 if det_class_id == item['class_id'] else 0.0
            
            # Combined score (from Mahjong tracker)
            score = 0.5 * dist_score + 0.25 * size_ratio + 0.15 * time_decay + 0.1 + class_bonus
            
            if score > best_score:
                best_score = score
                best_match = item
        
        if best_match:
            self.logger.info(f"Found lost target match: ID {best_match['track_id']} with score {best_score:.3f}")
        
        return best_match
    
    def _calculate_motion_continuity_score(self, track: Track, det_bbox: Tuple) -> float:
        """Calculate motion continuity score (from Mahjong tracker)."""
        if not hasattr(track, 'motion_history') or len(track.motion_history) < 2:
            return 0.5  # Neutral score if no history
        
        # Get positions
        det_cx, det_cy = det_bbox[0], det_bbox[1]
        track_cx, track_cy = track.get_position()
        
        # Actual movement vector
        actual_dx = det_cx - track_cx
        actual_dy = det_cy - track_cy
        actual_magnitude = np.sqrt(actual_dx**2 + actual_dy**2)
        
        # Predicted movement (from velocity)
        vx, vy = track.get_velocity()
        pred_magnitude = np.sqrt(vx**2 + vy**2)
        
        # Both stationary = perfect match
        if actual_magnitude < 2 and pred_magnitude < 2:
            return 1.0
        
        # One moving, one not = poor match
        if actual_magnitude < 2 or pred_magnitude < 2:
            return 0.3
        
        # Direction similarity (dot product)
        direction_similarity = (actual_dx * vx + actual_dy * vy) / (actual_magnitude * pred_magnitude)
        direction_similarity = max(0, direction_similarity)  # Ensure non-negative
        
        # Distance similarity
        distance_diff = abs(actual_magnitude - pred_magnitude)
        max_expected = max(actual_magnitude, pred_magnitude)
        distance_similarity = max(0, 1 - distance_diff / max(max_expected, 1))
        
        # Combined score (from Mahjong)
        motion_score = direction_similarity * 0.7 + distance_similarity * 0.3
        
        return motion_score
    
    def _calculate_iou(self, box1, box2) -> float:
        """Calculate IoU between two boxes [cx, cy, w, h, ...]."""
        x1_min = box1[0] - box1[2]/2
        y1_min = box1[1] - box1[3]/2
        x1_max = box1[0] + box1[2]/2
        y1_max = box1[1] + box1[3]/2
        
        x2_min = box2[0] - box2[2]/2
        y2_min = box2[1] - box2[3]/2
        x2_max = box2[0] + box2[2]/2
        y2_max = box2[1] + box2[3]/2
        
        inter_w = max(0, min(x1_max, x2_max) - max(x1_min, x2_min))
        inter_h = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
        inter_area = inter_w * inter_h
        
        area1 = box1[2] * box1[3]
        area2 = box2[2] * box2[3]
        union_area = area1 + area2 - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def _compute_cost_matrix(self, tracks: List[Track], detections: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """Compute cost matrix with IoU and motion scores (from Mahjong tracker)."""
        num_tracks = len(tracks)
        num_dets = len(detections)
        
        if num_tracks == 0 or num_dets == 0:
            return np.zeros((num_tracks, num_dets)), np.zeros((num_tracks, num_dets))
        
        iou_matrix = np.zeros((num_tracks, num_dets))
        cost_matrix = np.zeros((num_tracks, num_dets))
        
        for i, track in enumerate(tracks):
            track_bbox = track.get_bbox() if hasattr(track, 'get_bbox') else track.bbox
            
            for j, det in enumerate(detections):
                if 'bbox' in det:
                    det_bbox = det['bbox']
                elif 'corners' in det and det['corners'] is not None:
                    corners = det['corners']
                    cx = np.mean(corners[:, 0])
                    cy = np.mean(corners[:, 1])
                    edge1 = np.linalg.norm(corners[1] - corners[0])
                    edge2 = np.linalg.norm(corners[3] - corners[0])
                    w, h = max(edge1, edge2), min(edge1, edge2)
                    det_bbox = (cx, cy, w, h, 0)
                else:
                    continue
                
                # IoU score
                iou = self._calculate_iou(track_bbox, det_bbox)
                iou_matrix[i, j] = iou
                
                # Motion continuity score
                motion_score = self._calculate_motion_continuity_score(track, det_bbox)
                
                # Combined score (from Mahjong: IoU * 0.7 + motion * 0.3)
                combined_score = iou * 0.7 + motion_score * 0.3
                
                # Cost = 1 - score
                cost_matrix[i, j] = 1 - combined_score
        
        return cost_matrix, iou_matrix
    
    def update(self, detections: List[Dict], frame_id: int) -> List[Track]:
        """Main update function with Mahjong tracker logic."""
        self.timer.start()
        self.frame_count = frame_id
        
        # Clear detection caches
        self._detection_corners_cache = {}
        self._detection_position_cache = {}
        
        # Prune lost bank
        self._prune_lost_bank()
        
        # Grace period handling (from Mahjong)
        has_detections = len(detections) > 0
        if has_detections:
            self._frames_since_any_detection = 0
        else:
            self._frames_since_any_detection += 1
        
        self._in_grace_period = (0 < self._frames_since_any_detection <= 2)
        
        # Predict all tracks
        for track in self.tracks:
            if self.config.enable_motion and track.kf is not None:
                track.predict()
            track.age += 1
        
        # Get active tracks for matching
        active_tracks = [t for t in self.tracks if not t.is_deleted()]
        
        if not active_tracks or not detections:
            # No matching possible
            matches = []
            unmatched_tracks = list(range(len(active_tracks)))
            unmatched_dets = list(range(len(detections)))
        else:
            # Compute cost matrix
            cost_matrix, iou_matrix = self._compute_cost_matrix(active_tracks, detections)
            
            # Hungarian algorithm
            row_indices, col_indices = linear_sum_assignment(cost_matrix)
            
            # Process matches with Mahjong logic
            matches = []
            matched_track_indices = set()
            matched_det_indices = set()
            
            # Determine effective threshold (lower during grace period)
            if self._in_grace_period:
                effective_iou_threshold = max(0.15, self.BASE_IOU_THRESHOLD - 0.1)
                min_iou_keep = 0.10
            else:
                effective_iou_threshold = self.BASE_IOU_THRESHOLD
                min_iou_keep = self.MIN_IOU_THRESHOLD
            
            for row_idx, col_idx in zip(row_indices, col_indices):
                combined_score = 1 - cost_matrix[row_idx, col_idx]
                iou_value = iou_matrix[row_idx, col_idx]
                
                track = active_tracks[row_idx]
                det = detections[col_idx]
                
                # Get detection bbox for motion score
                if 'bbox' in det:
                    det_bbox = det['bbox']
                else:
                    corners = det['corners']
                    cx = np.mean(corners[:, 0])
                    cy = np.mean(corners[:, 1])
                    edge1 = np.linalg.norm(corners[1] - corners[0])
                    edge2 = np.linalg.norm(corners[3] - corners[0])
                    w, h = max(edge1, edge2), min(edge1, edge2)
                    det_bbox = (cx, cy, w, h, 0)
                
                # Primary gate: combined score AND minimum IoU
                ok = (combined_score > effective_iou_threshold) and (iou_value > 0.1)
                
                if not ok:
                    # CRITICAL FALLBACK (from Mahjong): If IoU is low but motion is strong, accept
                    motion_score = self._calculate_motion_continuity_score(track, det_bbox)
                    if (iou_value >= min_iou_keep) and (motion_score >= self.MOTION_FALLBACK_THRESHOLD):
                        ok = True
                        self.logger.debug(f"Motion fallback match: track {track.track_id}, IoU={iou_value:.2f}, motion={motion_score:.2f}")
                
                if not ok:
                    # Still no match - check distance as last resort
                    track_cx, track_cy = track.get_position()
                    det_cx, det_cy = det_bbox[0], det_bbox[1]
                    distance = np.sqrt((track_cx - det_cx)**2 + (track_cy - det_cy)**2)
                    track_size = max(track.get_size())
                    
                    # If very close and size similar, accept
                    if distance < track_size * 1.5:
                        det_size = max(det_bbox[2], det_bbox[3])
                        size_ratio = min(track_size, det_size) / max(track_size, det_size)
                        if size_ratio > 0.5:
                            ok = True
                            self.logger.debug(f"Distance fallback match: track {track.track_id}, dist={distance:.1f}")
                
                if ok:
                    matches.append((row_idx, col_idx))
                    matched_track_indices.add(row_idx)
                    matched_det_indices.add(col_idx)
            
            unmatched_tracks = [i for i in range(len(active_tracks)) if i not in matched_track_indices]
            unmatched_dets = [j for j in range(len(detections)) if j not in matched_det_indices]
        
        # Update matched tracks
        for track_idx, det_idx in matches:
            track = active_tracks[track_idx]
            det = detections[det_idx]
            
            if 'bbox' in det:
                bbox = det['bbox']
            else:
                corners = det['corners']
                cx = np.mean(corners[:, 0])
                cy = np.mean(corners[:, 1])
                edge1 = np.linalg.norm(corners[1] - corners[0])
                edge2 = np.linalg.norm(corners[3] - corners[0])
                w, h = max(edge1, edge2), min(edge1, edge2)
                angle = np.arctan2(corners[1, 1] - corners[0, 1], corners[1, 0] - corners[0, 0])
                bbox = (cx, cy, w, h, angle)
            
            corners = det.get('corners', None)
            confidence = det.get('confidence', 1.0)
            
            # Cache detection data for visualization
            if corners is not None:
                self._detection_corners_cache[track.track_id] = corners.copy()
            self._detection_position_cache[track.track_id] = (float(bbox[0]), float(bbox[1]))
            
            # Update track
            track.update(bbox, confidence, frame_id, corners)
            
            # CRITICAL: Reset missed counter on successful match
            track.time_since_update = 0
            if hasattr(track, 'missed'):
                track.missed = 0
            
            if track.is_occluded():
                track.state = TrackState.CONFIRMED
            
            self.stats["total_associations"] += 1
        
        # Handle unmatched tracks - increment missed counter
        for track_idx in unmatched_tracks:
            track = active_tracks[track_idx]
            track.time_since_update += 1
            if not hasattr(track, 'missed'):
                track.missed = 0
            track.missed += 1
            
            # Mark as occluded but don't delete yet
            if track.state == TrackState.CONFIRMED:
                track.state = TrackState.OCCLUDED
        
        # Handle unmatched detections - try lost bank recovery first
        for det_idx in unmatched_dets:
            det = detections[det_idx]
            
            if 'bbox' in det:
                det_bbox = det['bbox']
            else:
                corners = det['corners']
                cx = np.mean(corners[:, 0])
                cy = np.mean(corners[:, 1])
                edge1 = np.linalg.norm(corners[1] - corners[0])
                edge2 = np.linalg.norm(corners[3] - corners[0])
                w, h = max(edge1, edge2), min(edge1, edge2)
                angle = np.arctan2(corners[1, 1] - corners[0, 1], corners[1, 0] - corners[0, 0])
                det_bbox = (cx, cy, w, h, angle)
            
            det_class_id = det.get('class_id', 0)
            
            # Try to find matching lost target
            lost_match = self._find_matching_lost_target(det_bbox, det_class_id)
            
            if lost_match is not None:
                # Recover the ID!
                track = self._create_track_with_id(det, frame_id, lost_match['track_id'], lost_match['class_id'])
                
                # Cache detection data
                if 'corners' in det and det['corners'] is not None:
                    self._detection_corners_cache[track.track_id] = det['corners'].copy()
                self._detection_position_cache[track.track_id] = (float(det_bbox[0]), float(det_bbox[1]))
                
                # Remove from lost bank
                self.lost_bank = deque([item for item in self.lost_bank if item['track_id'] != lost_match['track_id']], maxlen=self.LOST_BANK_MAX_SIZE)
                
                self.stats["total_lost_recoveries"] += 1
                self.logger.info(f"Recovered ID {lost_match['track_id']} from lost bank!")
            else:
                # Create new track
                track = self._create_track(det, frame_id)
                
                # Cache detection data
                if 'corners' in det and det['corners'] is not None:
                    self._detection_corners_cache[track.track_id] = det['corners'].copy()
                self._detection_position_cache[track.track_id] = (float(det_bbox[0]), float(det_bbox[1]))
        
        # Cleanup expired tracks
        self._cleanup_tracks()
        
        self.timer.stop()
        self.fps_counter.tick()
        
        return self.get_active_tracks()
    
    def _create_track(self, det: Dict, frame_id: int) -> Track:
        """Create a new track."""
        if 'bbox' in det:
            bbox = det['bbox']
        else:
            corners = det['corners']
            cx = np.mean(corners[:, 0])
            cy = np.mean(corners[:, 1])
            edge1 = np.linalg.norm(corners[1] - corners[0])
            edge2 = np.linalg.norm(corners[3] - corners[0])
            w, h = max(edge1, edge2), min(edge1, edge2)
            angle = np.arctan2(corners[1, 1] - corners[0, 1], corners[1, 0] - corners[0, 0])
            bbox = (cx, cy, w, h, angle)
        
        track = Track(
            bbox=bbox,
            class_id=det.get('class_id', 0),
            confidence=det.get('confidence', 1.0),
            frame_id=frame_id,
            n_init=self.config.management.n_init,
            max_age=max(self.MAX_MISSED_FRAMES, self.config.management.max_age),
            corners=det.get('corners', None),
        )
        track.missed = 0
        
        if self.config.enable_motion:
            track.kf = KalmanFilterOBB(
                bbox,
                self.config.kalman.process_noise_scale,
                self.config.kalman.measurement_noise_scale
            )
        
        self.tracks.append(track)
        self.stats["total_tracks_created"] += 1
        
        return track
    
    def _create_track_with_id(self, det: Dict, frame_id: int, track_id: int, class_id: Optional[int] = None) -> Track:
        """Create a track with a specific ID (for recovery)."""
        if 'bbox' in det:
            bbox = det['bbox']
        else:
            corners = det['corners']
            cx = np.mean(corners[:, 0])
            cy = np.mean(corners[:, 1])
            edge1 = np.linalg.norm(corners[1] - corners[0])
            edge2 = np.linalg.norm(corners[3] - corners[0])
            w, h = max(edge1, edge2), min(edge1, edge2)
            angle = np.arctan2(corners[1, 1] - corners[0, 1], corners[1, 0] - corners[0, 0])
            bbox = (cx, cy, w, h, angle)
        
        track = Track(
            track_id=track_id,
            bbox=bbox,
            class_id=class_id if class_id is not None else det.get('class_id', 0),
            confidence=det.get('confidence', 1.0),
            frame_id=frame_id,
            n_init=1,  # Already confirmed from previous existence
            max_age=max(self.MAX_MISSED_FRAMES, self.config.management.max_age),
            corners=det.get('corners', None),
        )
        track.missed = 0
        track.hits = self.LOST_BANK_MIN_SEEN_FRAMES  # Already had hits
        track.state = TrackState.CONFIRMED  # Already confirmed
        
        if self.config.enable_motion:
            track.kf = KalmanFilterOBB(
                bbox,
                self.config.kalman.process_noise_scale,
                self.config.kalman.measurement_noise_scale
            )
        
        self.tracks.append(track)
        
        return track
    
    def _cleanup_tracks(self):
        """Remove tracks that have been missed for too long."""
        to_remove = []
        
        for i, track in enumerate(self.tracks):
            # Get missed count
            missed = getattr(track, 'missed', track.time_since_update)
            
            should_delete = missed > self.MAX_MISSED_FRAMES
            
            # Also check legacy max_age
            if track.time_since_update > max(self.MAX_MISSED_FRAMES * 2, self.config.management.max_age):
                should_delete = True
            
            if should_delete:
                # Add to lost bank before deleting
                self._add_to_lost_bank(track)
                to_remove.append(i)
                self.stats["total_tracks_deleted"] += 1
        
        # Remove in reverse order to maintain indices
        for i in reversed(to_remove):
            del self.tracks[i]
    
    def get_active_tracks(self) -> List[Track]:
        """Get all confirmed tracks."""
        return [t for t in self.tracks if t.is_confirmed() or t.is_occluded()]
    
    def get_all_tracks(self) -> List[Track]:
        """Get all non-deleted tracks."""
        return [t for t in self.tracks if not t.is_deleted()]
    
    def get_detection_corners(self, track_id: int) -> Optional[np.ndarray]:
        """Get cached detection corners for a track."""
        return self._detection_corners_cache.get(track_id, None)
    
    def get_detection_position(self, track_id: int) -> Optional[Tuple[float, float]]:
        """Get cached detection position for a track."""
        return self._detection_position_cache.get(track_id, None)
    
    def get_results_for_frame(self, frame_id: int) -> List[TrackResult]:
        """Get tracking results for MOT format output."""
        results = []
        for track in self.get_active_tracks():
            pos = self.get_detection_position(track.track_id)
            cx, cy = pos if pos else track.get_position()
            w, h = track.get_size()
            corners = self.get_detection_corners(track.track_id)
            if corners is None:
                corners = track.get_corners()
            
            results.append(TrackResult(
                frame_id=frame_id,
                track_id=track.track_id,
                class_id=track.class_id,
                confidence=track.confidence,
                bbox=(cx - w/2, cy - h/2, w, h),
                corners=corners,
                angle=track.get_angle(),
            ))
        
        return results
    
    def get_class_name(self, class_id: int) -> str:
        """Get class name from ID."""
        return self.class_names[class_id] if 0 <= class_id < len(self.class_names) else f"class_{class_id}"
    
    def reset(self):
        """Reset tracker state."""
        self.tracks = []
        self.frame_count = 0
        self.lost_bank = deque(maxlen=self.LOST_BANK_MAX_SIZE)
        self._detection_corners_cache = {}
        self._detection_position_cache = {}
        self._frames_since_any_detection = 0
        self._in_grace_period = False
        Track.reset_id_counter(self.config.management.start_track_id)
        self.stats = {
            "total_tracks_created": 0,
            "total_tracks_deleted": 0,
            "total_associations": 0,
            "total_lost_recoveries": 0,
            "lost_bank_size": 0,
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get tracker statistics."""
        return {
            **self.stats,
            "active_tracks": len(self.get_active_tracks()),
            "total_tracks": len(self.tracks),
            "current_fps": self.fps_counter.fps,
            "avg_inference_time": self.timer.average,
            "lost_bank_entries": len(self.lost_bank),
        }


def create_tracker(preset: str = "full", **kwargs) -> HybridTracker:
    """Create a tracker with the specified preset."""
    config = get_tracker_config(preset)
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return HybridTracker(config)
