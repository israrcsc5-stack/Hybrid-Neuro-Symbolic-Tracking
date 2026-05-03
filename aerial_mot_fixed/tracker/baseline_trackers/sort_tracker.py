"""
SORT Tracker Implementation
Simple Online and Realtime Tracking baseline for comparison.

Reference: Bewley et al., "Simple Online and Realtime Tracking", ICIP 2016
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from utils.io_utils import TrackResult


class SORTTrack:
    """Single track for SORT tracker using standard Kalman filter."""
    
    _id_counter = 0
    
    def __init__(self, bbox: np.ndarray):
        SORTTrack._id_counter += 1
        self.track_id = SORTTrack._id_counter
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.class_id = 0
        self.confidence = 1.0
        
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ])
        
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ])
        
        self.kf.R *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        
        self.kf.x[:4] = self._bbox_to_z(bbox)
    
    def _bbox_to_z(self, bbox: np.ndarray) -> np.ndarray:
        """Convert [x, y, w, h] to [cx, cy, s, r]."""
        w, h = bbox[2], bbox[3]
        cx = bbox[0] + w / 2
        cy = bbox[1] + h / 2
        s = w * h
        r = w / (h + 1e-6)
        return np.array([[cx], [cy], [s], [r]])
    
    def _z_to_bbox(self, z: np.ndarray) -> np.ndarray:
        """Convert [cx, cy, s, r] to [x, y, w, h]."""
        cx, cy, s, r = z[0, 0], z[1, 0], z[2, 0], z[3, 0]
        w = np.sqrt(max(s * r, 1))
        h = s / (w + 1e-6)
        x = cx - w / 2
        y = cy - h / 2
        return np.array([x, y, w, h])
    
    def predict(self) -> np.ndarray:
        """Advance state and return predicted bbox."""
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] = 0
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return self.get_state()
    
    def update(self, bbox: np.ndarray):
        """Update with observed bbox."""
        self.time_since_update = 0
        self.hits += 1
        self.kf.update(self._bbox_to_z(bbox))
    
    def get_state(self) -> np.ndarray:
        """Return current state as [x, y, w, h]."""
        return self._z_to_bbox(self.kf.x[:4])
    
    @classmethod
    def reset_id_counter(cls, start: int = 0):
        cls._id_counter = start


class SORTTracker:
    """
    SORT: Simple Online and Realtime Tracking.
    
    A baseline tracker using Kalman filter and Hungarian assignment.
    This serves as a comparison baseline for ablation studies.
    """
    
    def __init__(
        self,
        max_age: int = 1,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: List[SORTTrack] = []
        self.frame_count = 0
        
        SORTTrack.reset_id_counter()
    
    def update(self, detections: List[Dict], frame_id: int) -> List[Dict]:
        """Update tracker with new detections."""
        self.frame_count = frame_id
        
        det_bboxes = []
        det_classes = []
        det_confs = []
        
        for det in detections:
            if 'bbox' in det:
                cx, cy, w, h = det['bbox'][:4]
                x = cx - w / 2
                y = cy - h / 2
            elif 'corners' in det:
                corners = det['corners']
                x = np.min(corners[:, 0])
                y = np.min(corners[:, 1])
                w = np.max(corners[:, 0]) - x
                h = np.max(corners[:, 1]) - y
            else:
                continue
            
            det_bboxes.append([x, y, w, h])
            det_classes.append(det.get('class_id', 0))
            det_confs.append(det.get('confidence', 1.0))
        
        det_bboxes = np.array(det_bboxes) if det_bboxes else np.empty((0, 4))
        
        predicted_bboxes = []
        for track in self.tracks:
            predicted_bboxes.append(track.predict())
        
        if len(predicted_bboxes) > 0:
            predicted_bboxes = np.array(predicted_bboxes)
        else:
            predicted_bboxes = np.empty((0, 4))
        
        matches, unmatched_tracks, unmatched_dets = self._associate(
            predicted_bboxes, det_bboxes
        )
        
        for t_idx, d_idx in matches:
            self.tracks[t_idx].update(det_bboxes[d_idx])
            self.tracks[t_idx].class_id = det_classes[d_idx]
            self.tracks[t_idx].confidence = det_confs[d_idx]
        
        for d_idx in unmatched_dets:
            track = SORTTrack(det_bboxes[d_idx])
            track.class_id = det_classes[d_idx]
            track.confidence = det_confs[d_idx]
            self.tracks.append(track)
        
        self.tracks = [
            t for t in self.tracks 
            if t.time_since_update <= self.max_age
        ]
        
        results = []
        for track in self.tracks:
            if track.time_since_update == 0 and track.hits >= self.min_hits:
                bbox = track.get_state()
                results.append({
                    'track_id': track.track_id,
                    'bbox': bbox,
                    'class_id': track.class_id,
                    'confidence': track.confidence,
                })
        
        return results
    
    def _associate(
        self,
        tracks: np.ndarray,
        detections: np.ndarray,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Associate tracks with detections using IoU."""
        if len(tracks) == 0:
            return [], [], list(range(len(detections)))
        if len(detections) == 0:
            return [], list(range(len(tracks))), []
        
        iou_matrix = np.zeros((len(tracks), len(detections)))
        for t, trk in enumerate(tracks):
            for d, det in enumerate(detections):
                iou_matrix[t, d] = self._iou(trk, det)
        
        cost_matrix = 1.0 - iou_matrix
        
        # Use scipy's linear_sum_assignment (Hungarian algorithm)
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        
        matches = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))
        
        for t_idx, d_idx in zip(row_indices, col_indices):
            if iou_matrix[t_idx, d_idx] >= self.iou_threshold:
                matches.append((t_idx, d_idx))
                unmatched_tracks.discard(t_idx)
                unmatched_dets.discard(d_idx)
        
        return matches, list(unmatched_tracks), list(unmatched_dets)
    
    def _iou(self, bb1: np.ndarray, bb2: np.ndarray) -> float:
        """Compute IoU between two bboxes [x, y, w, h]."""
        x1, y1, w1, h1 = bb1
        x2, y2, w2, h2 = bb2
        
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        inter_w = max(0, xi2 - xi1)
        inter_h = max(0, yi2 - yi1)
        inter_area = inter_w * inter_h
        
        area1 = w1 * h1
        area2 = w2 * h2
        union_area = area1 + area2 - inter_area
        
        return inter_area / (union_area + 1e-6)
    
    def get_results_for_frame(self, frame_id: int) -> List[TrackResult]:
        """Get results in standard format."""
        results = []
        for track in self.tracks:
            if track.time_since_update == 0 and track.hits >= self.min_hits:
                bbox = track.get_state()
                results.append(TrackResult(
                    frame_id=frame_id,
                    track_id=track.track_id,
                    class_id=track.class_id,
                    confidence=track.confidence,
                    bbox=tuple(bbox),
                ))
        return results
    
    def reset(self):
        """Reset tracker state."""
        self.tracks = []
        self.frame_count = 0
        SORTTrack.reset_id_counter()
