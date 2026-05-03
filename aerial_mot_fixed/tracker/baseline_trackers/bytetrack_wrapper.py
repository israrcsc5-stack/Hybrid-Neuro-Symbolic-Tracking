"""
ByteTrack Wrapper for Ablation Studies
A simplified ByteTrack implementation for comparison in ablation studies.
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from collections import deque

from ..track import Track, TrackState
from ..kalman_filter import KalmanFilterOBB


class ByteTrackWrapper:
    """
    Simplified ByteTrack implementation for ablation comparison.
    """
    
    def __init__(
        self,
        high_thresh: float = 0.6,
        low_thresh: float = 0.1,
        match_thresh: float = 0.8,
        max_age: int = 30,
        n_init: int = 3,
        min_hits: int = None,  # Alias for n_init for compatibility
    ):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.max_age = max_age
        self.n_init = min_hits if min_hits is not None else n_init
        
        self.tracks: List[Track] = []
        self.frame_count = 0
        
        Track.reset_id_counter(0)
        
        self.stats = {
            "total_tracks_created": 0,
            "total_tracks_deleted": 0,
            "total_associations": 0,
        }
    
    def update(
        self,
        detections: List[Dict[str, Any]],
        frame_id: int,
    ) -> List[Track]:
        """Update tracks with new detections using ByteTrack algorithm."""
        self.frame_count = frame_id
        
        # Separate high and low confidence detections
        high_dets = []
        low_dets = []
        
        for i, det in enumerate(detections):
            conf = det.get('confidence', 1.0)
            if conf >= self.high_thresh:
                high_dets.append(det)
            elif conf >= self.low_thresh:
                low_dets.append(det)
        
        # Predict track positions
        for track in self.tracks:
            if track.kf is not None:
                track.predict()
            else:
                track.age += 1
                track.time_since_update += 1
        
        # First association: high-confidence detections
        confirmed_tracks = [t for t in self.tracks if t.is_confirmed()]
        
        matches1, unmatched_tracks1, unmatched_dets1 = self._associate(
            confirmed_tracks, high_dets
        )
        
        # Update matched tracks
        for track_idx, det_idx in matches1:
            track = confirmed_tracks[track_idx]
            det = high_dets[det_idx]
            self._update_track(track, det, frame_id)
        
        # Second association: low-confidence detections with remaining tracks
        remaining_tracks = [confirmed_tracks[i] for i in unmatched_tracks1]
        
        matches2, unmatched_tracks2, _ = self._associate(remaining_tracks, low_dets)
        
        # Update matched tracks from second stage
        for track_idx, det_idx in matches2:
            track = remaining_tracks[track_idx]
            det = low_dets[det_idx]
            self._update_track(track, det, frame_id)
        
        # Handle unmatched tracks
        final_unmatched = [remaining_tracks[i] for i in unmatched_tracks2]
        for track in final_unmatched:
            track.mark_missed(frame_id)
            if track.time_since_update > self.max_age:
                track.mark_deleted()
        
        # Create new tracks from unmatched high-confidence detections
        for det_idx in unmatched_dets1:
            det = high_dets[det_idx]
            self._create_track(det, frame_id)
        
        # Cleanup deleted tracks
        self.tracks = [t for t in self.tracks if not t.should_delete()]
        
        return self.get_active_tracks()
    
    def _associate(self, tracks, detections):
        """Associate detections with tracks using IoU."""
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))
        
        # Compute IoU matrix
        iou_matrix = np.zeros((len(tracks), len(detections)))
        
        for t, track in enumerate(tracks):
            track_bbox = track.get_bbox()
            for d, det in enumerate(detections):
                det_bbox = self._get_bbox(det)
                iou_matrix[t, d] = self._compute_iou(track_bbox, det_bbox)
        
        # Greedy matching
        matches = []
        unmatched_tracks = list(range(len(tracks)))
        unmatched_dets = list(range(len(detections)))
        
        while unmatched_tracks and unmatched_dets:
            best_iou = 0
            best_t, best_d = -1, -1
            
            for t in unmatched_tracks:
                for d in unmatched_dets:
                    if iou_matrix[t, d] > best_iou:
                        best_iou = iou_matrix[t, d]
                        best_t, best_d = t, d
            
            if best_iou < (1 - self.match_thresh):
                break
            
            matches.append((best_t, best_d))
            unmatched_tracks.remove(best_t)
            unmatched_dets.remove(best_d)
        
        return matches, unmatched_tracks, unmatched_dets
    
    def _get_bbox(self, det):
        """Extract bbox from detection."""
        if 'bbox' in det:
            return det['bbox']
        else:
            corners = det['corners']
            cx = np.mean(corners[:, 0])
            cy = np.mean(corners[:, 1])
            edge1 = np.linalg.norm(corners[1] - corners[0])
            edge2 = np.linalg.norm(corners[3] - corners[0])
            w, h = max(edge1, edge2), min(edge1, edge2)
            angle = np.arctan2(corners[1, 1] - corners[0, 1], corners[1, 0] - corners[0, 0])
            return (cx, cy, w, h, angle)
    
    def _compute_iou(self, bbox1, bbox2):
        """Compute IoU between two bboxes."""
        cx1, cy1, w1, h1, _ = bbox1
        cx2, cy2, w2, h2, _ = bbox2
        
        x1_min, y1_min = cx1 - w1/2, cy1 - h1/2
        x1_max, y1_max = cx1 + w1/2, cy1 + h1/2
        x2_min, y2_min = cx2 - w2/2, cy2 - h2/2
        x2_max, y2_max = cx2 + w2/2, cy2 + h2/2
        
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)
        
        inter_area = max(0, xi_max - xi_min) * max(0, yi_max - yi_min)
        area1 = w1 * h1
        area2 = w2 * h2
        union_area = area1 + area2 - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def _update_track(self, track, det, frame_id):
        """Update a track with a detection."""
        bbox = self._get_bbox(det)
        corners = det.get('corners', None)
        confidence = det.get('confidence', 1.0)
        track.update(bbox, confidence, frame_id, corners)
        self.stats["total_associations"] += 1
    
    def _create_track(self, det, frame_id):
        """Create a new track from a detection."""
        bbox = self._get_bbox(det)
        
        track = Track(
            bbox=bbox,
            class_id=det.get('class_id', 0),
            confidence=det.get('confidence', 1.0),
            frame_id=frame_id,
            n_init=self.n_init,
            max_age=self.max_age,
            corners=det.get('corners', None),
        )
        
        track.kf = KalmanFilterOBB(bbox)
        self.tracks.append(track)
        self.stats["total_tracks_created"] += 1
        return track
    
    def get_active_tracks(self):
        return [t for t in self.tracks if t.is_confirmed()]
    
    def get_all_tracks(self):
        return [t for t in self.tracks if not t.is_deleted()]
    
    def reset(self):
        self.tracks = []
        self.frame_count = 0
        Track.reset_id_counter(0)
        self.stats = {"total_tracks_created": 0, "total_tracks_deleted": 0, "total_associations": 0}
    
    def get_statistics(self):
        return {**self.stats, "active_tracks": len(self.get_active_tracks()), "total_tracks": len(self.tracks)}
