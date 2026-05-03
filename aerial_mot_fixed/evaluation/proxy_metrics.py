"""
Proxy Metrics Evaluator for Aerial MOT
Computes proxy metrics when MOT ground truth is not available.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.io_utils import TrackResult


class ProxyMetricsEvaluator:
    """
    Evaluator for proxy tracking metrics when MOT ground truth is unavailable.
    
    When ground truth track annotations are not available, we cannot compute
    standard MOT metrics like MOTA and IDF1. However, we can still measure
    aspects of tracking quality through proxy metrics that don't require
    ground truth track IDs.
    
    These proxy metrics provide insights into tracking stability, consistency,
    and behavior that can indicate relative performance differences between
    tracker configurations. While they cannot replace true MOT metrics, they
    are valuable for development and ablation studies on datasets without
    full MOT annotations.
    
    Proxy metrics include track lifetime statistics, ID stability measures,
    fragmentation indicators, and spatial consistency checks. Together, these
    provide a reasonable proxy for tracking quality that correlates with
    true MOT performance.
    """
    
    def __init__(self, fps: float = 30.0):
        """
        Initialize the evaluator.
        
        Args:
            fps: Frame rate of the video for time-based metrics
        """
        self.fps = fps
        self.tracks_by_id: Dict[int, List[TrackResult]] = defaultdict(list)
        self.frame_count = 0
    
    def add_frame(self, results: List[TrackResult], frame_id: int):
        """
        Add tracking results for a single frame.
        
        Args:
            results: List of TrackResult for this frame
            frame_id: Frame number
        """
        self.frame_count = max(self.frame_count, frame_id + 1)
        
        for result in results:
            self.tracks_by_id[result.track_id].append(result)
    
    def add_sequence(self, results: List[TrackResult]):
        """
        Add tracking results for an entire sequence.
        
        Args:
            results: List of all TrackResult for the sequence
        """
        for result in results:
            self.tracks_by_id[result.track_id].append(result)
            self.frame_count = max(self.frame_count, result.frame_id + 1)
    
    def compute_metrics(self) -> Dict[str, Any]:
        """
        Compute proxy metrics from accumulated data.
        
        These metrics provide insights into tracking quality without ground truth.
        They measure track consistency, stability, and reasonable behavior that
        correlate with true tracking performance.
        
        Returns:
            Dictionary containing various proxy metric values.
        """
        if not self.tracks_by_id:
            return self._empty_metrics()
        
        metrics = {}
        
        lifetime_stats = self._compute_lifetime_statistics()
        metrics.update(lifetime_stats)
        
        stability_stats = self._compute_stability_metrics()
        metrics.update(stability_stats)
        
        fragmentation_stats = self._compute_fragmentation_metrics()
        metrics.update(fragmentation_stats)
        
        spatial_stats = self._compute_spatial_consistency()
        metrics.update(spatial_stats)
        
        metrics['total_unique_tracks'] = len(self.tracks_by_id)
        metrics['total_detections'] = sum(len(t) for t in self.tracks_by_id.values())
        metrics['total_frames'] = self.frame_count
        
        return metrics
    
    def _compute_lifetime_statistics(self) -> Dict[str, Any]:
        """Compute track lifetime statistics."""
        lifetimes = []
        lifetime_in_seconds = []
        
        for track_id, results in self.tracks_by_id.items():
            if len(results) < 2:
                continue
            
            frames = sorted([r.frame_id for r in results])
            lifetime = frames[-1] - frames[0] + 1
            lifetimes.append(lifetime)
            lifetime_in_seconds.append(lifetime / self.fps)
        
        if not lifetimes:
            return {
                'avg_track_lifetime_frames': 0,
                'avg_track_lifetime_seconds': 0,
                'median_track_lifetime_frames': 0,
                'max_track_lifetime_seconds': 0,
                'long_tracks_ratio': 0,
            }
        
        return {
            'avg_track_lifetime_frames': float(np.mean(lifetimes)),
            'avg_track_lifetime_seconds': float(np.mean(lifetime_in_seconds)),
            'median_track_lifetime_frames': float(np.median(lifetimes)),
            'max_track_lifetime_seconds': float(np.max(lifetime_in_seconds)),
            'long_tracks_ratio': float(np.mean([l > 30 for l in lifetimes])),
        }
    
    def _compute_stability_metrics(self) -> Dict[str, Any]:
        """Compute ID stability metrics."""
        total_gaps = 0
        total_gap_duration = 0
        tracks_with_gaps = 0
        
        for track_id, results in self.tracks_by_id.items():
            if len(results) < 2:
                continue
            
            frames = sorted([r.frame_id for r in results])
            
            gaps = 0
            gap_duration = 0
            for i in range(1, len(frames)):
                if frames[i] - frames[i-1] > 1:
                    gaps += 1
                    gap_duration += frames[i] - frames[i-1] - 1
            
            if gaps > 0:
                tracks_with_gaps += 1
                total_gaps += gaps
                total_gap_duration += gap_duration
        
        num_tracks = len(self.tracks_by_id)
        
        return {
            'tracks_with_gaps': tracks_with_gaps,
            'tracks_with_gaps_ratio': tracks_with_gaps / max(num_tracks, 1),
            'avg_gaps_per_track': total_gaps / max(num_tracks, 1),
            'avg_gap_duration': total_gap_duration / max(total_gaps, 1),
            'id_stability_score': 1.0 - (tracks_with_gaps / max(num_tracks, 1)),
        }
    
    def _compute_fragmentation_metrics(self) -> Dict[str, Any]:
        """Compute fragmentation metrics using spatial clustering."""
        short_tracks = 0
        very_short_tracks = 0
        
        for track_id, results in self.tracks_by_id.items():
            lifetime = len(results)
            if lifetime < 10:
                very_short_tracks += 1
            elif lifetime < 30:
                short_tracks += 1
        
        num_tracks = len(self.tracks_by_id)
        
        tracks_per_frame = defaultdict(int)
        for track_id, results in self.tracks_by_id.items():
            for r in results:
                tracks_per_frame[r.frame_id] += 1
        
        if tracks_per_frame:
            avg_tracks_per_frame = np.mean(list(tracks_per_frame.values()))
            track_count_variance = np.var(list(tracks_per_frame.values()))
        else:
            avg_tracks_per_frame = 0
            track_count_variance = 0
        
        return {
            'very_short_tracks': very_short_tracks,
            'short_tracks': short_tracks,
            'very_short_ratio': very_short_tracks / max(num_tracks, 1),
            'avg_tracks_per_frame': float(avg_tracks_per_frame),
            'track_count_variance': float(track_count_variance),
            'fragmentation_indicator': (very_short_tracks + 0.5 * short_tracks) / max(num_tracks, 1),
        }
    
    def _compute_spatial_consistency(self) -> Dict[str, Any]:
        """Compute spatial consistency metrics."""
        speed_violations = 0
        total_movements = 0
        max_reasonable_speed = 100
        
        size_changes = []
        direction_changes = []
        
        for track_id, results in self.tracks_by_id.items():
            if len(results) < 2:
                continue
            
            sorted_results = sorted(results, key=lambda r: r.frame_id)
            
            for i in range(1, len(sorted_results)):
                prev = sorted_results[i-1]
                curr = sorted_results[i]
                
                frame_diff = curr.frame_id - prev.frame_id
                if frame_diff == 0:
                    continue
                
                prev_cx = prev.bbox[0] + prev.bbox[2] / 2
                prev_cy = prev.bbox[1] + prev.bbox[3] / 2
                curr_cx = curr.bbox[0] + curr.bbox[2] / 2
                curr_cy = curr.bbox[1] + curr.bbox[3] / 2
                
                distance = np.sqrt((curr_cx - prev_cx)**2 + (curr_cy - prev_cy)**2)
                speed = distance / frame_diff
                
                total_movements += 1
                if speed > max_reasonable_speed:
                    speed_violations += 1
                
                prev_area = prev.bbox[2] * prev.bbox[3]
                curr_area = curr.bbox[2] * curr.bbox[3]
                if prev_area > 0 and curr_area > 0:
                    size_ratio = min(prev_area, curr_area) / max(prev_area, curr_area)
                    size_changes.append(size_ratio)
        
        return {
            'speed_violations': speed_violations,
            'speed_violation_ratio': speed_violations / max(total_movements, 1),
            'avg_size_consistency': float(np.mean(size_changes)) if size_changes else 1.0,
            'spatial_consistency_score': 1.0 - (speed_violations / max(total_movements, 1)),
        }
    
    def _empty_metrics(self) -> Dict[str, Any]:
        """Return empty metrics structure."""
        return {
            'total_unique_tracks': 0,
            'total_detections': 0,
            'total_frames': 0,
            'avg_track_lifetime_frames': 0,
            'avg_track_lifetime_seconds': 0,
            'id_stability_score': 0,
            'fragmentation_indicator': 0,
            'spatial_consistency_score': 0,
        }
    
    def get_summary_string(self, metrics: Dict[str, Any]) -> str:
        """Format metrics as a readable summary string."""
        lines = [
            "=" * 50,
            "Proxy Tracking Metrics (No GT Available)",
            "=" * 50,
            f"Total Unique Tracks: {metrics.get('total_unique_tracks', 0)}",
            f"Total Detections:    {metrics.get('total_detections', 0)}",
            f"Total Frames:        {metrics.get('total_frames', 0)}",
            "-" * 50,
            "Track Lifetime:",
            f"  Average: {metrics.get('avg_track_lifetime_seconds', 0):.2f}s",
            f"  Median:  {metrics.get('median_track_lifetime_frames', 0):.0f} frames",
            f"  Max:     {metrics.get('max_track_lifetime_seconds', 0):.2f}s",
            "-" * 50,
            "Quality Indicators:",
            f"  ID Stability Score:        {metrics.get('id_stability_score', 0):.2%}",
            f"  Spatial Consistency Score: {metrics.get('spatial_consistency_score', 0):.2%}",
            f"  Fragmentation Indicator:   {metrics.get('fragmentation_indicator', 0):.2%}",
            "-" * 50,
            f"Tracks with Gaps: {metrics.get('tracks_with_gaps', 0)}",
            f"Speed Violations: {metrics.get('speed_violations', 0)}",
            "=" * 50,
        ]
        return "\n".join(lines)
    
    def reset(self):
        """Reset accumulated data."""
        self.tracks_by_id = defaultdict(list)
        self.frame_count = 0
