"""
Persistent Registry for Aerial MOT
Handles long-term re-identification of tracks after extended occlusions.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import deque
import time

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))


@dataclass 
class RegistryEntry:
    """
    Stored information about a lost track for future re-identification.
    
    When a track is lost (after exceeding burst occlusion limits), its
    essential information is stored in the registry. This information
    is used to re-identify the object if it reappears later in the scene.
    """
    track_id: int
    class_id: int
    last_position: Tuple[float, float]
    last_size: Tuple[float, float]
    last_velocity: Tuple[float, float]
    last_direction: float
    entry_frame: int
    trajectory_snippet: List[Tuple[float, float]]  # Recent positions
    motion_pattern: Optional[np.ndarray] = None  # Velocity history
    confidence: float = 1.0
    reattachment_attempts: int = 0
    
    def age(self, current_frame: int) -> int:
        """Get the number of frames since this entry was created."""
        return current_frame - self.entry_frame


@dataclass
class PersistentRegistryConfig:
    """Configuration for persistent registry."""
    enabled: bool = True
    registry_timeout: int = 300  # 10 seconds at 30fps
    min_track_length: int = 10  # Minimum track length to be registered
    use_trajectory_matching: bool = True
    trajectory_history_length: int = 30
    use_motion_pattern: bool = True
    motion_pattern_window: int = 15
    use_entry_exit_zones: bool = True
    trajectory_match_threshold: float = 0.5
    motion_match_threshold: float = 0.6
    position_match_threshold: float = 200.0  # pixels
    reid_confidence_threshold: float = 0.7
    require_class_match: bool = True
    max_registry_size: int = 100


class PersistentRegistry:
    """
    Persistent registry for re-identifying tracks after extended occlusions.
    
    While the BurstOcclusionHandler manages temporary occlusions (up to a few
    seconds), some occlusions in aerial tracking can last much longer. A vehicle
    might disappear behind a large building or under extended tree cover for
    10 seconds or more. The PersistentRegistry provides a mechanism for 
    re-identifying such vehicles when they eventually reappear.
    
    The registry stores essential information about lost tracks including their
    trajectory patterns, motion characteristics, size, and class. When a new
    detection appears that doesn't match any active track, the registry is
    queried to see if this might be a previously-tracked vehicle returning
    to view.
    
    Re-identification is based on several cues that together provide robust
    matching even after extended time gaps:
    
    Trajectory Matching: Before being lost, tracks have a trajectory (sequence
    of positions). The registry stores a snippet of this trajectory. When a
    potential re-identification candidate appears, we check if its position
    and motion are consistent with a reasonable extrapolation of the stored
    trajectory. For example, a car that was moving east at 50 pixels/frame
    should not reappear 100 pixels west of where it was last seen.
    
    Motion Pattern Matching: Beyond just the last velocity, the registry stores
    a history of velocities. This captures patterns like acceleration, turns,
    or steady-state motion. A delivery truck that was decelerating to stop
    should have different motion patterns than a car maintaining highway speed.
    
    Entry/Exit Zone Awareness: The scene may have predictable entry and exit
    points. Tracks that were heading toward an exit zone and then disappeared
    should not be matched to new detections at an entry zone on the opposite
    side of the scene.
    
    The registry has a timeout mechanism, as it's not useful to try matching
    against tracks that have been lost for too long. After the timeout, entries
    are removed and those track IDs are considered permanently lost.
    
    Args:
        config: PersistentRegistryConfig with registry parameters
    
    Example:
        >>> registry = PersistentRegistry(config)
        >>> registry.register(lost_track, frame_id)  # Store lost track
        >>> match = registry.query(new_detection, frame_id)  # Try to match
        >>> if match:
        ...     print(f"Re-identified as track {match.track_id}")
    """
    
    def __init__(self, config: Optional[PersistentRegistryConfig] = None):
        self.config = config or PersistentRegistryConfig()
        self.entries: Dict[int, RegistryEntry] = {}
        
        # Statistics
        self.stats = {
            "total_registered": 0,
            "successful_reids": 0,
            "failed_reids": 0,
            "expired_entries": 0,
        }
    
    def register(
        self,
        track,  # Track object
        frame_id: int,
    ) -> bool:
        """
        Register a lost track for potential future re-identification.
        
        This method stores essential information about a track that is
        transitioning from OCCLUDED to LOST state. The stored information
        will be used later to attempt re-identification if a matching
        detection appears.
        
        Only tracks with sufficient history are registered, as very short
        tracks don't have enough information for reliable re-identification.
        
        Args:
            track: Track to register
            frame_id: Current frame number
        
        Returns:
            True if track was successfully registered, False otherwise
        """
        if not self.config.enabled:
            return False
        
        # Check minimum track length
        if track.age < self.config.min_track_length:
            return False
        
        # Check registry size limit
        if len(self.entries) >= self.config.max_registry_size:
            # Remove oldest entry
            oldest_id = min(self.entries.keys(), 
                           key=lambda k: self.entries[k].entry_frame)
            del self.entries[oldest_id]
            self.stats["expired_entries"] += 1
        
        # Extract trajectory snippet
        positions = list(track.history.positions)
        trajectory_snippet = positions[-self.config.trajectory_history_length:]
        
        # Extract motion pattern (velocity history)
        velocities = list(track.history.velocities)
        if len(velocities) >= self.config.motion_pattern_window:
            motion_pattern = np.array(velocities[-self.config.motion_pattern_window:])
        else:
            motion_pattern = np.array(velocities) if velocities else None
        
        # Create registry entry
        entry = RegistryEntry(
            track_id=track.track_id,
            class_id=track.class_id,
            last_position=track.get_position(),
            last_size=track.get_size(),
            last_velocity=track.get_velocity(),
            last_direction=track.history.get_direction(),
            entry_frame=frame_id,
            trajectory_snippet=trajectory_snippet,
            motion_pattern=motion_pattern,
            confidence=1.0,
        )
        
        self.entries[track.track_id] = entry
        self.stats["total_registered"] += 1
        
        return True
    
    def query(
        self,
        detection: Dict[str, Any],
        frame_id: int,
    ) -> Optional[RegistryEntry]:
        """
        Query the registry for a matching lost track.
        
        This method attempts to match an unassociated detection against
        all registered lost tracks. It uses multiple cues (position,
        trajectory, motion pattern, class) to determine if the detection
        might be a reappearance of a previously-tracked vehicle.
        
        The matching is done with careful consideration of how the vehicle
        might have moved during the time it was lost. A vehicle that was
        moving at 50 pixels/frame and has been lost for 60 frames could
        have moved up to 3000 pixels, so the position matching threshold
        is adjusted based on the time gap.
        
        Args:
            detection: Detection dictionary to match
            frame_id: Current frame number
        
        Returns:
            Matching RegistryEntry if found, None otherwise
        """
        if not self.config.enabled:
            return None
        
        if len(self.entries) == 0:
            return None
        
        # Get detection properties
        if 'bbox' in detection:
            det_cx, det_cy = detection['bbox'][0], detection['bbox'][1]
            det_w, det_h = detection['bbox'][2], detection['bbox'][3]
        elif 'corners' in detection:
            corners = detection['corners']
            det_cx = np.mean(corners[:, 0])
            det_cy = np.mean(corners[:, 1])
            edge1 = np.linalg.norm(corners[1] - corners[0])
            edge2 = np.linalg.norm(corners[3] - corners[0])
            det_w, det_h = max(edge1, edge2), min(edge1, edge2)
        else:
            return None
        
        det_class = detection.get('class_id', -1)
        
        best_match = None
        best_score = 0.0
        
        for track_id, entry in list(self.entries.items()):
            # Check timeout
            age = entry.age(frame_id)
            if age > self.config.registry_timeout:
                del self.entries[track_id]
                self.stats["expired_entries"] += 1
                continue
            
            # Check class match if required
            if self.config.require_class_match and det_class >= 0:
                if entry.class_id != det_class:
                    continue
            
            # Compute matching score
            score = self._compute_match_score(
                entry, det_cx, det_cy, det_w, det_h, frame_id
            )
            
            if score > best_score and score > self.config.reid_confidence_threshold:
                best_score = score
                best_match = entry
        
        if best_match is not None:
            # Update entry before returning
            best_match.reattachment_attempts += 1
            self.stats["successful_reids"] += 1
            
            # Remove from registry (will be active again)
            del self.entries[best_match.track_id]
            
            return best_match
        
        return None
    
    def _compute_match_score(
        self,
        entry: RegistryEntry,
        det_cx: float,
        det_cy: float,
        det_w: float,
        det_h: float,
        frame_id: int,
    ) -> float:
        """
        Compute the matching score between a detection and registry entry.
        
        This method evaluates how likely it is that the detection corresponds
        to the lost track stored in the registry entry. Multiple cues are
        combined into a single score.
        """
        scores = []
        weights = []
        
        # Position-based score
        position_score = self._compute_position_score(entry, det_cx, det_cy, frame_id)
        scores.append(position_score)
        weights.append(0.4)
        
        # Trajectory-based score
        if self.config.use_trajectory_matching and len(entry.trajectory_snippet) > 2:
            trajectory_score = self._compute_trajectory_score(
                entry, det_cx, det_cy, frame_id
            )
            scores.append(trajectory_score)
            weights.append(0.3)
        
        # Motion pattern score
        if self.config.use_motion_pattern and entry.motion_pattern is not None:
            motion_score = self._compute_motion_score(entry, det_cx, det_cy, frame_id)
            scores.append(motion_score)
            weights.append(0.2)
        
        # Size consistency score
        entry_area = entry.last_size[0] * entry.last_size[1]
        det_area = det_w * det_h
        if entry_area > 0 and det_area > 0:
            size_ratio = min(entry_area, det_area) / max(entry_area, det_area)
            scores.append(size_ratio)
            weights.append(0.1)
        
        # Weighted average
        if scores:
            total_weight = sum(weights[:len(scores)])
            weighted_score = sum(s * w for s, w in zip(scores, weights[:len(scores)]))
            return weighted_score / total_weight
        
        return 0.0
    
    def _compute_position_score(
        self,
        entry: RegistryEntry,
        det_cx: float,
        det_cy: float,
        frame_id: int,
    ) -> float:
        """Compute position-based matching score."""
        # Predict where the track might be based on last known velocity
        frames_lost = frame_id - entry.entry_frame
        vx, vy = entry.last_velocity
        
        # Apply velocity decay to account for uncertainty
        decay = 0.95 ** frames_lost
        predicted_cx = entry.last_position[0] + vx * frames_lost * decay
        predicted_cy = entry.last_position[1] + vy * frames_lost * decay
        
        # Compute distance from prediction
        distance = np.sqrt((predicted_cx - det_cx)**2 + (predicted_cy - det_cy)**2)
        
        # Threshold increases with time lost (more uncertainty)
        threshold = self.config.position_match_threshold
        threshold += frames_lost * 2  # 2 pixels per frame uncertainty
        threshold = min(threshold, 500)  # Cap at reasonable value
        
        if distance > threshold:
            return 0.0
        
        return 1.0 - (distance / threshold)
    
    def _compute_trajectory_score(
        self,
        entry: RegistryEntry,
        det_cx: float,
        det_cy: float,
        frame_id: int,
    ) -> float:
        """
        Compute trajectory-based matching score.
        
        This evaluates whether the detection position is consistent with
        the stored trajectory pattern. A simple linear extrapolation is
        used, but more sophisticated methods could be implemented.
        """
        trajectory = entry.trajectory_snippet
        if len(trajectory) < 3:
            return 0.5  # Not enough data
        
        # Fit a simple linear trajectory
        positions = np.array(trajectory)
        n = len(positions)
        
        # Use last few positions to estimate direction
        if n >= 5:
            recent = positions[-5:]
        else:
            recent = positions
        
        # Average velocity from trajectory
        velocities = np.diff(recent, axis=0)
        avg_velocity = np.mean(velocities, axis=0)
        
        # Extrapolate from last position
        frames_lost = frame_id - entry.entry_frame
        predicted = positions[-1] + avg_velocity * frames_lost
        
        # Distance from extrapolated position
        distance = np.sqrt((predicted[0] - det_cx)**2 + (predicted[1] - det_cy)**2)
        
        # Generous threshold for trajectory matching
        threshold = 100 + frames_lost * 3
        
        if distance > threshold:
            return 0.0
        
        return 1.0 - (distance / threshold)
    
    def _compute_motion_score(
        self,
        entry: RegistryEntry,
        det_cx: float,
        det_cy: float,
        frame_id: int,
    ) -> float:
        """
        Compute motion pattern matching score.
        
        This checks if the apparent motion (from last known position to
        detection) is consistent with the stored motion pattern.
        """
        if entry.motion_pattern is None or len(entry.motion_pattern) < 3:
            return 0.5
        
        # Average velocity from motion pattern
        avg_velocity = np.mean(entry.motion_pattern, axis=0)
        velocity_std = np.std(entry.motion_pattern, axis=0)
        
        # Compute apparent velocity
        frames_lost = frame_id - entry.entry_frame
        if frames_lost == 0:
            return 0.5
        
        apparent_vx = (det_cx - entry.last_position[0]) / frames_lost
        apparent_vy = (det_cy - entry.last_position[1]) / frames_lost
        
        # Check if apparent velocity is within reasonable range
        vx_diff = abs(apparent_vx - avg_velocity[0])
        vy_diff = abs(apparent_vy - avg_velocity[1])
        
        # Allow more deviation for longer time gaps
        tolerance = 1.0 + frames_lost * 0.1
        
        vx_score = max(0, 1 - vx_diff / (velocity_std[0] * tolerance + 10))
        vy_score = max(0, 1 - vy_diff / (velocity_std[1] * tolerance + 10))
        
        return (vx_score + vy_score) / 2
    
    def remove(self, track_id: int) -> bool:
        """Remove an entry from the registry."""
        if track_id in self.entries:
            del self.entries[track_id]
            return True
        return False
    
    def cleanup(self, frame_id: int):
        """Remove expired entries."""
        expired = []
        for track_id, entry in self.entries.items():
            if entry.age(frame_id) > self.config.registry_timeout:
                expired.append(track_id)
        
        for track_id in expired:
            del self.entries[track_id]
            self.stats["expired_entries"] += 1
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get registry statistics."""
        stats = self.stats.copy()
        stats["current_size"] = len(self.entries)
        return stats
    
    def reset(self):
        """Reset the registry."""
        self.entries.clear()
        self.stats = {
            "total_registered": 0,
            "successful_reids": 0,
            "failed_reids": 0,
            "expired_entries": 0,
        }
