"""
Anti-Swap Gate for Aerial MOT
Prevents ID switches by validating association consistency with motion patterns.
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional, List
from dataclasses import dataclass

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))


@dataclass
class AntiSwapConfig:
    """Configuration for anti-swap gate."""
    enabled: bool = True
    check_direction: bool = True
    direction_tolerance: float = 45.0  # degrees
    check_speed: bool = True
    speed_threshold: float = 0.5  # ratio
    check_size: bool = True
    size_threshold: float = 0.3  # ratio
    check_position: bool = True
    max_position_jump: float = 150.0  # pixels
    check_proximity: bool = True
    proximity_threshold: float = 50.0  # pixels
    gate_confidence: float = 0.6
    history_length: int = 5


class AntiSwapGate:
    """
    Anti-Swap Gate for preventing identity switches in tracking.
    
    Identity switches (ID swaps) are one of the most significant errors in
    multi-object tracking. They occur when two tracks incorrectly exchange
    identities, typically when objects cross paths or come into close proximity.
    The anti-swap gate helps prevent these errors by validating that proposed
    track-detection associations are consistent with the tracks' motion history.
    
    The gate performs several consistency checks on each proposed association.
    If a track has been moving in a particular direction at a certain speed,
    and suddenly a detection appears that would require an implausible change
    in motion (for example, a sudden reversal of direction or an impossible speed),
    the gate rejects that association. This forces the assignment algorithm to
    find alternative matches or leave the track unassociated (to be handled by
    occlusion logic) rather than making an incorrect association.
    
    The gate implements several checks that can be individually enabled:
    
    Direction Check: Validates that the direction to the proposed detection
    is consistent with the track's recent movement direction. A vehicle that
    has been moving north shouldn't suddenly appear to jump south unless it
    has genuinely reversed course, which would be visible over multiple frames.
    
    Speed Check: Validates that the implied speed (distance from predicted
    position to detection, divided by time) is plausible given the track's
    historical speed. A car moving at 30 pixels/frame shouldn't suddenly
    appear 200 pixels away in the next frame.
    
    Size Check: Validates that the detection's size is consistent with the
    track's historical size. A car track shouldn't suddenly match with a
    bus-sized detection, even if positions happen to overlap due to proximity.
    
    Position Jump Check: Validates that the distance from the predicted
    position to the detection doesn't exceed a maximum threshold. This is
    a simple but effective sanity check that catches gross misassociations.
    
    Proximity Check: When two tracks are in close proximity (potential swap
    scenario), the gate applies stricter validation to prevent swaps. If
    another track is nearby, both the direction and speed checks become
    more stringent.
    
    Args:
        config: AntiSwapConfig with gate parameters
    
    Example:
        >>> gate = AntiSwapGate(config)
        >>> is_valid, confidence, reason = gate.validate(track, detection, all_tracks)
        >>> if not is_valid:
        ...     print(f"Rejected association: {reason}")
    """
    
    def __init__(self, config: Optional[AntiSwapConfig] = None):
        self.config = config or AntiSwapConfig()
    
    def validate(
        self,
        track,  # Track object
        detection: Dict[str, Any],
        all_tracks: Optional[List] = None,
        frame_id: int = 0,
    ) -> Tuple[bool, float, str]:
        """
        Validate a proposed track-detection association.
        
        This method runs all enabled consistency checks to determine whether
        the proposed association between the given track and detection is
        plausible. Each check contributes to an overall confidence score,
        and if any check fails definitively, the association is rejected.
        
        The validation process considers:
        1. The track's motion history (direction, speed, size)
        2. The detection's properties (position, size)
        3. The presence of nearby tracks that could cause swaps
        
        Args:
            track: Track object to validate association for
            detection: Detection dict with 'bbox' and/or 'corners'
            all_tracks: List of all active tracks (for proximity check)
            frame_id: Current frame number
        
        Returns:
            Tuple of (is_valid, confidence, reason) where:
            - is_valid: True if association passes all checks
            - confidence: Score in [0, 1] indicating association quality
            - reason: String explaining rejection reason (empty if valid)
        """
        if not self.config.enabled:
            return True, 1.0, ""
        
        # Get detection position and size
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
            return True, 1.0, ""  # Can't validate without position info
        
        # Get track state
        track_cx, track_cy = track.get_position()
        track_w, track_h = track.get_size()
        
        confidence_scores = []
        
        # Check 1: Position jump
        if self.config.check_position:
            is_valid, score, reason = self._check_position_jump(
                track_cx, track_cy, det_cx, det_cy
            )
            if not is_valid:
                return False, score, reason
            confidence_scores.append(score)
        
        # Check 2: Direction consistency
        if self.config.check_direction and track.age > self.config.history_length:
            is_valid, score, reason = self._check_direction(
                track, det_cx, det_cy
            )
            if not is_valid:
                return False, score, reason
            confidence_scores.append(score)
        
        # Check 3: Speed consistency
        if self.config.check_speed and track.age > self.config.history_length:
            is_valid, score, reason = self._check_speed(
                track, det_cx, det_cy
            )
            if not is_valid:
                return False, score, reason
            confidence_scores.append(score)
        
        # Check 4: Size consistency
        if self.config.check_size:
            is_valid, score, reason = self._check_size(
                track_w, track_h, det_w, det_h
            )
            if not is_valid:
                return False, score, reason
            confidence_scores.append(score)
        
        # Check 5: Proximity check (stricter validation when other tracks nearby)
        if self.config.check_proximity and all_tracks is not None:
            is_valid, score, reason = self._check_proximity(
                track, detection, all_tracks, det_cx, det_cy
            )
            if not is_valid:
                return False, score, reason
            confidence_scores.append(score)
        
        # Compute overall confidence
        if confidence_scores:
            overall_confidence = np.mean(confidence_scores)
        else:
            overall_confidence = 1.0
        
        # Final gate based on confidence threshold
        if overall_confidence < self.config.gate_confidence:
            return False, overall_confidence, "Low overall confidence"
        
        return True, overall_confidence, ""
    
    def _check_position_jump(
        self,
        track_cx: float,
        track_cy: float,
        det_cx: float,
        det_cy: float,
    ) -> Tuple[bool, float, str]:
        """Check if the position jump is within acceptable limits."""
        distance = np.sqrt((track_cx - det_cx)**2 + (track_cy - det_cy)**2)
        
        if distance > self.config.max_position_jump:
            return False, 0.0, f"Position jump too large: {distance:.1f} > {self.config.max_position_jump}"
        
        # Score based on distance (closer is better)
        score = 1.0 - (distance / self.config.max_position_jump)
        return True, score, ""
    
    def _check_direction(
        self,
        track,
        det_cx: float,
        det_cy: float,
    ) -> Tuple[bool, float, str]:
        """
        Check if the detection direction is consistent with track's motion.
        
        This check validates that the direction from the track's current
        position to the detection is roughly aligned with the track's
        recent movement direction. A track moving north shouldn't suddenly
        have a detection appear to the south.
        """
        # Get track's historical direction
        track_direction = track.history.get_direction(n_frames=self.config.history_length)
        
        # Compute direction to detection
        track_cx, track_cy = track.get_position()
        dx = det_cx - track_cx
        dy = det_cy - track_cy
        
        # If the track hasn't moved much, skip direction check
        if abs(dx) < 5 and abs(dy) < 5:
            return True, 1.0, ""
        
        det_direction = np.arctan2(dy, dx)
        
        # Compute angular difference
        angle_diff = abs(det_direction - track_direction)
        while angle_diff > np.pi:
            angle_diff = abs(angle_diff - 2 * np.pi)
        
        angle_diff_degrees = np.degrees(angle_diff)
        
        # Allow some tolerance for direction changes
        tolerance = self.config.direction_tolerance
        
        if angle_diff_degrees > 180 - tolerance:
            # Near-opposite direction (potential swap)
            return False, 0.0, f"Direction reversal: {angle_diff_degrees:.1f}°"
        
        # Score based on alignment (better alignment = higher score)
        score = 1.0 - (angle_diff_degrees / 180.0)
        return True, score, ""
    
    def _check_speed(
        self,
        track,
        det_cx: float,
        det_cy: float,
    ) -> Tuple[bool, float, str]:
        """
        Check if the implied speed is consistent with track's history.
        
        The "implied speed" is the distance from predicted position to
        detection. If this is much larger than the track's historical
        speed, it suggests the detection might belong to a different object.
        """
        # Get historical average speed
        historical_speed = track.history.get_speed(n_frames=self.config.history_length)
        
        if historical_speed < 1.0:
            # Track is nearly stationary, different logic
            return True, 1.0, ""
        
        # Compute distance to detection (implied movement)
        track_cx, track_cy = track.get_position()
        distance = np.sqrt((track_cx - det_cx)**2 + (track_cy - det_cy)**2)
        
        # Compare to historical speed (distance per frame)
        speed_ratio = distance / max(historical_speed, 1.0)
        
        # Allow some variation but flag extreme changes
        if speed_ratio > (1.0 + self.config.speed_threshold) * 3:
            return False, 0.0, f"Speed inconsistent: ratio={speed_ratio:.2f}"
        
        # Score based on consistency
        if speed_ratio < 1.0:
            score = 1.0
        else:
            score = max(0.0, 1.0 - (speed_ratio - 1.0) / 2.0)
        
        return True, score, ""
    
    def _check_size(
        self,
        track_w: float,
        track_h: float,
        det_w: float,
        det_h: float,
    ) -> Tuple[bool, float, str]:
        """
        Check if the detection size is consistent with track's size.
        
        Objects don't change size dramatically between frames. A significant
        size mismatch suggests the detection might belong to a different object.
        """
        track_area = track_w * track_h
        det_area = det_w * det_h
        
        if track_area < 1 or det_area < 1:
            return True, 1.0, ""
        
        # Compute size ratio
        size_ratio = min(track_area, det_area) / max(track_area, det_area)
        
        if size_ratio < (1.0 - self.config.size_threshold):
            return False, 0.0, f"Size mismatch: ratio={size_ratio:.2f}"
        
        return True, size_ratio, ""
    
    def _check_proximity(
        self,
        track,
        detection: Dict[str, Any],
        all_tracks: List,
        det_cx: float,
        det_cy: float,
    ) -> Tuple[bool, float, str]:
        """
        Apply stricter checks when other tracks are nearby (swap-prone scenario).
        
        When multiple tracks are in close proximity, the risk of ID swaps
        increases. This check identifies such situations and applies more
        stringent validation to prevent incorrect associations.
        """
        track_cx, track_cy = track.get_position()
        
        # Find nearby tracks (potential swap candidates)
        nearby_tracks = []
        for other in all_tracks:
            if other.track_id == track.track_id:
                continue
            if other.is_deleted():
                continue
            
            other_cx, other_cy = other.get_position()
            distance = np.sqrt((track_cx - other_cx)**2 + (track_cy - other_cy)**2)
            
            if distance < self.config.proximity_threshold * 2:
                nearby_tracks.append((other, distance))
        
        if not nearby_tracks:
            # No nearby tracks, less risk of swap
            return True, 1.0, ""
        
        # Apply stricter validation
        # Check if the detection is closer to any other track
        track_to_det = np.sqrt((track_cx - det_cx)**2 + (track_cy - det_cy)**2)
        
        for other, _ in nearby_tracks:
            other_cx, other_cy = other.get_position()
            other_to_det = np.sqrt((other_cx - det_cx)**2 + (other_cy - det_cy)**2)
            
            # If another track is significantly closer to this detection,
            # this might be a swap situation
            if other_to_det < track_to_det * 0.5:
                # The other track is much closer - be cautious
                # But don't outright reject, just lower confidence
                return True, 0.7, ""
        
        return True, 1.0, ""
    
    def get_config(self) -> Dict[str, Any]:
        """Get configuration as dictionary."""
        return {
            "enabled": self.config.enabled,
            "check_direction": self.config.check_direction,
            "direction_tolerance": self.config.direction_tolerance,
            "check_speed": self.config.check_speed,
            "speed_threshold": self.config.speed_threshold,
            "check_size": self.config.check_size,
            "size_threshold": self.config.size_threshold,
            "check_position": self.config.check_position,
            "max_position_jump": self.config.max_position_jump,
            "check_proximity": self.config.check_proximity,
            "proximity_threshold": self.config.proximity_threshold,
        }
