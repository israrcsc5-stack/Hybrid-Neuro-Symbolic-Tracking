"""
Track Class for Aerial MOT
Represents a single tracked object with state history and lifecycle management.

Enhanced with:
- Lost target bank support for ID recovery
- Last known class tracking for occlusion handling
- Inherited identity support
"""

import numpy as np
from enum import Enum, auto
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from collections import deque
import time


class TrackState(Enum):
    """
    Enumeration of possible track states.
    
    The track lifecycle moves through these states based on detection associations
    and the passage of time. This state machine enables different handling for
    tracks at different stages of their lifecycle.
    
    State Transitions:
    - TENTATIVE -> CONFIRMED: After n_init consecutive detections
    - TENTATIVE -> DELETED: If not confirmed within max_age frames
    - CONFIRMED -> OCCLUDED: When no detection association for several frames
    - OCCLUDED -> CONFIRMED: When re-associated with a detection
    - OCCLUDED -> LOST: After extended occlusion beyond burst threshold
    - LOST -> CONFIRMED: If re-identified by the persistent registry
    - LOST -> DELETED: After registry timeout
    - Any state -> DELETED: When track is terminated
    """
    TENTATIVE = auto()   # New track, not yet confirmed (needs n_init consecutive matches)
    CONFIRMED = auto()   # Active track with recent detections
    OCCLUDED = auto()    # Temporarily occluded (burst occlusion handling)
    LOST = auto()        # Lost for extended period (in persistent registry)
    DELETED = auto()     # Marked for removal


@dataclass
class TrackHistory:
    """
    Historical data for a track used in motion analysis and re-identification.
    
    This class stores the temporal history of a track's positions, velocities,
    sizes, and other attributes. This history is essential for:
    1. Motion prediction during occlusions
    2. Anti-swap gate consistency checks
    3. Re-identification after long occlusions
    4. Trajectory visualization and analysis
    """
    max_length: int = 100
    
    # Position history: [(cx, cy), ...]
    positions: deque = field(default_factory=lambda: deque(maxlen=100))
    
    # Velocity history: [(vx, vy), ...]
    velocities: deque = field(default_factory=lambda: deque(maxlen=100))
    
    # Size history: [(w, h), ...]
    sizes: deque = field(default_factory=lambda: deque(maxlen=100))
    
    # Angle history: [angle, ...]
    angles: deque = field(default_factory=lambda: deque(maxlen=100))
    
    # Confidence history: [conf, ...]
    confidences: deque = field(default_factory=lambda: deque(maxlen=100))
    
    # Frame IDs when track was detected (not predicted)
    detection_frames: deque = field(default_factory=lambda: deque(maxlen=100))
    
    def __post_init__(self):
        """Initialize deques with proper max length."""
        self.positions = deque(maxlen=self.max_length)
        self.velocities = deque(maxlen=self.max_length)
        self.sizes = deque(maxlen=self.max_length)
        self.angles = deque(maxlen=self.max_length)
        self.confidences = deque(maxlen=self.max_length)
        self.detection_frames = deque(maxlen=self.max_length)
    
    def add(
        self,
        position: Tuple[float, float],
        velocity: Optional[Tuple[float, float]] = None,
        size: Optional[Tuple[float, float]] = None,
        angle: Optional[float] = None,
        confidence: Optional[float] = None,
        frame_id: Optional[int] = None,
        is_detection: bool = True,
    ):
        """Add a new observation to the history."""
        self.positions.append(position)
        
        if velocity is not None:
            self.velocities.append(velocity)
        
        if size is not None:
            self.sizes.append(size)
        
        if angle is not None:
            self.angles.append(angle)
        
        if confidence is not None:
            self.confidences.append(confidence)
        
        if is_detection and frame_id is not None:
            self.detection_frames.append(frame_id)
    
    def get_average_velocity(self, n_frames: int = 10) -> Tuple[float, float]:
        """Get average velocity over recent frames."""
        if len(self.velocities) == 0:
            return (0.0, 0.0)
        
        recent = list(self.velocities)[-n_frames:]
        avg_vx = np.mean([v[0] for v in recent])
        avg_vy = np.mean([v[1] for v in recent])
        return (float(avg_vx), float(avg_vy))
    
    def get_average_size(self, n_frames: int = 10) -> Tuple[float, float]:
        """Get average size over recent frames."""
        if len(self.sizes) == 0:
            return (0.0, 0.0)
        
        recent = list(self.sizes)[-n_frames:]
        avg_w = np.mean([s[0] for s in recent])
        avg_h = np.mean([s[1] for s in recent])
        return (float(avg_w), float(avg_h))
    
    def get_direction(self, n_frames: int = 5) -> float:
        """Get movement direction in radians based on recent positions."""
        if len(self.positions) < 2:
            return 0.0
        
        recent = list(self.positions)[-n_frames:]
        if len(recent) < 2:
            return 0.0
        
        dx = recent[-1][0] - recent[0][0]
        dy = recent[-1][1] - recent[0][1]
        return float(np.arctan2(dy, dx))
    
    def get_speed(self, n_frames: int = 5) -> float:
        """Get average speed over recent frames."""
        if len(self.positions) < 2:
            return 0.0
        
        recent = list(self.positions)[-n_frames:]
        if len(recent) < 2:
            return 0.0
        
        total_dist = 0.0
        for i in range(1, len(recent)):
            dx = recent[i][0] - recent[i-1][0]
            dy = recent[i][1] - recent[i-1][1]
            total_dist += np.sqrt(dx*dx + dy*dy)
        
        return total_dist / (len(recent) - 1)


class Track:
    """
    Represents a single tracked object in the multi-object tracking system.
    
    Enhanced features:
    1. Lost target bank support - tracks can be recovered with original IDs
    2. Last known class tracking - maintains class identity through occlusions
    3. Inherited identity - new tracks can inherit from lost targets
    4. Motion prediction using Kalman filter during occlusions
    5. Support for oriented bounding boxes (OBB)
    
    Args:
        track_id: Unique identifier for this track
        bbox: Initial bounding box as (cx, cy, w, h, angle)
        class_id: Object class index
        confidence: Detection confidence score
        frame_id: Frame number where track was created
        n_init: Number of consecutive detections required for confirmation
        max_age: Maximum frames without detection before deletion
    """
    
    _id_counter = 0  # Class-level counter for unique IDs
    
    # Class names for display
    CLASS_NAMES = ["bike", "bus", "car", "other", "taxi", "truck"]
    
    def __init__(
        self,
        track_id: Optional[int] = None,
        bbox: Tuple[float, float, float, float, float] = (0, 0, 0, 0, 0),
        class_id: int = 0,
        confidence: float = 0.0,
        frame_id: int = 0,
        n_init: int = 3,
        max_age: int = 30,
        corners: Optional[np.ndarray] = None,
    ):
        # Assign unique ID if not provided
        if track_id is None:
            Track._id_counter += 1
            track_id = Track._id_counter
        
        self.track_id = track_id
        self.class_id = class_id
        self.confidence = confidence
        self.n_init = n_init
        self.max_age = max_age
        
        # Bounding box: (cx, cy, w, h, angle)
        self.bbox = np.array(bbox, dtype=float)
        self.corners = corners  # Optional: (4, 2) corner points
        
        # Lifecycle management
        self.state = TrackState.TENTATIVE
        self.hits = 1  # Number of detection associations
        self.age = 0   # Total frames since creation
        self.time_since_update = 0  # Frames since last detection
        
        # Frame tracking
        self.start_frame = frame_id
        self.last_detection_frame = frame_id
        
        # Initialize Kalman filter (done externally for flexibility)
        self.kf = None  # Will be set by tracker
        
        # Occlusion tracking
        self.occlusion_count = 0  # Consecutive frames in occlusion
        self.total_occlusion_frames = 0  # Total frames spent occluded
        
        # Anti-swap gate data
        self.last_velocity = (0.0, 0.0)
        self.last_direction = 0.0
        self.last_size = (bbox[2], bbox[3])
        
        # ========== Lost target bank support ==========
        # Last confirmed class (when we had a good detection)
        self.last_confirmed_class_id = class_id
        self.last_confirmed_confidence = confidence
        
        # Inherited identity from lost target bank
        self.inherited_from_lost: Optional[Dict[str, Any]] = None
        
        # Motion history for prediction during occlusion (MUST be before _add_to_history)
        self.motion_history = deque(maxlen=10)
        
        # Track creation timestamp
        self.creation_time = time.time()
        
        # History for motion analysis (call AFTER motion_history is initialized)
        self.history = TrackHistory()
        self._add_to_history(frame_id, is_detection=True)
    
    @classmethod
    def reset_id_counter(cls, start_id: int = 0):
        """Reset the track ID counter (useful for new sequences)."""
        cls._id_counter = start_id
    
    @classmethod
    def get_class_name(cls, class_id: int) -> str:
        """Get the class name for a given class ID."""
        if 0 <= class_id < len(cls.CLASS_NAMES):
            return cls.CLASS_NAMES[class_id]
        return f"cls{class_id}"
    
    def get_display_class_name(self) -> str:
        """
        Get the class name for display, considering inherited identity and occlusion.
        
        Priority:
        1. If inherited from lost target, use inherited class
        2. If occluded, use last confirmed class
        3. Otherwise, use current class
        """
        # If we inherited identity from a lost target, use that class
        if self.inherited_from_lost is not None:
            inherited_class = self.inherited_from_lost.get('class_id', self.class_id)
            return self.get_class_name(inherited_class)
        
        # If occluded, use last confirmed class
        if self.is_occluded() and self.last_confirmed_class_id is not None:
            return self.get_class_name(self.last_confirmed_class_id)
        
        # Otherwise, use current class
        return self.get_class_name(self.class_id)
    
    def _add_to_history(self, frame_id: int, is_detection: bool = True):
        """Add current state to history."""
        position = (self.bbox[0], self.bbox[1])
        size = (self.bbox[2], self.bbox[3])
        angle = self.bbox[4]
        
        velocity = None
        if self.kf is not None:
            velocity = self.get_velocity()
        
        self.history.add(
            position=position,
            velocity=velocity,
            size=size,
            angle=angle,
            confidence=self.confidence,
            frame_id=frame_id,
            is_detection=is_detection,
        )
        
        # Also add to simpler motion history
        if len(self.motion_history) > 0:
            prev_pos = self.motion_history[-1][:2]
            vx = position[0] - prev_pos[0]
            vy = position[1] - prev_pos[1]
            self.motion_history.append((position[0], position[1], vx, vy))
        else:
            self.motion_history.append((position[0], position[1], 0.0, 0.0))
    
    def predict(self) -> np.ndarray:
        """
        Perform Kalman filter prediction step.
        
        Returns:
            Predicted bounding box as (cx, cy, w, h, angle)
        """
        if self.kf is not None:
            self.bbox = self.kf.predict()
        
        self.age += 1
        self.time_since_update += 1
        
        return self.bbox
    
    def update(
        self,
        bbox: Tuple[float, float, float, float, float],
        confidence: float,
        frame_id: int,
        corners: Optional[np.ndarray] = None,
    ):
        """
        Update track with a new detection.
        
        Args:
            bbox: New bounding box (cx, cy, w, h, angle)
            confidence: Detection confidence
            frame_id: Current frame number
            corners: Optional corner points for the OBB
        """
        # Store previous state for anti-swap checks
        self.last_velocity = self.get_velocity()
        self.last_direction = self.history.get_direction()
        self.last_size = (self.bbox[2], self.bbox[3])
        
        # Update Kalman filter if attached
        if self.kf is not None:
            self.bbox = self.kf.update(np.array(bbox))
        else:
            self.bbox = np.array(bbox)
        
        self.corners = corners
        self.confidence = confidence
        self.last_detection_frame = frame_id
        
        # Update lifecycle
        self.hits += 1
        self.time_since_update = 0
        self.occlusion_count = 0
        
        # Update state based on hits
        if self.state == TrackState.TENTATIVE and self.hits >= self.n_init:
            self.state = TrackState.CONFIRMED
        elif self.state in [TrackState.OCCLUDED, TrackState.LOST]:
            self.state = TrackState.CONFIRMED
        
        # Update last confirmed class if confidence is good
        if confidence >= 0.3:
            self.last_confirmed_class_id = self.class_id
            self.last_confirmed_confidence = confidence
        
        # Add to history
        self._add_to_history(frame_id, is_detection=True)
    
    def mark_missed(self, frame_id: int):
        """
        Mark the track as missed (no detection association this frame).
        
        Enhanced with velocity decay during occlusion.
        """
        self.time_since_update += 1
        self.occlusion_count += 1
        self.total_occlusion_frames += 1
        
        # Transition to OCCLUDED if currently CONFIRMED
        if self.state == TrackState.CONFIRMED and self.time_since_update > 1:
            self.state = TrackState.OCCLUDED
        
        # Apply velocity decay during occlusion for better prediction
        if len(self.motion_history) > 0:
            last_entry = self.motion_history[-1]
            decay = 0.95 ** self.occlusion_count  # Exponential decay
            decayed_vx = last_entry[2] * decay
            decayed_vy = last_entry[3] * decay
            # Predict new position
            new_x = last_entry[0] + decayed_vx
            new_y = last_entry[1] + decayed_vy
            self.motion_history.append((new_x, new_y, decayed_vx, decayed_vy))
        
        # Add predicted position to history
        self._add_to_history(frame_id, is_detection=False)
    
    def mark_deleted(self):
        """Mark the track for deletion."""
        self.state = TrackState.DELETED
    
    def is_confirmed(self) -> bool:
        """Check if track is confirmed."""
        return self.state == TrackState.CONFIRMED
    
    def is_tentative(self) -> bool:
        """Check if track is tentative."""
        return self.state == TrackState.TENTATIVE
    
    def is_deleted(self) -> bool:
        """Check if track is deleted."""
        return self.state == TrackState.DELETED
    
    def is_occluded(self) -> bool:
        """Check if track is occluded."""
        return self.state == TrackState.OCCLUDED
    
    def is_lost(self) -> bool:
        """Check if track is lost."""
        return self.state == TrackState.LOST
    
    def should_delete(self) -> bool:
        """
        Check if track should be deleted based on age and state.
        """
        if self.state == TrackState.DELETED:
            return True
        
        # Delete tentative tracks that weren't confirmed quickly
        if self.state == TrackState.TENTATIVE and self.time_since_update > self.n_init:
            return True
        
        # Delete tracks that have been lost for too long
        if self.time_since_update > self.max_age:
            return True
        
        return False
    
    def get_position(self) -> Tuple[float, float]:
        """Get current center position."""
        return (float(self.bbox[0]), float(self.bbox[1]))
    
    def get_size(self) -> Tuple[float, float]:
        """Get current size (width, height)."""
        return (float(self.bbox[2]), float(self.bbox[3]))
    
    def get_angle(self) -> float:
        """Get current rotation angle."""
        return float(self.bbox[4])
    
    def get_bbox(self) -> Tuple[float, float, float, float, float]:
        """Get current bounding box as (cx, cy, w, h, angle)."""
        return tuple(float(x) for x in self.bbox)
    
    def get_velocity(self) -> Tuple[float, float]:
        """Get current velocity from Kalman filter or motion history."""
        if self.kf is not None and hasattr(self.kf, 'get_velocity'):
            return self.kf.get_velocity()
        
        # Fall back to motion history
        if len(self.motion_history) > 0:
            return (self.motion_history[-1][2], self.motion_history[-1][3])
        
        return (0.0, 0.0)
    
    def get_corners(self) -> np.ndarray:
        """
        Get the four corner points of the OBB.
        """
        if self.corners is not None:
            return self.corners
        
        # Compute corners from bbox
        cx, cy, w, h, angle = self.bbox
        
        # Half dimensions
        hw, hh = w / 2, h / 2
        
        # Corners relative to center (before rotation)
        corners_local = np.array([
            [-hw, -hh],
            [hw, -hh],
            [hw, hh],
            [-hw, hh]
        ])
        
        # Rotation matrix
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot_matrix = np.array([
            [cos_a, -sin_a],
            [sin_a, cos_a]
        ])
        
        # Apply rotation and translation
        corners = corners_local @ rot_matrix.T + np.array([cx, cy])
        
        return corners
    
    def get_track_length(self) -> int:
        """Get the total length of the track in frames."""
        return self.age
    
    def get_detection_rate(self) -> float:
        """Get the fraction of frames with successful detection."""
        if self.age == 0:
            return 1.0
        return self.hits / self.age
    
    def to_lost_target_dict(self) -> Dict[str, Any]:
        """
        Convert track to a dictionary for the lost target bank.
        
        This stores all information needed to recover the track identity.
        """
        return {
            'track_id': self.track_id,
            'class_id': self.last_confirmed_class_id,
            'confidence': self.last_confirmed_confidence,
            'bbox': self.bbox.tolist(),
            'position': self.get_position(),
            'size': self.get_size(),
            'velocity': self.get_velocity(),
            'hits': self.hits,
            'age': self.age,
            'creation_time': self.creation_time,
            'lost_time': time.time(),
            'trajectory': list(self.motion_history)[-10:],  # Last 10 positions
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert track to dictionary representation."""
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "confidence": self.confidence,
            "bbox": self.bbox.tolist(),
            "state": self.state.name,
            "hits": self.hits,
            "age": self.age,
            "time_since_update": self.time_since_update,
            "start_frame": self.start_frame,
            "last_detection_frame": self.last_detection_frame,
            "display_class": self.get_display_class_name(),
        }
    
    def __repr__(self) -> str:
        pos = self.get_position()
        class_name = self.get_display_class_name()
        return (f"Track(id={self.track_id}, class={class_name}, "
                f"state={self.state.name}, pos=({pos[0]:.1f}, {pos[1]:.1f}), "
                f"age={self.age}, hits={self.hits})")
