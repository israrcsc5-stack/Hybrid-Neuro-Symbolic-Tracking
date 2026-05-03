"""
Tracker Configuration for Aerial MOT
Contains hybrid tracker configuration with togglable components for ablation.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple


@dataclass
class KalmanConfig:
    """Configuration for Kalman filter motion model."""
    
    # Enable motion prediction
    enabled: bool = True
    
    # State vector dimension
    # 8-dim: [x, y, w, h, angle, vx, vy, va] for OBB
    # where angle is the rotation and va is angular velocity
    dim_x: int = 8
    dim_z: int = 5  # Measurement: [x, y, w, h, angle]
    
    # Process noise (higher = more responsive to changes)
    process_noise_scale: float = 1.0
    
    # Measurement noise (higher = less trust in detections)
    measurement_noise_scale: float = 1.0
    
    # Velocity decay for stationary objects (0-1, lower = faster decay)
    velocity_decay: float = 0.99
    
    # Maximum allowed velocity (pixels/frame, for sanity checks)
    max_velocity: float = 100.0
    
    # Use constant velocity or constant acceleration model
    motion_model: str = "constant_velocity"  # "constant_velocity", "constant_acceleration"


@dataclass
class AssociationConfig:
    """Configuration for detection-to-track association."""
    
    # Base association metric
    primary_metric: str = "iou"  # "iou", "giou", "centroid"
    
    # IOU threshold for valid associations
    iou_threshold: float = 0.2  # Lowered from 0.3 for better matching
    
    # Centroid distance threshold (pixels)
    max_centroid_distance: float = 150.0  # Increased from 100
    
    # Hungarian algorithm settings
    cost_threshold: float = 0.85  # Increased from 0.7 - allows IoU as low as 0.15
    
    # Motion-weighted association
    use_motion_score: bool = True
    motion_weight: float = 0.3  # Weight for motion prediction vs detection
    
    # Size similarity for association
    use_size_similarity: bool = True
    size_similarity_threshold: float = 0.4  # Lowered from 0.5


@dataclass
class AntiSwapConfig:
    """
    Configuration for anti-swap gate.
    Prevents identity switches during crossovers and dense traffic.
    """
    
    enabled: bool = True
    
    # Direction consistency check
    check_direction: bool = True
    direction_tolerance_deg: float = 45.0  # Max allowed direction change
    
    # Speed consistency check
    check_speed: bool = True
    speed_change_threshold: float = 0.5  # Max relative speed change (50%)
    
    # Size consistency check
    check_size: bool = True
    size_change_threshold: float = 0.3  # Max relative size change (30%)
    
    # Position sanity check (prevent teleportation)
    check_position: bool = True
    max_position_jump: float = 150.0  # Max pixels between frames
    
    # Proximity conflict detection
    check_proximity: bool = True
    proximity_threshold: float = 50.0  # Pixels; detects potential swap scenarios
    
    # Confidence in anti-swap gate decisions
    gate_confidence_threshold: float = 0.6
    
    # Number of frames to look back for consistency
    history_length: int = 5


@dataclass
class BurstOcclusionConfig:
    """
    Configuration for burst occlusion handling.
    Handles short-term detection dropouts (e.g., tree canopy).
    """
    
    enabled: bool = True
    
    # Maximum frames to keep track alive without detection
    max_age: int = 90  # Increased from 30 - 3 seconds at 30fps
    
    # Minimum hits before track is confirmed
    min_hits: int = 3
    
    # Burst detection: sudden dropout pattern
    detect_burst: bool = True
    burst_pattern_frames: int = 5  # Frames to analyze for burst pattern
    
    # Track state during occlusion
    use_prediction_during_occlusion: bool = True
    
    # Velocity damping during occlusion (reduce predicted motion)
    occlusion_velocity_decay: float = 0.98  # Less aggressive decay
    
    # Reattachment settings
    reattach_iou_threshold: float = 0.15  # Lowered for easier reattachment
    reattach_motion_threshold: float = 100.0  # Increased for more tolerance
    
    # Occlusion zone detection (areas of frequent occlusion)
    learn_occlusion_zones: bool = True
    zone_grid_size: Tuple[int, int] = (16, 16)  # Grid cells for zone detection


@dataclass 
class PersistentRegistryConfig:
    """
    Configuration for persistent track registry.
    Provides long-term memory for re-identification after extended occlusion.
    """
    
    enabled: bool = True
    
    # How long to keep lost tracks in registry (frames)
    registry_timeout: int = 300  # 10 seconds at 30fps
    
    # Minimum track length to register
    min_track_length: int = 10
    
    # Re-identification features (motion/geometry based, no appearance)
    use_trajectory_matching: bool = True
    trajectory_history_length: int = 30  # Frames of trajectory to compare
    
    use_motion_pattern: bool = True  # Speed, direction patterns
    motion_pattern_window: int = 15
    
    use_entry_exit_zones: bool = True  # Where tracks typically enter/exit
    
    # Re-ID thresholds
    trajectory_similarity_threshold: float = 0.5
    motion_similarity_threshold: float = 0.6
    position_continuity_threshold: float = 200.0  # Max distance for re-ID
    
    # Confidence required to re-identify
    reid_confidence_threshold: float = 0.7
    
    # Class must match for re-ID
    require_class_match: bool = True


@dataclass
class TrackManagementConfig:
    """Configuration for track lifecycle management."""
    
    # New track initialization
    init_min_confidence: float = 0.3
    init_min_iou: float = 0.0
    
    # Track confirmation
    n_init: int = 3  # Frames to confirm new track
    
    # Track deletion
    max_age: int = 90  # Increased from 30 - 3 seconds at 30fps
    max_time_lost: float = 3.0  # Increased from 1.0 - seconds without detection
    
    # Track ID management
    start_track_id: int = 1
    
    # Per-class tracking thresholds (optional)
    class_specific_thresholds: Optional[Dict[int, Dict[str, float]]] = None


@dataclass
class TrackerConfig:
    """
    Complete tracker configuration.
    Controls all hybrid tracker components with ablation switches.
    """
    
    # Tracker name/identifier
    tracker_name: str = "AerialHybridTracker"
    
    # Component configurations
    kalman: KalmanConfig = field(default_factory=KalmanConfig)
    association: AssociationConfig = field(default_factory=AssociationConfig)
    anti_swap: AntiSwapConfig = field(default_factory=AntiSwapConfig)
    burst_occlusion: BurstOcclusionConfig = field(default_factory=BurstOcclusionConfig)
    registry: PersistentRegistryConfig = field(default_factory=PersistentRegistryConfig)
    management: TrackManagementConfig = field(default_factory=TrackManagementConfig)
    
    # Master ablation switches
    enable_motion: bool = True       # Kalman prediction + motion score
    enable_anti_swap: bool = True    # Anti-swap gate
    enable_burst: bool = True        # Burst occlusion handling
    enable_registry: bool = True     # Persistent registry
    
    # Performance mode
    mode: str = "accuracy"  # "accuracy" or "realtime"
    
    # Realtime optimizations
    skip_frames: int = 0  # Process every Nth frame (0 = all frames)
    fast_association: bool = False  # Use faster but less accurate association
    
    def get_enabled_components(self) -> List[str]:
        """Get list of enabled components for logging."""
        components = ["baseline_iou_hungarian"]
        
        if self.enable_motion and self.kalman.enabled:
            components.append("kalman_motion")
        if self.association.use_motion_score:
            components.append("motion_score")
        if self.enable_anti_swap and self.anti_swap.enabled:
            components.append("anti_swap_gate")
        if self.enable_burst and self.burst_occlusion.enabled:
            components.append("burst_occlusion")
        if self.enable_registry and self.registry.enabled:
            components.append("persistent_registry")
            
        return components
    
    def get_ablation_code(self) -> str:
        """Get a short code representing the ablation state."""
        code = "B"  # Baseline always on
        if self.enable_motion:
            code += "M"
        if self.enable_anti_swap:
            code += "A"
        if self.enable_burst:
            code += "O"
        if self.enable_registry:
            code += "R"
        return code
    
    def get_description(self) -> str:
        """Get human-readable description of tracker configuration."""
        components = self.get_enabled_components()
        return f"{self.tracker_name} [{self.get_ablation_code()}]: {', '.join(components)}"


# Predefined tracker configurations for ablation study
TRACKER_PRESETS = {
    # Baseline: Only IoU + Hungarian
    "baseline": TrackerConfig(
        tracker_name="Baseline",
        enable_motion=False,
        enable_anti_swap=False,
        enable_burst=False,
        enable_registry=False,
    ),
    
    # Baseline + Motion continuity only
    "motion_only": TrackerConfig(
        tracker_name="Baseline+Motion",
        enable_motion=True,
        enable_anti_swap=False,
        enable_burst=False,
        enable_registry=False,
    ),
    
    # Baseline + Anti-swap only
    "antiswap_only": TrackerConfig(
        tracker_name="Baseline+AntiSwap",
        enable_motion=False,
        enable_anti_swap=True,
        enable_burst=False,
        enable_registry=False,
    ),
    
    # Baseline + Burst occlusion only
    "burst_only": TrackerConfig(
        tracker_name="Baseline+Burst",
        enable_motion=False,
        enable_anti_swap=False,
        enable_burst=True,
        enable_registry=False,
    ),
    
    # Baseline + Registry only
    "registry_only": TrackerConfig(
        tracker_name="Baseline+Registry",
        enable_motion=False,
        enable_anti_swap=False,
        enable_burst=False,
        enable_registry=True,
    ),
    
    # Motion + Anti-swap (no occlusion handling)
    "motion_antiswap": TrackerConfig(
        tracker_name="Motion+AntiSwap",
        enable_motion=True,
        enable_anti_swap=True,
        enable_burst=False,
        enable_registry=False,
    ),
    
    # Full system: All components enabled (accuracy mode)
    "full": TrackerConfig(
        tracker_name="AerialHybridTracker-Full",
        enable_motion=True,
        enable_anti_swap=True,
        enable_burst=True,
        enable_registry=True,
        mode="accuracy",
    ),
    
    # Full system: Realtime mode
    "full_realtime": TrackerConfig(
        tracker_name="AerialHybridTracker-RT",
        enable_motion=True,
        enable_anti_swap=True,
        enable_burst=True,
        enable_registry=True,
        mode="realtime",
        fast_association=True,
        management=TrackManagementConfig(max_age=15),  # Faster cleanup
    ),
    
    # Aliases for convenience
    "fast": TrackerConfig(
        tracker_name="AerialHybridTracker-Fast",
        enable_motion=True,
        enable_anti_swap=True,
        enable_burst=True,
        enable_registry=False,  # Disable registry for speed
        mode="realtime",
        fast_association=True,
        management=TrackManagementConfig(max_age=15),
    ),
    
    "realtime": TrackerConfig(
        tracker_name="AerialHybridTracker-RT",
        enable_motion=True,
        enable_anti_swap=True,
        enable_burst=True,
        enable_registry=True,
        mode="realtime",
        fast_association=True,
        management=TrackManagementConfig(max_age=15),
    ),
    
    "accuracy": TrackerConfig(
        tracker_name="AerialHybridTracker-Full",
        enable_motion=True,
        enable_anti_swap=True,
        enable_burst=True,
        enable_registry=True,
        mode="accuracy",
    ),
    
    "balanced": TrackerConfig(
        tracker_name="AerialHybridTracker-Balanced",
        enable_motion=True,
        enable_anti_swap=True,
        enable_burst=True,
        enable_registry=False,
        mode="accuracy",
        management=TrackManagementConfig(max_age=20),
    ),
}


def get_tracker_config(preset: str = "full") -> TrackerConfig:
    """Get a predefined tracker configuration."""
    if preset not in TRACKER_PRESETS:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(TRACKER_PRESETS.keys())}")
    
    # Deep copy to avoid modifying the preset
    import copy
    return copy.deepcopy(TRACKER_PRESETS[preset])
