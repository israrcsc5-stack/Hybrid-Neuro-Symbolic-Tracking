"""
Tracker Module for Aerial MOT
Provides hybrid multi-object tracking with configurable components for ablation.
"""

from .hybrid_tracker import HybridTracker
from .track import Track, TrackState
from .kalman_filter import KalmanFilterOBB
from .association import (
    compute_iou_cost_matrix,
    compute_motion_cost_matrix,
    compute_combined_cost_matrix,
    hungarian_assignment,
    cascade_matching,
)
from .anti_swap import AntiSwapGate
from .burst_occlusion import BurstOcclusionHandler
from .persistent_registry import PersistentRegistry

__all__ = [
    "HybridTracker",
    "Track",
    "TrackState",
    "KalmanFilterOBB",
    "compute_iou_cost_matrix",
    "compute_motion_cost_matrix",
    "compute_combined_cost_matrix",
    "hungarian_assignment",
    "cascade_matching",
    "AntiSwapGate",
    "BurstOcclusionHandler",
    "PersistentRegistry",
]
