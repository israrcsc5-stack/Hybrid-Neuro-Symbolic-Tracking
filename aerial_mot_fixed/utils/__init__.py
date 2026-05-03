"""
Utility Module for Aerial MOT
Contains helper functions for logging, geometry, I/O, timing, and reproducibility.
"""

from .seed import set_seed
from .logging_utils import setup_logging, get_logger, JSONLogger, CSVLogger
from .geometry import (
    obb_iou, 
    obb_to_corners, 
    corners_to_obb, 
    rotate_points,
    compute_centroid,
    compute_angle_diff,
    obb_area,
)
from .io_utils import (
    load_detections,
    save_detections,
    load_mot_gt,
    save_mot_results,
    load_yolo_obb_labels,
    save_yolo_obb_labels,
)
from .timer import Timer, FPSCounter

__all__ = [
    "set_seed",
    "setup_logging",
    "get_logger",
    "JSONLogger",
    "CSVLogger",
    "obb_iou",
    "obb_to_corners",
    "corners_to_obb",
    "rotate_points",
    "compute_centroid",
    "compute_angle_diff",
    "obb_area",
    "load_detections",
    "save_detections",
    "load_mot_gt",
    "save_mot_results",
    "load_yolo_obb_labels",
    "save_yolo_obb_labels",
    "Timer",
    "FPSCounter",
]
