"""
Visualization Module for Aerial MOT
Provides video overlay, trajectory plotting, and comparison tools.
"""

from .video_overlay import VideoOverlay, draw_tracks_on_frame
from .trajectory_plot import TrajectoryVisualizer
from .comparison import create_comparison_video, create_metrics_comparison

__all__ = [
    "VideoOverlay",
    "draw_tracks_on_frame",
    "TrajectoryVisualizer",
    "create_comparison_video",
    "create_metrics_comparison",
]
