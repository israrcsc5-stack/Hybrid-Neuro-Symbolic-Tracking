"""
Baseline Trackers for Comparison
Provides standard tracker implementations for ablation baseline comparisons.
"""

from .sort_tracker import SORTTracker
from .bytetrack_wrapper import ByteTrackWrapper

__all__ = ["SORTTracker", "ByteTrackWrapper"]
