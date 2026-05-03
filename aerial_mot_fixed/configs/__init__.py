"""
Configuration Module for Aerial MOT
Contains all configuration classes and ablation presets.
"""

from .base import BaseConfig, get_config
from .detector import DetectorConfig
from .tracker import TrackerConfig
from .ablation_presets import ABLATION_PRESETS, get_ablation_config

__all__ = [
    "BaseConfig",
    "get_config",
    "DetectorConfig",
    "TrackerConfig",
    "ABLATION_PRESETS",
    "get_ablation_config",
]
