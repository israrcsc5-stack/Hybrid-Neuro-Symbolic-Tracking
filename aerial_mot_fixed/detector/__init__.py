"""
Detector Module for Aerial MOT
Provides YOLOv8-OBB based detection with novelty features.
"""

from .trainer import DetectorTrainer
from .inference import DetectorInference
from .model_builder import build_model, get_model_info

__all__ = [
    "DetectorTrainer",
    "DetectorInference", 
    "build_model",
    "get_model_info",
]
