"""
Evaluation Module for Aerial MOT
Provides metrics computation and evaluation utilities.
"""

from .mot_metrics import MOTMetricsEvaluator, compute_mot_metrics
from .detector_metrics import DetectorMetricsEvaluator
from .proxy_metrics import ProxyMetricsEvaluator

__all__ = [
    "MOTMetricsEvaluator",
    "compute_mot_metrics",
    "DetectorMetricsEvaluator",
    "ProxyMetricsEvaluator",
]
