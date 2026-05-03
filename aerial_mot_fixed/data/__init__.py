"""
Data Module for Aerial MOT
Provides dataset adapters and utilities for different aerial vehicle datasets.
"""

from .dataset_adapter import (
    RooftopDataset,
    SequenceDataset,
    create_dataloader,
)
from .visdrone_adapter import VisDroneAdapter, VisDroneMOTDataset
from .uavdt_adapter import UAVDTAdapter, UAVDTDataset
from .data_utils import (
    convert_yolo_obb_to_mot,
    convert_mot_to_yolo_obb,
    split_dataset,
    compute_class_weights,
    analyze_dataset_statistics,
)

__all__ = [
    "RooftopDataset",
    "SequenceDataset",
    "create_dataloader",
    "VisDroneAdapter",
    "VisDroneMOTDataset",
    "UAVDTAdapter",
    "UAVDTDataset",
    "convert_yolo_obb_to_mot",
    "convert_mot_to_yolo_obb",
    "split_dataset",
    "compute_class_weights",
    "analyze_dataset_statistics",
]
