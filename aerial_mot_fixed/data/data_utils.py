"""
Data Utilities for Aerial MOT
Provides functions for data conversion, splitting, and analysis.
"""

import os
import json
import shutil
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from collections import Counter
import random

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.io_utils import load_yolo_obb_labels, save_yolo_obb_labels, Detection
from utils.geometry import obb_to_corners, corners_to_obb


def convert_yolo_obb_to_mot(
    detections: List[Detection],
    frame_id: int,
    track_ids: Optional[List[int]] = None,
    img_width: int = 1920,
    img_height: int = 1080,
) -> List[Dict]:
    """
    Convert YOLO-OBB detections to MOT format.
    
    This function transforms oriented bounding boxes to axis-aligned boxes
    suitable for MOT evaluation. The conversion computes the tightest
    axis-aligned bounding box that encloses the rotated box.
    
    Args:
        detections: List of Detection objects with OBB corners
        frame_id: Frame number (1-indexed for MOT format)
        track_ids: Optional list of track IDs corresponding to detections
        img_width: Image width for denormalization
        img_height: Image height for denormalization
    
    Returns:
        List of dictionaries in MOT format with keys:
        frame_id, track_id, bbox (x,y,w,h), class_id, confidence
    """
    mot_results = []
    
    for i, det in enumerate(detections):
        # Get corners in absolute coordinates
        if det.corners_abs is not None:
            corners = det.corners_abs
        else:
            corners = det.corners * np.array([img_width, img_height])
        
        # Compute axis-aligned bounding box from corners
        x_min = np.min(corners[:, 0])
        y_min = np.min(corners[:, 1])
        x_max = np.max(corners[:, 0])
        y_max = np.max(corners[:, 1])
        
        w = x_max - x_min
        h = y_max - y_min
        
        # Get track ID
        track_id = track_ids[i] if track_ids else i + 1
        
        mot_results.append({
            "frame_id": frame_id,
            "track_id": track_id,
            "bbox": (x_min, y_min, w, h),
            "class_id": det.class_id,
            "confidence": det.confidence,
        })
    
    return mot_results


def convert_mot_to_yolo_obb(
    mot_objects: List[Dict],
    img_width: int = 1920,
    img_height: int = 1080,
) -> List[Detection]:
    """
    Convert MOT format objects to YOLO-OBB detections.
    
    This function creates axis-aligned OBBs (angle=0) from MOT bounding boxes.
    The resulting corners represent the four vertices of the axis-aligned box.
    
    Args:
        mot_objects: List of MOT format dictionaries
        img_width: Image width for normalization
        img_height: Image height for normalization
    
    Returns:
        List of Detection objects with OBB corners
    """
    detections = []
    
    for obj in mot_objects:
        x, y, w, h = obj["bbox"]
        
        # Create corners for axis-aligned box (clockwise from top-left)
        corners_abs = np.array([
            [x, y],
            [x + w, y],
            [x + w, y + h],
            [x, y + h]
        ])
        
        # Normalize corners
        corners = corners_abs / np.array([img_width, img_height])
        
        det = Detection(
            class_id=obj.get("class_id", 0),
            confidence=obj.get("confidence", 1.0),
            corners=corners,
            corners_abs=corners_abs,
        )
        detections.append(det)
    
    return detections


def split_dataset(
    source_dir: Union[str, Path],
    output_dir: Union[str, Path],
    train_ratio: float = 0.8,
    val_ratio: float = 0.2,
    seed: int = 42,
    copy_files: bool = True,
) -> Dict[str, List[str]]:
    """
    Split a dataset into train and validation sets.
    
    This function takes a directory of images with corresponding labels
    and splits them into training and validation subsets. The split is
    performed randomly but deterministically based on the seed.
    
    Args:
        source_dir: Source directory containing images/ and labels/ subdirs
        output_dir: Output directory for split dataset
        train_ratio: Proportion of data for training
        val_ratio: Proportion of data for validation
        seed: Random seed for reproducibility
        copy_files: If True, copy files; if False, create symlinks
    
    Returns:
        Dictionary with 'train' and 'val' keys containing lists of filenames
    """
    random.seed(seed)
    
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    
    # Find all images
    images_dir = source_dir / "images"
    if not images_dir.exists():
        images_dir = source_dir
    
    image_files = []
    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        image_files.extend(images_dir.glob(f"*{ext}"))
        image_files.extend(images_dir.glob(f"*{ext.upper()}"))
    
    image_files = sorted(set(image_files))
    
    # Shuffle and split
    random.shuffle(image_files)
    
    n_total = len(image_files)
    n_train = int(n_total * train_ratio)
    
    train_files = image_files[:n_train]
    val_files = image_files[n_train:]
    
    # Create output directories
    for split in ['train', 'val']:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    
    # Copy/link files
    splits = {'train': train_files, 'val': val_files}
    result = {'train': [], 'val': []}
    
    for split, files in splits.items():
        for img_path in files:
            # Copy image
            dst_img = output_dir / "images" / split / img_path.name
            if copy_files:
                shutil.copy2(img_path, dst_img)
            else:
                dst_img.symlink_to(img_path.absolute())
            
            # Copy label if exists
            label_path = img_path.parent.parent / "labels" / img_path.with_suffix('.txt').name
            if not label_path.exists():
                label_path = img_path.with_suffix('.txt')
            
            if label_path.exists():
                dst_label = output_dir / "labels" / split / label_path.name
                if copy_files:
                    shutil.copy2(label_path, dst_label)
                else:
                    dst_label.symlink_to(label_path.absolute())
            
            result[split].append(img_path.name)
    
    return result


def compute_class_weights(
    labels_dir: Union[str, Path],
    num_classes: int = 6,
    method: str = "inverse_frequency",
) -> np.ndarray:
    """
    Compute class weights for handling imbalanced datasets.
    
    This function analyzes label files to determine class distribution
    and computes weights that can be used during training to balance
    the contribution of each class to the loss function.
    
    The weights help prevent the model from being biased toward
    majority classes (like cars) at the expense of minority classes
    (like bikes or buses) in imbalanced aerial vehicle datasets.
    
    Args:
        labels_dir: Directory containing YOLO-OBB label files
        num_classes: Total number of classes
        method: Weighting method:
            - "inverse_frequency": weight = 1 / frequency
            - "effective_samples": uses effective number of samples
            - "sqrt_inverse": weight = 1 / sqrt(frequency)
    
    Returns:
        Array of class weights with shape (num_classes,)
    """
    labels_dir = Path(labels_dir)
    
    # Count class occurrences
    class_counts = Counter()
    
    for label_file in labels_dir.glob("*.txt"):
        detections = load_yolo_obb_labels(label_file)
        for det in detections:
            if 0 <= det.class_id < num_classes:
                class_counts[det.class_id] += 1
    
    # Convert to array
    counts = np.array([class_counts.get(i, 1) for i in range(num_classes)], dtype=float)
    total = counts.sum()
    
    # Compute weights based on method
    if method == "inverse_frequency":
        frequencies = counts / total
        weights = 1.0 / (frequencies + 1e-6)
        weights = weights / weights.sum() * num_classes
        
    elif method == "effective_samples":
        beta = 0.9999
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / (effective_num + 1e-6)
        weights = weights / weights.sum() * num_classes
        
    elif method == "sqrt_inverse":
        frequencies = counts / total
        weights = 1.0 / (np.sqrt(frequencies) + 1e-6)
        weights = weights / weights.sum() * num_classes
        
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return weights


def analyze_dataset_statistics(
    dataset_dir: Union[str, Path],
    class_names: List[str],
    img_width: int = 1920,
    img_height: int = 1080,
) -> Dict[str, Any]:
    """
    Analyze dataset and compute comprehensive statistics.
    
    This function provides detailed insights into the dataset characteristics
    including class distribution, object sizes, aspect ratios, and spatial
    distribution. These statistics are valuable for understanding the dataset
    and configuring training parameters appropriately.
    
    The analysis helps identify potential challenges such as class imbalance,
    extreme scale variation, or unusual object distributions that may require
    special handling during training.
    
    Args:
        dataset_dir: Directory containing images/ and labels/ subdirs
        class_names: List of class names in order
        img_width: Image width in pixels
        img_height: Image height in pixels
    
    Returns:
        Dictionary containing comprehensive dataset statistics including
        class counts, size distributions, aspect ratios, and more
    """
    dataset_dir = Path(dataset_dir)
    labels_dir = dataset_dir / "labels"
    
    if not labels_dir.exists():
        labels_dir = dataset_dir
    
    stats = {
        "num_images": 0,
        "num_objects": 0,
        "class_counts": {name: 0 for name in class_names},
        "class_sizes": {name: [] for name in class_names},
        "class_aspect_ratios": {name: [] for name in class_names},
        "objects_per_image": [],
        "spatial_distribution": np.zeros((10, 10)),
    }
    
    # Process all label files
    label_files = list(labels_dir.rglob("*.txt"))
    
    for label_file in label_files:
        detections = load_yolo_obb_labels(label_file, img_width, img_height)
        
        stats["num_images"] += 1
        stats["num_objects"] += len(detections)
        stats["objects_per_image"].append(len(detections))
        
        for det in detections:
            if det.class_id >= len(class_names):
                continue
            
            class_name = class_names[det.class_id]
            stats["class_counts"][class_name] += 1
            
            # Compute size from corners
            if det.corners_abs is not None:
                corners = det.corners_abs
            else:
                corners = det.corners * np.array([img_width, img_height])
            
            edge1 = np.linalg.norm(corners[1] - corners[0])
            edge2 = np.linalg.norm(corners[3] - corners[0])
            w, h = max(edge1, edge2), min(edge1, edge2)
            
            area = w * h
            stats["class_sizes"][class_name].append(area)
            
            if h > 0:
                stats["class_aspect_ratios"][class_name].append(w / h)
            
            # Update spatial distribution
            cx = np.mean(corners[:, 0]) / img_width
            cy = np.mean(corners[:, 1]) / img_height
            grid_x = min(int(cx * 10), 9)
            grid_y = min(int(cy * 10), 9)
            stats["spatial_distribution"][grid_y, grid_x] += 1
    
    # Compute summary statistics
    stats["summary"] = {
        "total_images": stats["num_images"],
        "total_objects": stats["num_objects"],
        "avg_objects_per_image": np.mean(stats["objects_per_image"]) if stats["objects_per_image"] else 0,
        "class_balance": {
            name: count / max(stats["num_objects"], 1) * 100
            for name, count in stats["class_counts"].items()
        },
    }
    
    # Size statistics per class
    stats["size_summary"] = {}
    for name in class_names:
        sizes = stats["class_sizes"][name]
        if sizes:
            stats["size_summary"][name] = {
                "min": float(np.min(sizes)),
                "max": float(np.max(sizes)),
                "mean": float(np.mean(sizes)),
                "std": float(np.std(sizes)),
            }
    
    return stats


def create_mot_annotation_helper(
    video_path: Union[str, Path],
    output_dir: Union[str, Path],
    detection_results: Optional[List[Dict]] = None,
) -> str:
    """
    Create a helper script/data for semi-manual MOT annotation.
    
    This function prepares data for creating MOT ground truth annotations
    from detection results. It generates an intermediate format that can
    be reviewed and corrected to create proper track IDs.
    
    The output includes detection results organized by frame that can be
    manually reviewed to assign consistent track IDs across frames.
    
    Args:
        video_path: Path to video file
        output_dir: Output directory for annotation helper files
        detection_results: Optional pre-computed detections
    
    Returns:
        Path to the generated annotation helper file
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create annotation template
    annotation_template = {
        "video_path": str(video_path),
        "instructions": [
            "1. Review detections for each frame",
            "2. Assign consistent track_id to same objects across frames",
            "3. Remove false positives by setting track_id to -1",
            "4. Add missed detections manually",
            "5. Export to MOT format using export_annotations()",
        ],
        "frames": {},
    }
    
    if detection_results:
        for det in detection_results:
            frame_id = det["frame_id"]
            if frame_id not in annotation_template["frames"]:
                annotation_template["frames"][frame_id] = []
            
            annotation_template["frames"][frame_id].append({
                "bbox": det["bbox"],
                "class_id": det["class_id"],
                "confidence": det["confidence"],
                "track_id": None,  # To be filled manually
            })
    
    # Save template
    output_path = output_dir / "annotation_helper.json"
    with open(output_path, 'w') as f:
        json.dump(annotation_template, f, indent=2)
    
    return str(output_path)


def export_helper_to_mot(
    helper_path: Union[str, Path],
    output_path: Union[str, Path],
) -> None:
    """
    Export annotation helper file to MOT format.
    
    This function converts the manually annotated helper file into
    standard MOTChallenge format for evaluation.
    
    Args:
        helper_path: Path to annotation helper JSON file
        output_path: Output path for MOT format file
    """
    with open(helper_path, 'r') as f:
        data = json.load(f)
    
    lines = []
    for frame_id, objects in sorted(data["frames"].items(), key=lambda x: int(x[0])):
        for obj in objects:
            track_id = obj.get("track_id")
            if track_id is None or track_id < 0:
                continue
            
            x, y, w, h = obj["bbox"]
            class_id = obj.get("class_id", 1)
            conf = obj.get("confidence", 1.0)
            
            line = f"{frame_id},{track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf:.4f},{class_id},-1"
            lines.append(line)
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("\n".join(lines))
