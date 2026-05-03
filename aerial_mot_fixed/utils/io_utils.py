"""
I/O Utilities for Aerial MOT
Provides functions for loading and saving detections, labels, and tracking results
in various formats including YOLO-OBB, MOTChallenge, and VisDrone.
"""

import os
import json
import csv
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass


@dataclass
class Detection:
    """
    A single detection with class, confidence, and bounding box.
    
    The bounding box is stored as oriented bounding box (OBB) with
    four corner points in normalized coordinates [0, 1].
    """
    class_id: int
    confidence: float
    corners: np.ndarray  # Shape (4, 2), normalized coordinates
    
    # Optional: absolute pixel coordinates
    corners_abs: Optional[np.ndarray] = None
    
    # Optional: converted center format
    cx: Optional[float] = None
    cy: Optional[float] = None
    w: Optional[float] = None
    h: Optional[float] = None
    angle: Optional[float] = None
    
    def to_yolo_obb_line(self) -> str:
        """Convert to YOLO-OBB format string (class_id x1 y1 x2 y2 x3 y3 x4 y4)."""
        coords = self.corners.flatten()
        return f"{self.class_id} " + " ".join(f"{c:.6f}" for c in coords)
    
    def to_absolute(self, img_width: int, img_height: int) -> "Detection":
        """Convert normalized coordinates to absolute pixel coordinates."""
        corners_abs = self.corners.copy()
        corners_abs[:, 0] *= img_width
        corners_abs[:, 1] *= img_height
        return Detection(
            class_id=self.class_id,
            confidence=self.confidence,
            corners=self.corners,
            corners_abs=corners_abs,
        )


@dataclass
class TrackResult:
    """
    A single tracked object result for MOT output.
    
    This structure holds all the information needed to output tracking
    results in MOTChallenge or VisDrone format.
    """
    frame_id: int
    track_id: int
    class_id: int
    confidence: float
    bbox: Tuple[float, float, float, float]  # (x, y, w, h) in pixels
    
    # For OBB tracking (optional)
    corners: Optional[np.ndarray] = None
    angle: Optional[float] = None
    
    def to_mot_line(self) -> str:
        """
        Convert to MOTChallenge format string.
        Format: frame,id,bb_left,bb_top,bb_width,bb_height,conf,class,visibility
        """
        x, y, w, h = self.bbox
        # MOTChallenge uses 1-based frame indexing
        return f"{self.frame_id},{self.track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{self.confidence:.4f},{self.class_id},-1"
    
    def to_visdrone_line(self) -> str:
        """
        Convert to VisDrone MOT format string.
        Format: frame_index,target_id,bbox_left,bbox_top,bbox_width,bbox_height,score,object_category,truncation,occlusion
        
        Object categories in VisDrone:
        0: ignored, 1: pedestrian, 2: people, 3: bicycle, 4: car, 5: van,
        6: truck, 7: tricycle, 8: awning-tricycle, 9: bus, 10: motor, 11: others
        """
        x, y, w, h = self.bbox
        # Map our class IDs to VisDrone categories if needed
        # For now, use our class IDs directly (can be overridden)
        return f"{self.frame_id},{self.track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{self.confidence:.4f},{self.class_id},0,0"


def load_yolo_obb_labels(
    label_path: Union[str, Path],
    img_width: Optional[int] = None,
    img_height: Optional[int] = None,
) -> List[Detection]:
    """
    Load YOLO-OBB format labels from a text file.
    
    Each line in the file has the format:
    class_id x1 y1 x2 y2 x3 y3 x4 y4
    where coordinates are normalized to [0, 1].
    
    Args:
        label_path: Path to the label file
        img_width: Image width for absolute coordinate conversion (optional)
        img_height: Image height for absolute coordinate conversion (optional)
    
    Returns:
        List of Detection objects
    
    Example:
        >>> detections = load_yolo_obb_labels("labels/frame001.txt", 1920, 1080)
        >>> for det in detections:
        ...     print(f"Class {det.class_id}: corners at {det.corners}")
    """
    detections = []
    label_path = Path(label_path)
    
    if not label_path.exists():
        return detections
    
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) != 9:
                # Skip malformed lines but log warning
                continue
            
            class_id = int(parts[0])
            coords = [float(x) for x in parts[1:]]
            corners = np.array(coords).reshape(4, 2)
            
            det = Detection(
                class_id=class_id,
                confidence=1.0,  # Ground truth has no confidence
                corners=corners,
            )
            
            # Convert to absolute if dimensions provided
            if img_width is not None and img_height is not None:
                det = det.to_absolute(img_width, img_height)
            
            detections.append(det)
    
    return detections


def save_yolo_obb_labels(
    detections: List[Detection],
    label_path: Union[str, Path],
) -> None:
    """
    Save detections to YOLO-OBB format text file.
    
    Args:
        detections: List of Detection objects with normalized coordinates
        label_path: Output path for the label file
    
    Example:
        >>> save_yolo_obb_labels(detections, "output/frame001.txt")
    """
    label_path = Path(label_path)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(label_path, 'w') as f:
        for det in detections:
            f.write(det.to_yolo_obb_line() + "\n")


def load_detections(
    det_path: Union[str, Path],
    format: str = "yolo_obb",
    img_width: Optional[int] = None,
    img_height: Optional[int] = None,
) -> List[Detection]:
    """
    Load detections from file in various formats.
    
    Supported formats:
    - "yolo_obb": YOLO OBB format (class_id x1 y1 ... x4 y4)
    - "yolo_obb_conf": YOLO OBB with confidence (class_id conf x1 y1 ... x4 y4)
    - "json": JSON format with structured detection data
    
    Args:
        det_path: Path to detection file
        format: Detection format string
        img_width: Image width for coordinate conversion
        img_height: Image height for coordinate conversion
    
    Returns:
        List of Detection objects
    """
    if format == "yolo_obb":
        return load_yolo_obb_labels(det_path, img_width, img_height)
    
    elif format == "yolo_obb_conf":
        detections = []
        with open(det_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 10:
                    continue
                
                class_id = int(parts[0])
                confidence = float(parts[1])
                coords = [float(x) for x in parts[2:]]
                corners = np.array(coords).reshape(4, 2)
                
                det = Detection(
                    class_id=class_id,
                    confidence=confidence,
                    corners=corners,
                )
                
                if img_width is not None and img_height is not None:
                    det = det.to_absolute(img_width, img_height)
                
                detections.append(det)
        return detections
    
    elif format == "json":
        with open(det_path, 'r') as f:
            data = json.load(f)
        
        detections = []
        for d in data.get("detections", []):
            corners = np.array(d["corners"]).reshape(4, 2)
            det = Detection(
                class_id=d["class_id"],
                confidence=d.get("confidence", 1.0),
                corners=corners,
            )
            if img_width is not None and img_height is not None:
                det = det.to_absolute(img_width, img_height)
            detections.append(det)
        return detections
    
    else:
        raise ValueError(f"Unknown detection format: {format}")


def save_detections(
    detections: List[Detection],
    det_path: Union[str, Path],
    format: str = "yolo_obb",
) -> None:
    """
    Save detections to file in various formats.
    
    Args:
        detections: List of Detection objects
        det_path: Output file path
        format: Output format string
    """
    det_path = Path(det_path)
    det_path.parent.mkdir(parents=True, exist_ok=True)
    
    if format == "yolo_obb":
        save_yolo_obb_labels(detections, det_path)
    
    elif format == "yolo_obb_conf":
        with open(det_path, 'w') as f:
            for det in detections:
                coords = det.corners.flatten()
                line = f"{det.class_id} {det.confidence:.4f} " + " ".join(f"{c:.6f}" for c in coords)
                f.write(line + "\n")
    
    elif format == "json":
        data = {
            "detections": [
                {
                    "class_id": det.class_id,
                    "confidence": det.confidence,
                    "corners": det.corners.tolist(),
                }
                for det in detections
            ]
        }
        with open(det_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    else:
        raise ValueError(f"Unknown detection format: {format}")


def load_mot_gt(
    gt_path: Union[str, Path],
    format: str = "mot"
) -> Dict[int, List[Dict]]:
    """
    Load MOT ground truth from file.
    
    Supported formats:
    - "mot": MOTChallenge format (frame,id,bb_left,bb_top,bb_width,bb_height,conf,class,visibility)
    - "visdrone": VisDrone format
    
    Args:
        gt_path: Path to ground truth file
        format: Ground truth format
    
    Returns:
        Dictionary mapping frame_id to list of ground truth objects
        Each object is a dict with keys: track_id, bbox, class_id, etc.
    """
    gt_path = Path(gt_path)
    gt_by_frame: Dict[int, List[Dict]] = {}
    
    if not gt_path.exists():
        return gt_by_frame
    
    with open(gt_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 6:
                continue
            
            try:
                if format == "mot":
                    frame_id = int(row[0])
                    track_id = int(row[1])
                    x = float(row[2])
                    y = float(row[3])
                    w = float(row[4])
                    h = float(row[5])
                    conf = float(row[6]) if len(row) > 6 else 1.0
                    class_id = int(row[7]) if len(row) > 7 else 1
                    visibility = float(row[8]) if len(row) > 8 else 1.0
                    
                elif format == "visdrone":
                    frame_id = int(row[0])
                    track_id = int(row[1])
                    x = float(row[2])
                    y = float(row[3])
                    w = float(row[4])
                    h = float(row[5])
                    conf = float(row[6]) if len(row) > 6 else 1.0
                    class_id = int(row[7]) if len(row) > 7 else 1
                    visibility = 1.0  # VisDrone uses truncation/occlusion flags
                
                else:
                    raise ValueError(f"Unknown GT format: {format}")
                
                obj = {
                    "track_id": track_id,
                    "bbox": (x, y, w, h),
                    "class_id": class_id,
                    "confidence": conf,
                    "visibility": visibility,
                }
                
                if frame_id not in gt_by_frame:
                    gt_by_frame[frame_id] = []
                gt_by_frame[frame_id].append(obj)
                
            except (ValueError, IndexError) as e:
                continue  # Skip malformed lines
    
    return gt_by_frame


def load_mot_results(
    results_path: Union[str, Path],
    format: str = "mot"
) -> List[TrackResult]:
    """
    Load tracking results from MOT format file.
    
    Args:
        results_path: Path to results file
        format: Results format ("mot" or "visdrone")
    
    Returns:
        List of TrackResult objects
    """
    results_path = Path(results_path)
    results = []
    
    if not results_path.exists():
        return results
    
    with open(results_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(',')
            if len(parts) < 6:
                continue
            
            try:
                frame_id = int(parts[0])
                track_id = int(parts[1])
                x = float(parts[2])
                y = float(parts[3])
                w = float(parts[4])
                h = float(parts[5])
                conf = float(parts[6]) if len(parts) > 6 else 1.0
                class_id = int(parts[7]) if len(parts) > 7 else 0
                
                result = TrackResult(
                    frame_id=frame_id,
                    track_id=track_id,
                    bbox=(x, y, w, h),
                    confidence=conf,
                    class_id=class_id,
                )
                results.append(result)
                
            except (ValueError, IndexError):
                continue
    
    return results


def save_mot_results(
    results: List[TrackResult],
    output_path: Union[str, Path],
    format: str = "mot"
) -> None:
    """
    Save tracking results to MOT format file.
    
    This function sorts results by frame and track ID before saving,
    ensuring consistent output regardless of processing order.
    
    Args:
        results: List of TrackResult objects
        output_path: Output file path
        format: Output format ("mot" or "visdrone")
    
    Example:
        >>> results = [TrackResult(frame_id=1, track_id=1, ...)]
        >>> save_mot_results(results, "output/tracking.txt", format="mot")
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Sort by frame, then by track ID for consistent output
    results = sorted(results, key=lambda r: (r.frame_id, r.track_id))
    
    with open(output_path, 'w') as f:
        for result in results:
            if format == "mot":
                f.write(result.to_mot_line() + "\n")
            elif format == "visdrone":
                f.write(result.to_visdrone_line() + "\n")
            else:
                raise ValueError(f"Unknown output format: {format}")


def load_sequence_info(
    seq_path: Union[str, Path]
) -> Dict[str, Any]:
    """
    Load sequence information from seqinfo.ini file (MOTChallenge format).
    
    The seqinfo.ini file contains metadata about the video sequence including
    frame dimensions, frame rate, and sequence length.
    
    Args:
        seq_path: Path to seqinfo.ini file
    
    Returns:
        Dictionary with sequence metadata
    """
    seq_path = Path(seq_path)
    info = {}
    
    if not seq_path.exists():
        return info
    
    with open(seq_path, 'r') as f:
        for line in f:
            line = line.strip()
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()
                
                # Try to parse as number
                try:
                    if '.' in value:
                        info[key] = float(value)
                    else:
                        info[key] = int(value)
                except ValueError:
                    info[key] = value
    
    return info


def create_data_yaml(
    output_path: Union[str, Path],
    train_path: str,
    val_path: str,
    class_names: List[str],
    nc: Optional[int] = None,
) -> None:
    """
    Create a data.yaml file for Ultralytics training.
    
    This generates a properly formatted YAML configuration file that
    Ultralytics YOLOv8 expects for training.
    
    Args:
        output_path: Path to save the data.yaml file
        train_path: Path to training images
        val_path: Path to validation images
        class_names: List of class names in order
        nc: Number of classes (defaults to len(class_names))
    """
    import yaml
    
    if nc is None:
        nc = len(class_names)
    
    data = {
        "path": str(Path(output_path).parent.absolute()),
        "train": train_path,
        "val": val_path,
        "nc": nc,
        "names": {i: name for i, name in enumerate(class_names)},
    }
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


def collect_image_paths(
    image_dir: Union[str, Path],
    extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp'),
    recursive: bool = False,
) -> List[Path]:
    """
    Collect all image file paths from a directory.
    
    This function finds all files with specified extensions in a directory,
    optionally searching recursively through subdirectories.
    
    Args:
        image_dir: Directory to search
        extensions: Tuple of valid file extensions (case-insensitive)
        recursive: Whether to search subdirectories
    
    Returns:
        Sorted list of Path objects pointing to image files
    """
    image_dir = Path(image_dir)
    extensions = tuple(ext.lower() for ext in extensions)
    
    if recursive:
        images = [
            p for p in image_dir.rglob("*")
            if p.suffix.lower() in extensions
        ]
    else:
        images = [
            p for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        ]
    
    return sorted(images)


def get_label_path_from_image(
    image_path: Union[str, Path],
    images_dir: str = "images",
    labels_dir: str = "labels",
) -> Path:
    """
    Get the corresponding label file path for an image.
    
    This function implements the standard YOLO convention where labels
    are stored in a parallel directory structure, with .txt extension.
    
    Args:
        image_path: Path to the image file
        images_dir: Name of the images directory
        labels_dir: Name of the labels directory
    
    Returns:
        Path to the corresponding label file
    
    Example:
        >>> img = Path("data/images/train/frame001.jpg")
        >>> lbl = get_label_path_from_image(img)
        >>> print(lbl)  # data/labels/train/frame001.txt
    """
    image_path = Path(image_path)
    path_str = str(image_path)
    
    # Replace images dir with labels dir
    label_path_str = path_str.replace(f"/{images_dir}/", f"/{labels_dir}/")
    label_path_str = label_path_str.replace(f"\\{images_dir}\\", f"\\{labels_dir}\\")
    
    # Change extension to .txt
    label_path = Path(label_path_str).with_suffix('.txt')
    
    return label_path
