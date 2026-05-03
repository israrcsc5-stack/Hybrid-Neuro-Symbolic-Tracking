"""
VisDrone Dataset Adapter for Aerial MOT
Provides dataset loading and evaluation utilities for VisDrone-MOT2020.

VisDrone is a large-scale aerial vehicle/pedestrian detection and tracking dataset
captured by various drone-mounted cameras. It includes diverse scenes with significant
scale variation, occlusion, and dense object scenarios. This adapter enables evaluation
on this standard benchmark for comparison with state-of-the-art methods.

VisDrone-MOT2020 structure:
    VisDrone2020-MOT-train/
        sequences/
            uav0000013_00000_v/
                0000001.jpg
                0000002.jpg
                ...
            ...
        annotations/
            uav0000013_00000_v.txt
            ...
    
    VisDrone2020-MOT-val/
        (same structure)
    
    VisDrone2020-MOT-test-dev/
        (images only, no annotations)

Annotation format (per line):
    <frame_id>,<target_id>,<bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>

Object categories:
    0: ignored regions
    1: pedestrian
    2: people
    3: bicycle
    4: car
    5: van
    6: truck
    7: tricycle
    8: awning-tricycle
    9: bus
    10: motor
    11: others

For our vehicle-focused task, we primarily use categories 3-11 (vehicles).
"""

import os
import csv
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.io_utils import Detection, TrackResult, save_mot_results


# VisDrone category mapping
VISDRONE_CATEGORIES = {
    0: "ignored",
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
    11: "others",
}

# Mapping from VisDrone categories to our 6 classes
# Our classes: 0:bike, 1:bus, 2:car, 3:other_vehicle, 4:taxi, 5:truck
VISDRONE_TO_OUR_CLASSES = {
    3: 0,   # bicycle -> bike
    4: 2,   # car -> car
    5: 3,   # van -> other_vehicle
    6: 5,   # truck -> truck
    7: 3,   # tricycle -> other_vehicle
    8: 3,   # awning-tricycle -> other_vehicle
    9: 1,   # bus -> bus
    10: 0,  # motor -> bike
    11: 3,  # others -> other_vehicle
}

# Inverse mapping for evaluation output
OUR_CLASSES_TO_VISDRONE = {
    0: 3,   # bike -> bicycle
    1: 9,   # bus -> bus
    2: 4,   # car -> car
    3: 5,   # other_vehicle -> van
    4: 4,   # taxi -> car (no taxi in VisDrone)
    5: 6,   # truck -> truck
}


@dataclass
class VisDroneSequence:
    """
    Information about a single VisDrone sequence.
    
    This dataclass holds metadata about a video sequence including
    path information, frame count, and annotations if available.
    """
    name: str
    image_dir: Path
    annotation_path: Optional[Path]
    num_frames: int
    img_width: int
    img_height: int
    has_annotations: bool


class VisDroneAdapter:
    """
    Adapter for the VisDrone-MOT dataset.
    
    This class provides methods to load, process, and evaluate on the VisDrone
    dataset. It handles the specific directory structure and annotation format
    of VisDrone while providing a consistent interface compatible with our
    tracking pipeline.
    
    The adapter supports all three VisDrone-MOT splits: train, val, and test-dev.
    For train and val, ground truth annotations are loaded and can be used for
    evaluation. For test-dev, only inference is supported as annotations are
    withheld by the challenge organizers.
    
    Key features:
    - Automatic sequence discovery and metadata extraction
    - Class mapping between VisDrone and our 6-class taxonomy
    - Ground truth loading in standard MOT format
    - Evaluation result export in VisDrone submission format
    
    Args:
        root_dir: Root directory of VisDrone-MOT dataset
        split: Dataset split ("train", "val", "test-dev")
        vehicle_only: If True, filter to vehicle classes only (ignore pedestrians)
    
    Example:
        >>> adapter = VisDroneAdapter("data/VisDrone2020-MOT-val", split="val")
        >>> for seq in adapter.sequences:
        ...     print(f"{seq.name}: {seq.num_frames} frames")
        
        >>> # Get dataloader for a sequence
        >>> dataset = adapter.get_sequence_dataset("uav0000013_00000_v")
    """
    
    def __init__(
        self,
        root_dir: Union[str, Path],
        split: str = "val",
        vehicle_only: bool = True,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.vehicle_only = vehicle_only
        
        # Validate directory structure
        self.sequences_dir = self.root_dir / "sequences"
        self.annotations_dir = self.root_dir / "annotations"
        
        if not self.sequences_dir.exists():
            raise ValueError(f"Sequences directory not found: {self.sequences_dir}")
        
        # Discover all sequences
        self.sequences: List[VisDroneSequence] = self._discover_sequences()
        
        if len(self.sequences) == 0:
            raise ValueError(f"No sequences found in {self.sequences_dir}")
    
    def _discover_sequences(self) -> List[VisDroneSequence]:
        """
        Discover all sequences in the dataset.
        
        This method scans the sequences directory to find all available
        video sequences, extracting metadata from each one including
        frame count and image dimensions.
        """
        sequences = []
        
        for seq_dir in sorted(self.sequences_dir.iterdir()):
            if not seq_dir.is_dir():
                continue
            
            # Get frame list
            frames = sorted(seq_dir.glob("*.jpg"))
            if not frames:
                continue
            
            # Get image dimensions from first frame
            first_frame = cv2.imread(str(frames[0]))
            if first_frame is None:
                continue
            
            img_height, img_width = first_frame.shape[:2]
            
            # Check for annotations
            ann_path = self.annotations_dir / f"{seq_dir.name}.txt"
            has_annotations = ann_path.exists()
            
            sequences.append(VisDroneSequence(
                name=seq_dir.name,
                image_dir=seq_dir,
                annotation_path=ann_path if has_annotations else None,
                num_frames=len(frames),
                img_width=img_width,
                img_height=img_height,
                has_annotations=has_annotations,
            ))
        
        return sequences
    
    def get_sequence(self, name: str) -> Optional[VisDroneSequence]:
        """Get sequence by name."""
        for seq in self.sequences:
            if seq.name == name:
                return seq
        return None
    
    def load_annotations(
        self, 
        sequence: Union[str, VisDroneSequence],
        map_to_our_classes: bool = True,
    ) -> Dict[int, List[Dict]]:
        """
        Load ground truth annotations for a sequence.
        
        This method reads the VisDrone annotation file and organizes the
        annotations by frame ID for efficient lookup during tracking
        evaluation. Optionally, class IDs can be mapped to our 6-class
        taxonomy for consistency with our detector.
        
        Args:
            sequence: Sequence name or VisDroneSequence object
            map_to_our_classes: If True, map VisDrone categories to our classes
        
        Returns:
            Dictionary mapping frame_id to list of annotation dictionaries
        """
        if isinstance(sequence, str):
            seq = self.get_sequence(sequence)
            if seq is None:
                raise ValueError(f"Sequence not found: {sequence}")
        else:
            seq = sequence
        
        if not seq.has_annotations:
            return {}
        
        gt_by_frame: Dict[int, List[Dict]] = {}
        
        with open(seq.annotation_path, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) < 8:
                    continue
                
                try:
                    frame_id = int(row[0])
                    track_id = int(row[1])
                    x = float(row[2])
                    y = float(row[3])
                    w = float(row[4])
                    h = float(row[5])
                    score = float(row[6])
                    category = int(row[7])
                    truncation = int(row[8]) if len(row) > 8 else 0
                    occlusion = int(row[9]) if len(row) > 9 else 0
                    
                    # Skip ignored regions and pedestrians if vehicle_only
                    if category == 0:  # ignored regions
                        continue
                    if self.vehicle_only and category in [1, 2]:  # pedestrians
                        continue
                    
                    # Map class if requested
                    if map_to_our_classes:
                        if category not in VISDRONE_TO_OUR_CLASSES:
                            continue
                        class_id = VISDRONE_TO_OUR_CLASSES[category]
                    else:
                        class_id = category
                    
                    obj = {
                        "track_id": track_id,
                        "bbox": (x, y, w, h),
                        "class_id": class_id,
                        "original_category": category,
                        "score": score,
                        "truncation": truncation,
                        "occlusion": occlusion,
                    }
                    
                    if frame_id not in gt_by_frame:
                        gt_by_frame[frame_id] = []
                    gt_by_frame[frame_id].append(obj)
                    
                except (ValueError, IndexError):
                    continue
        
        return gt_by_frame
    
    def get_sequence_dataset(
        self, 
        sequence: Union[str, VisDroneSequence]
    ) -> "VisDroneMOTDataset":
        """
        Get a dataset object for a specific sequence.
        
        This creates a VisDroneMOTDataset that can be used with our
        tracking pipeline for inference and evaluation.
        
        Args:
            sequence: Sequence name or VisDroneSequence object
        
        Returns:
            VisDroneMOTDataset for the sequence
        """
        if isinstance(sequence, str):
            seq = self.get_sequence(sequence)
            if seq is None:
                raise ValueError(f"Sequence not found: {sequence}")
        else:
            seq = sequence
        
        return VisDroneMOTDataset(seq, self)
    
    def save_results(
        self,
        results: List[TrackResult],
        sequence_name: str,
        output_dir: Union[str, Path],
        format: str = "visdrone",
    ) -> Path:
        """
        Save tracking results for a sequence.
        
        This method exports tracking results in the format expected by
        the VisDrone evaluation toolkit, allowing submission to the
        challenge leaderboard.
        
        Args:
            results: List of TrackResult objects
            sequence_name: Name of the sequence
            output_dir: Output directory for results
            format: Output format ("visdrone" or "mot")
        
        Returns:
            Path to the saved results file
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_dir / f"{sequence_name}.txt"
        save_mot_results(results, output_path, format=format)
        
        return output_path
    
    def convert_to_yolo_obb(
        self,
        output_dir: Union[str, Path],
        include_angle: bool = True,
    ) -> None:
        """
        Convert VisDrone-MOT dataset to YOLO-OBB format for training.
        
        This method exports the dataset annotations to YOLO format with
        oriented bounding boxes (OBB). Since VisDrone uses axis-aligned
        boxes, the angle will be set to 0 for all objects.
        
        Output structure:
            output_dir/
                images/
                    seq1_frame0001.jpg
                    seq1_frame0002.jpg
                    ...
                labels/
                    seq1_frame0001.txt
                    seq1_frame0002.txt
                    ...
        
        YOLO-OBB format (per line):
            class_id cx cy w h angle
        
        Args:
            output_dir: Directory to save converted dataset
            include_angle: If True, include angle (set to 0 for axis-aligned)
        """
        import shutil
        
        output_dir = Path(output_dir)
        images_dir = output_dir / "images"
        labels_dir = output_dir / "labels"
        
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        total_images = 0
        total_objects = 0
        
        print(f"Converting {len(self.sequences)} sequences to YOLO-OBB format...")
        
        for seq_idx, seq in enumerate(self.sequences):
            print(f"  [{seq_idx+1}/{len(self.sequences)}] Processing {seq.name}...")
            
            # Load annotations for this sequence
            if not seq.has_annotations:
                print(f"    Skipping {seq.name} - no annotations")
                continue
            
            annotations = self.load_annotations(seq, map_to_our_classes=True)
            
            # Get all frames
            frames = sorted(seq.image_dir.glob("*.jpg"))
            
            for frame_path in frames:
                # Get frame number from filename (e.g., "0000001.jpg" -> 1)
                try:
                    frame_num = int(frame_path.stem)
                except ValueError:
                    continue
                
                # Get annotations for this frame
                frame_anns = annotations.get(frame_num, [])
                
                # Skip frames with no annotations (optional - you can remove this)
                # if not frame_anns:
                #     continue
                
                # Copy image
                new_img_name = f"{seq.name}_frame{frame_num:06d}.jpg"
                new_img_path = images_dir / new_img_name
                shutil.copy(frame_path, new_img_path)
                
                # Write labels
                new_label_name = f"{seq.name}_frame{frame_num:06d}.txt"
                new_label_path = labels_dir / new_label_name
                
                with open(new_label_path, 'w') as f:
                    for ann in frame_anns:
                        class_id = ann['class_id']
                        bbox = ann['bbox']  # [left, top, width, height]
                        
                        # Convert to normalized center format
                        cx = (bbox[0] + bbox[2] / 2) / seq.img_width
                        cy = (bbox[1] + bbox[3] / 2) / seq.img_height
                        w = bbox[2] / seq.img_width
                        h = bbox[3] / seq.img_height
                        
                        # Clamp values to [0, 1]
                        cx = max(0, min(1, cx))
                        cy = max(0, min(1, cy))
                        w = max(0, min(1, w))
                        h = max(0, min(1, h))
                        
                        if include_angle:
                            # YOLO-OBB format: class cx cy w h angle
                            f.write(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} 0.0\n")
                        else:
                            # Standard YOLO format: class cx cy w h
                            f.write(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                        
                        total_objects += 1
                
                total_images += 1
        
        print(f"\nConversion complete!")
        print(f"  Total images: {total_images}")
        print(f"  Total objects: {total_objects}")
        print(f"  Output directory: {output_dir}")
        
        # Create data.yaml
        data_yaml_path = output_dir / "data.yaml"
        self._create_data_yaml(output_dir, data_yaml_path)
        print(f"  Data config: {data_yaml_path}")
    
    def _create_data_yaml(self, data_dir: Path, output_path: Path) -> None:
        """Create data.yaml for YOLO training."""
        import yaml
        
        # Our class names
        class_names = ["bike", "bus", "car", "other_vehicle", "taxi", "truck"]
        
        data = {
            "path": str(data_dir.absolute()),
            "train": "images",
            "val": "images",  # Same for now, user should split
            "nc": len(class_names),
            "names": {i: name for i, name in enumerate(class_names)},
        }
        
        with open(output_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    def get_statistics(self) -> Dict[str, Any]:
        """
        Compute dataset statistics.
        
        This method analyzes the dataset to provide summary statistics
        including total frames, objects per class, and sequence lengths.
        Useful for understanding dataset characteristics before training
        or evaluation.
        
        Returns:
            Dictionary containing various dataset statistics
        """
        stats = {
            "num_sequences": len(self.sequences),
            "total_frames": sum(s.num_frames for s in self.sequences),
            "sequences_with_annotations": sum(1 for s in self.sequences if s.has_annotations),
            "class_counts": {},
            "sequence_lengths": [],
        }
        
        for seq in self.sequences:
            stats["sequence_lengths"].append(seq.num_frames)
            
            if seq.has_annotations:
                gt = self.load_annotations(seq, map_to_our_classes=False)
                for frame_objects in gt.values():
                    for obj in frame_objects:
                        cat = obj["original_category"]
                        cat_name = VISDRONE_CATEGORIES.get(cat, f"unknown_{cat}")
                        if cat_name not in stats["class_counts"]:
                            stats["class_counts"][cat_name] = 0
                        stats["class_counts"][cat_name] += 1
        
        return stats


class VisDroneMOTDataset:
    """
    Dataset class for a single VisDrone-MOT sequence.
    
    This class provides indexed and sequential access to frames from a
    VisDrone sequence, along with corresponding ground truth annotations
    when available. It implements the same interface as our RooftopDataset
    and SequenceDataset for seamless integration with the tracking pipeline.
    
    The dataset handles frame loading, annotation parsing, and provides
    convenient iteration methods for both single-frame access and
    sequential processing.
    
    Args:
        sequence: VisDroneSequence metadata object
        adapter: Parent VisDroneAdapter for accessing shared resources
    """
    
    def __init__(self, sequence: VisDroneSequence, adapter: VisDroneAdapter):
        self.sequence = sequence
        self.adapter = adapter
        
        # Get sorted list of frame paths
        self.frame_paths = sorted(sequence.image_dir.glob("*.jpg"))
        
        # Load annotations
        self.gt_by_frame = adapter.load_annotations(sequence)
    
    def __len__(self) -> int:
        return len(self.frame_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load and return frame at given index."""
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range [0, {len(self)})")
        
        frame_path = self.frame_paths[idx]
        image = cv2.imread(str(frame_path))
        
        if image is None:
            raise RuntimeError(f"Failed to load frame: {frame_path}")
        
        # Frame ID (1-indexed for VisDrone)
        frame_id = idx + 1
        
        # Get ground truth for this frame
        gt_objects = self.gt_by_frame.get(frame_id, [])
        
        return {
            "frame_id": frame_id,
            "image": image,
            "gt_objects": gt_objects,
            "image_path": frame_path,
            "img_width": self.sequence.img_width,
            "img_height": self.sequence.img_height,
            "sequence_name": self.sequence.name,
            "has_gt": len(gt_objects) > 0,
        }
    
    def __iter__(self):
        """Iterate through frames sequentially."""
        for i in range(len(self)):
            yield self[i]
    
    @property
    def num_frames(self) -> int:
        return len(self)
    
    @property
    def sequence_name(self) -> str:
        return self.sequence.name
    
    @property
    def img_size(self) -> Tuple[int, int]:
        return (self.sequence.img_width, self.sequence.img_height)


def create_visdrone_data_yaml(
    visdrone_root: Union[str, Path],
    output_path: Union[str, Path],
    train_split: str = "train",
    val_split: str = "val",
) -> Path:
    """
    Create a data.yaml file for training on VisDrone with Ultralytics.
    
    This function generates the YAML configuration file required by
    Ultralytics YOLOv8 for training on VisDrone data. It sets up the
    proper paths and class definitions.
    
    Note: VisDrone images need to be organized in YOLO format (images/labels
    directories) before training. Use convert_visdrone_to_yolo() first.
    
    Args:
        visdrone_root: Root directory containing VisDrone data
        output_path: Path to save the data.yaml file
        train_split: Name of training split
        val_split: Name of validation split
    
    Returns:
        Path to the created data.yaml file
    """
    import yaml
    
    visdrone_root = Path(visdrone_root)
    output_path = Path(output_path)
    
    # VisDrone class names (vehicle only)
    class_names = ["bicycle", "car", "van", "truck", "tricycle", 
                   "awning-tricycle", "bus", "motor"]
    
    data = {
        "path": str(visdrone_root.absolute()),
        "train": f"{train_split}/images",
        "val": f"{val_split}/images",
        "nc": len(class_names),
        "names": {i: name for i, name in enumerate(class_names)},
    }
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    
    return output_path
