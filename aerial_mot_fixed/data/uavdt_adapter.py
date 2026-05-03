"""
UAVDT Dataset Adapter for Aerial MOT
Provides dataset loading and evaluation utilities for UAVDT benchmark.

UAVDT (Unmanned Aerial Vehicle Detection and Tracking) is a large-scale benchmark
for UAV-based object detection and tracking. It contains 100 video sequences 
captured from UAVs in urban environments with annotations for vehicles.

UAVDT structure:
    UAVDT/
        UAV-benchmark-M/
            M0101/
                img0001.jpg
                img0002.jpg
                ...
            M0102/
                ...
        UAV-benchmark-MOTD_v1.0/
            GT/
                M0101_gt.txt
                M0102_gt.txt
                ...

Ground truth format (per line):
    <frame_id>,<target_id>,<bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<out_of_view>,<occlusion>,<object_category>

Object categories in UAVDT:
    1: car
    2: truck  
    3: bus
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

from utils.io_utils import TrackResult, save_mot_results


# UAVDT category mapping
UAVDT_CATEGORIES = {
    1: "car",
    2: "truck",
    3: "bus",
}

# Mapping from UAVDT categories to our 6 classes
# Our classes: 0:bike, 1:bus, 2:car, 3:other_vehicle, 4:taxi, 5:truck
UAVDT_TO_OUR_CLASSES = {
    1: 2,  # car -> car
    2: 5,  # truck -> truck
    3: 1,  # bus -> bus
}


@dataclass
class UAVDTSequence:
    """Information about a single UAVDT sequence."""
    name: str
    image_dir: Path
    annotation_path: Optional[Path]
    num_frames: int
    img_width: int
    img_height: int
    has_annotations: bool


class UAVDTAdapter:
    """
    Adapter for the UAVDT dataset.
    
    This class provides methods to load, process, and evaluate on the UAVDT
    benchmark. UAVDT focuses specifically on vehicle tracking from UAV 
    perspectives, making it highly relevant for our aerial MOT task.
    
    The adapter handles UAVDT's specific directory structure and annotation
    format while providing a consistent interface for our tracking pipeline.
    
    Args:
        root_dir: Root directory of UAVDT dataset
        split: Dataset split ("train", "test")
        sequences_subdir: Subdirectory containing sequences (e.g., "UAV-benchmark-M")
        gt_subdir: Subdirectory containing ground truth
    
    Example:
        >>> adapter = UAVDTAdapter("data/UAVDT")
        >>> for seq in adapter.sequences:
        ...     print(f"{seq.name}: {seq.num_frames} frames")
    """
    
    def __init__(
        self,
        root_dir: Union[str, Path],
        split: str = "test",
        sequences_subdir: str = "UAV-benchmark-M",
        gt_subdir: str = "UAV-benchmark-MOTD_v1.0/GT",
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        
        # Set up directory paths
        self.sequences_dir = self.root_dir / sequences_subdir
        self.gt_dir = self.root_dir / gt_subdir
        
        if not self.sequences_dir.exists():
            raise ValueError(f"Sequences directory not found: {self.sequences_dir}")
        
        # Discover all sequences
        self.sequences: List[UAVDTSequence] = self._discover_sequences()
        
        if len(self.sequences) == 0:
            raise ValueError(f"No sequences found in {self.sequences_dir}")
    
    def _discover_sequences(self) -> List[UAVDTSequence]:
        """Discover all sequences in the dataset."""
        sequences = []
        
        for seq_dir in sorted(self.sequences_dir.iterdir()):
            if not seq_dir.is_dir():
                continue
            
            # Get frame list (UAVDT uses img*.jpg naming)
            frames = sorted(seq_dir.glob("img*.jpg"))
            if not frames:
                # Try alternative naming
                frames = sorted(seq_dir.glob("*.jpg"))
            if not frames:
                continue
            
            # Get image dimensions from first frame
            first_frame = cv2.imread(str(frames[0]))
            if first_frame is None:
                continue
            
            img_height, img_width = first_frame.shape[:2]
            
            # Check for annotations
            ann_path = self.gt_dir / f"{seq_dir.name}_gt.txt"
            has_annotations = ann_path.exists()
            
            sequences.append(UAVDTSequence(
                name=seq_dir.name,
                image_dir=seq_dir,
                annotation_path=ann_path if has_annotations else None,
                num_frames=len(frames),
                img_width=img_width,
                img_height=img_height,
                has_annotations=has_annotations,
            ))
        
        return sequences
    
    def get_sequence(self, name: str) -> Optional[UAVDTSequence]:
        """Get sequence by name."""
        for seq in self.sequences:
            if seq.name == name:
                return seq
        return None
    
    def load_annotations(
        self,
        sequence: Union[str, UAVDTSequence],
        map_to_our_classes: bool = True,
    ) -> Dict[int, List[Dict]]:
        """
        Load ground truth annotations for a sequence.
        
        Args:
            sequence: Sequence name or UAVDTSequence object
            map_to_our_classes: If True, map UAVDT categories to our classes
        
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
                if len(row) < 6:
                    continue
                
                try:
                    frame_id = int(row[0])
                    track_id = int(row[1])
                    x = float(row[2])
                    y = float(row[3])
                    w = float(row[4])
                    h = float(row[5])
                    out_of_view = int(row[6]) if len(row) > 6 else 0
                    occlusion = int(row[7]) if len(row) > 7 else 0
                    category = int(row[8]) if len(row) > 8 else 1
                    
                    # Skip out-of-view objects
                    if out_of_view == 1:
                        continue
                    
                    # Map class if requested
                    if map_to_our_classes:
                        if category not in UAVDT_TO_OUR_CLASSES:
                            class_id = 3  # other_vehicle
                        else:
                            class_id = UAVDT_TO_OUR_CLASSES[category]
                    else:
                        class_id = category
                    
                    obj = {
                        "track_id": track_id,
                        "bbox": (x, y, w, h),
                        "class_id": class_id,
                        "original_category": category,
                        "out_of_view": out_of_view,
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
        sequence: Union[str, UAVDTSequence]
    ) -> "UAVDTDataset":
        """Get a dataset object for a specific sequence."""
        if isinstance(sequence, str):
            seq = self.get_sequence(sequence)
            if seq is None:
                raise ValueError(f"Sequence not found: {sequence}")
        else:
            seq = sequence
        
        return UAVDTDataset(seq, self)
    
    def save_results(
        self,
        results: List[TrackResult],
        sequence_name: str,
        output_dir: Union[str, Path],
    ) -> Path:
        """Save tracking results for a sequence."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_dir / f"{sequence_name}.txt"
        save_mot_results(results, output_path, format="mot")
        
        return output_path
    
    def convert_to_yolo_obb(
        self,
        output_dir: Union[str, Path],
        include_angle: bool = True,
    ) -> None:
        """
        Convert UAVDT dataset to YOLO-OBB format for training.
        
        This method exports the dataset annotations to YOLO format with
        oriented bounding boxes (OBB). Since UAVDT uses axis-aligned
        boxes, the angle will be set to 0 for all objects.
        
        Output structure:
            output_dir/
                images/
                    seq1_frame0001.jpg
                    ...
                labels/
                    seq1_frame0001.txt
                    ...
        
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
            
            if not seq.has_annotations:
                print(f"    Skipping {seq.name} - no annotations")
                continue
            
            annotations = self.load_annotations(seq, map_to_our_classes=True)
            frames = sorted(seq.image_dir.glob("img*.jpg"))
            
            for frame_path in frames:
                # Get frame number from filename (e.g., "img000001.jpg" -> 1)
                try:
                    frame_num = int(frame_path.stem.replace("img", ""))
                except ValueError:
                    continue
                
                frame_anns = annotations.get(frame_num, [])
                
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
                        bbox = ann['bbox']
                        
                        cx = (bbox[0] + bbox[2] / 2) / seq.img_width
                        cy = (bbox[1] + bbox[3] / 2) / seq.img_height
                        w = bbox[2] / seq.img_width
                        h = bbox[3] / seq.img_height
                        
                        cx = max(0, min(1, cx))
                        cy = max(0, min(1, cy))
                        w = max(0, min(1, w))
                        h = max(0, min(1, h))
                        
                        if include_angle:
                            f.write(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} 0.0\n")
                        else:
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
        
        class_names = ["bike", "bus", "car", "other_vehicle", "taxi", "truck"]
        
        data = {
            "path": str(data_dir.absolute()),
            "train": "images",
            "val": "images",
            "nc": len(class_names),
            "names": {i: name for i, name in enumerate(class_names)},
        }
        
        with open(output_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    def get_statistics(self) -> Dict[str, Any]:
        """Compute dataset statistics."""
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
                        cat_name = UAVDT_CATEGORIES.get(cat, f"unknown_{cat}")
                        if cat_name not in stats["class_counts"]:
                            stats["class_counts"][cat_name] = 0
                        stats["class_counts"][cat_name] += 1
        
        return stats


class UAVDTDataset:
    """
    Dataset class for a single UAVDT sequence.
    
    Provides indexed and sequential access to frames from a UAVDT
    sequence, compatible with our tracking pipeline interface.
    """
    
    def __init__(self, sequence: UAVDTSequence, adapter: UAVDTAdapter):
        self.sequence = sequence
        self.adapter = adapter
        
        # Get sorted list of frame paths
        self.frame_paths = sorted(sequence.image_dir.glob("img*.jpg"))
        if not self.frame_paths:
            self.frame_paths = sorted(sequence.image_dir.glob("*.jpg"))
        
        # Load annotations
        self.gt_by_frame = adapter.load_annotations(sequence)
    
    def __len__(self) -> int:
        return len(self.frame_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load and return frame at given index."""
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range")
        
        frame_path = self.frame_paths[idx]
        image = cv2.imread(str(frame_path))
        
        if image is None:
            raise RuntimeError(f"Failed to load frame: {frame_path}")
        
        # Frame ID (1-indexed)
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
