"""
Dataset Adapters for Aerial MOT
Provides dataset classes for loading rooftop data and video sequences.
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Callable, Any
from dataclasses import dataclass
import torch
from torch.utils.data import Dataset, DataLoader

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.io_utils import (
    load_yolo_obb_labels,
    collect_image_paths,
    get_label_path_from_image,
    Detection,
)
from utils.geometry import obb_to_corners, corners_to_obb


@dataclass
class FrameData:
    """
    Container for a single frame's data.
    
    This dataclass holds all information about a single frame including
    the image, detections/ground truth, and metadata. It serves as the
    standard output format for our dataset classes, providing a consistent
    interface for downstream processing whether for training, evaluation,
    or tracking.
    
    Attributes:
        frame_id: Sequential frame number (0-indexed for internal use)
        image: The frame image as a numpy array in BGR format
        detections: List of Detection objects (ground truth or predictions)
        image_path: Path to the source image file
        img_width: Image width in pixels
        img_height: Image height in pixels
        sequence_name: Name of the sequence this frame belongs to
        metadata: Additional frame metadata (optional)
    """
    frame_id: int
    image: np.ndarray
    detections: List[Detection]
    image_path: Path
    img_width: int
    img_height: int
    sequence_name: str = ""
    metadata: Optional[Dict[str, Any]] = None


class RooftopDataset(Dataset):
    """
    Dataset class for the rooftop aerial vehicle dataset.
    
    This class handles loading of the custom rooftop dataset annotated in
    YOLOv8-OBB format. It supports both training (random access) and
    sequential processing (for tracking evaluation) modes. The dataset
    follows the standard YOLO directory structure where images and labels
    are in parallel directories.
    
    The class also provides utilities for dataset analysis and visualization,
    helping to understand class distributions and object characteristics.
    
    Directory structure expected:
        dataset_root/
            images/
                train/
                    frame_000001.jpg
                    frame_000002.jpg
                    ...
                valid/
                    ...
            labels/
                train/
                    frame_000001.txt
                    frame_000002.txt
                    ...
                valid/
                    ...
    
    Args:
        image_dir: Path to the images directory (e.g., "data/images/train")
        class_names: List of class names in order
        transform: Optional transform function to apply to images
        load_labels: Whether to load labels (set False for inference-only)
        img_size: Resize images to this size (None for original size)
    
    Example:
        >>> dataset = RooftopDataset(
        ...     image_dir="data/images/train",
        ...     class_names=["bike", "bus", "car", "other_vehicle", "taxi", "truck"]
        ... )
        >>> frame_data = dataset[0]
        >>> print(f"Frame {frame_data.frame_id}: {len(frame_data.detections)} objects")
    """
    
    def __init__(
        self,
        image_dir: Union[str, Path],
        class_names: List[str],
        transform: Optional[Callable] = None,
        load_labels: bool = True,
        img_size: Optional[Tuple[int, int]] = None,
    ):
        self.image_dir = Path(image_dir)
        self.class_names = class_names
        self.transform = transform
        self.load_labels = load_labels
        self.img_size = img_size
        
        # Collect all image paths sorted by name for consistent ordering
        self.image_paths = collect_image_paths(self.image_dir)
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {self.image_dir}")
        
        # Get sequence name from directory structure
        self.sequence_name = self.image_dir.parent.name
        
        # Cache image dimensions from first image
        first_img = cv2.imread(str(self.image_paths[0]))
        self._original_height, self._original_width = first_img.shape[:2]
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> FrameData:
        """Load and return a single frame's data."""
        image_path = self.image_paths[idx]
        
        # Load image in BGR format as is standard for OpenCV/detection
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Failed to load image: {image_path}")
        
        img_height, img_width = image.shape[:2]
        
        # Resize if requested
        if self.img_size is not None:
            image = cv2.resize(image, self.img_size)
        
        # Load labels if requested
        detections = []
        if self.load_labels:
            label_path = get_label_path_from_image(image_path)
            if label_path.exists():
                detections = load_yolo_obb_labels(
                    label_path, 
                    img_width=img_width,
                    img_height=img_height
                )
        
        # Apply transform if provided
        if self.transform is not None:
            image = self.transform(image)
        
        return FrameData(
            frame_id=idx,
            image=image,
            detections=detections,
            image_path=image_path,
            img_width=img_width,
            img_height=img_height,
            sequence_name=self.sequence_name,
        )
    
    def get_class_statistics(self) -> Dict[str, int]:
        """
        Compute class distribution statistics.
        
        This method iterates through all labels to count objects per class,
        which is useful for understanding dataset balance and computing
        class weights for training.
        
        Returns:
            Dictionary mapping class names to counts
        """
        counts = {name: 0 for name in self.class_names}
        
        for idx in range(len(self)):
            frame_data = self[idx]
            for det in frame_data.detections:
                if 0 <= det.class_id < len(self.class_names):
                    counts[self.class_names[det.class_id]] += 1
        
        return counts
    
    def get_object_sizes(self) -> Dict[str, List[Tuple[float, float]]]:
        """
        Collect object sizes (width, height) for each class.
        
        This information is valuable for understanding the scale variation
        in the dataset and designing appropriate anchor sizes or multi-scale
        training strategies.
        
        Returns:
            Dictionary mapping class names to lists of (width, height) tuples
            in pixel coordinates
        """
        sizes = {name: [] for name in self.class_names}
        
        for idx in range(len(self)):
            frame_data = self[idx]
            for det in frame_data.detections:
                if det.corners_abs is not None:
                    # Compute width and height from corners
                    corners = det.corners_abs
                    edge1 = np.linalg.norm(corners[1] - corners[0])
                    edge2 = np.linalg.norm(corners[3] - corners[0])
                    w, h = max(edge1, edge2), min(edge1, edge2)
                    
                    if 0 <= det.class_id < len(self.class_names):
                        sizes[self.class_names[det.class_id]].append((w, h))
        
        return sizes


class SequenceDataset(Dataset):
    """
    Dataset for video sequence processing.
    
    This class handles video files or frame sequences for tracking evaluation.
    It provides sequential access to frames with consistent frame IDs, which
    is essential for multi-object tracking where temporal ordering matters.
    
    The class supports both video files (MP4, AVI, etc.) and directories of
    extracted frames, automatically detecting the input type based on whether
    the path is a file or directory.
    
    For tracking evaluation, this class also supports loading ground truth
    annotations in MOTChallenge format when available.
    
    Args:
        source: Path to video file or directory of frames
        gt_path: Optional path to ground truth annotations
        start_frame: First frame to process (0-indexed)
        end_frame: Last frame to process (None for all frames)
        frame_skip: Process every Nth frame (1 = all frames)
    
    Example:
        >>> # From video file
        >>> seq = SequenceDataset("video.mp4")
        >>> for frame_data in seq:
        ...     process(frame_data)
        
        >>> # From frame directory
        >>> seq = SequenceDataset("frames/", gt_path="gt/gt.txt")
    """
    
    def __init__(
        self,
        source: Union[str, Path],
        gt_path: Optional[Union[str, Path]] = None,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        frame_skip: int = 1,
    ):
        self.source = Path(source)
        self.gt_path = Path(gt_path) if gt_path else None
        self.start_frame = start_frame
        self.frame_skip = frame_skip
        
        # Determine source type and initialize accordingly
        if self.source.is_file():
            self._init_from_video()
        elif self.source.is_dir():
            self._init_from_frames()
        else:
            raise ValueError(f"Source not found: {self.source}")
        
        # Adjust end frame
        self.end_frame = end_frame if end_frame else self.total_frames
        self.end_frame = min(self.end_frame, self.total_frames)
        
        # Load ground truth if available
        self.gt_by_frame: Dict[int, List[Dict]] = {}
        if self.gt_path and self.gt_path.exists():
            from utils.io_utils import load_mot_gt
            self.gt_by_frame = load_mot_gt(self.gt_path)
        
        # Get sequence name
        self.sequence_name = self.source.stem if self.source.is_file() else self.source.name
    
    def _init_from_video(self):
        """Initialize from video file."""
        self._is_video = True
        self._cap = cv2.VideoCapture(str(self.source))
        
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video: {self.source}")
        
        self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self._cap.get(cv2.CAP_PROP_FPS)
        self.img_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.img_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # We'll reopen video for each access to allow random access
        self._cap.release()
    
    def _init_from_frames(self):
        """Initialize from frame directory."""
        self._is_video = False
        self.frame_paths = collect_image_paths(self.source)
        
        if len(self.frame_paths) == 0:
            raise ValueError(f"No frames found in {self.source}")
        
        self.total_frames = len(self.frame_paths)
        self.fps = 30.0  # Default, can be overridden
        
        # Get dimensions from first frame
        first_frame = cv2.imread(str(self.frame_paths[0]))
        self.img_height, self.img_width = first_frame.shape[:2]
    
    def __len__(self) -> int:
        """Return number of frames to process (accounting for skip and range)."""
        n_frames = self.end_frame - self.start_frame
        return (n_frames + self.frame_skip - 1) // self.frame_skip
    
    def __getitem__(self, idx: int) -> FrameData:
        """Load and return frame at given index."""
        # Convert index to actual frame number
        frame_id = self.start_frame + idx * self.frame_skip
        
        if frame_id >= self.end_frame:
            raise IndexError(f"Frame index {idx} out of range")
        
        # Load frame
        if self._is_video:
            cap = cv2.VideoCapture(str(self.source))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, image = cap.read()
            cap.release()
            
            if not ret:
                raise RuntimeError(f"Failed to read frame {frame_id}")
            
            image_path = self.source
        else:
            image_path = self.frame_paths[frame_id]
            image = cv2.imread(str(image_path))
            
            if image is None:
                raise RuntimeError(f"Failed to load frame: {image_path}")
        
        # Get ground truth for this frame if available
        # Note: MOTChallenge uses 1-based frame indexing
        gt_frame_id = frame_id + 1
        gt_objects = self.gt_by_frame.get(gt_frame_id, [])
        
        # Convert GT to Detection format for consistency
        detections = []
        for obj in gt_objects:
            x, y, w, h = obj["bbox"]
            # Create corners from axis-aligned bbox (for GT comparison)
            corners = np.array([
                [x, y], [x+w, y], [x+w, y+h], [x, y+h]
            ]) / np.array([self.img_width, self.img_height])
            
            det = Detection(
                class_id=obj.get("class_id", 0),
                confidence=obj.get("confidence", 1.0),
                corners=corners,
            )
            det.corners_abs = corners * np.array([self.img_width, self.img_height])
            detections.append(det)
        
        return FrameData(
            frame_id=frame_id,
            image=image,
            detections=detections,
            image_path=image_path,
            img_width=self.img_width,
            img_height=self.img_height,
            sequence_name=self.sequence_name,
            metadata={"gt_frame_id": gt_frame_id, "has_gt": len(gt_objects) > 0},
        )
    
    def __iter__(self):
        """Iterate through frames sequentially."""
        for i in range(len(self)):
            yield self[i]
    
    def __del__(self):
        """Clean up resources."""
        if hasattr(self, '_cap') and self._cap is not None:
            try:
                self._cap.release()
            except:
                pass


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> DataLoader:
    """
    Create a DataLoader with appropriate settings for aerial MOT.
    
    This factory function creates a DataLoader with sensible defaults for
    both training and inference scenarios. For training, set shuffle=True
    and drop_last=True. For inference/tracking, use shuffle=False to
    maintain frame order.
    
    Note that for tracking, you typically want batch_size=1 to process
    frames sequentially. Larger batch sizes are useful for detection
    training where frame order doesn't matter.
    
    Args:
        dataset: The dataset to load from
        batch_size: Number of samples per batch
        shuffle: Whether to shuffle data each epoch
        num_workers: Number of data loading workers
        pin_memory: Whether to pin memory for GPU transfer
        drop_last: Whether to drop the last incomplete batch
    
    Returns:
        Configured DataLoader instance
    """
    
    def collate_fn(batch: List[FrameData]) -> Dict[str, Any]:
        """
        Custom collate function for FrameData objects.
        
        Since our data contains variable-length detection lists and
        numpy arrays, we need a custom collate function that handles
        these appropriately.
        """
        return {
            "frame_ids": [item.frame_id for item in batch],
            "images": np.stack([item.image for item in batch]),
            "detections": [item.detections for item in batch],
            "image_paths": [item.image_path for item in batch],
            "img_widths": [item.img_width for item in batch],
            "img_heights": [item.img_height for item in batch],
            "sequence_names": [item.sequence_name for item in batch],
        }
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_fn,
    )


def extract_frames_from_video(
    video_path: Union[str, Path],
    output_dir: Union[str, Path],
    fps: Optional[float] = None,
    frame_format: str = "frame_{:06d}.jpg",
    quality: int = 95,
) -> int:
    """
    Extract frames from a video file to a directory.
    
    This utility function extracts all frames (or a subset based on fps) from
    a video file and saves them as individual image files. This is useful for
    converting video data to the frame-based format expected by detection and
    tracking pipelines.
    
    When fps is specified and is lower than the video's native fps, frames
    are uniformly sampled to achieve the target frame rate. This can reduce
    processing time while maintaining temporal coverage.
    
    Args:
        video_path: Path to input video file
        output_dir: Directory to save extracted frames
        fps: Target frame rate (None for native fps)
        frame_format: Format string for frame filenames
        quality: JPEG quality for saved frames (1-100)
    
    Returns:
        Number of frames extracted
    
    Example:
        >>> n_frames = extract_frames_from_video(
        ...     "video.mp4", 
        ...     "frames/",
        ...     fps=10  # Extract at 10 FPS
        ... )
        >>> print(f"Extracted {n_frames} frames")
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Compute frame sampling interval
    if fps is not None and fps < native_fps:
        sample_interval = native_fps / fps
    else:
        sample_interval = 1.0
    
    frame_count = 0
    saved_count = 0
    next_sample = 0.0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count >= next_sample:
            # Save this frame
            frame_path = output_dir / frame_format.format(saved_count)
            cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            saved_count += 1
            next_sample += sample_interval
        
        frame_count += 1
    
    cap.release()
    return saved_count
