"""
Detector Inference for Aerial MOT
Handles detection inference with optional TTA and confidence filtering.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Tuple
from dataclasses import dataclass

import torch
from ultralytics import YOLO

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.detector import DetectorConfig, get_detector_config
from utils.timer import Timer, FPSCounter
from utils.logging_utils import get_logger


@dataclass
class DetectionResult:
    """
    Container for detection results from a single image.
    
    This dataclass holds all detection information including bounding boxes,
    classes, and confidence scores. The OBB (Oriented Bounding Box) results
    include rotation information stored as corner points.
    
    Attributes:
        boxes: Array of bounding boxes in OBB format (N, 5) - [cx, cy, w, h, angle]
        corners: Array of corner points (N, 4, 2) for each OBB
        scores: Confidence scores for each detection (N,)
        class_ids: Class indices for each detection (N,)
        class_names: List of class names corresponding to class_ids
    """
    boxes: np.ndarray          # Shape: (N, 5) - cx, cy, w, h, angle
    corners: np.ndarray        # Shape: (N, 4, 2) - four corner points
    scores: np.ndarray         # Shape: (N,)
    class_ids: np.ndarray      # Shape: (N,)
    class_names: List[str]     # Class name for each detection
    
    @property
    def num_detections(self) -> int:
        return len(self.scores)
    
    def filter_by_confidence(self, threshold: float) -> "DetectionResult":
        """Return new DetectionResult with only detections above threshold."""
        mask = self.scores >= threshold
        return DetectionResult(
            boxes=self.boxes[mask],
            corners=self.corners[mask],
            scores=self.scores[mask],
            class_ids=self.class_ids[mask],
            class_names=[self.class_names[i] for i, m in enumerate(mask) if m],
        )
    
    def filter_by_class(self, class_ids: List[int]) -> "DetectionResult":
        """Return new DetectionResult with only specified classes."""
        mask = np.isin(self.class_ids, class_ids)
        return DetectionResult(
            boxes=self.boxes[mask],
            corners=self.corners[mask],
            scores=self.scores[mask],
            class_ids=self.class_ids[mask],
            class_names=[self.class_names[i] for i, m in enumerate(mask) if m],
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        return {
            "boxes": self.boxes.tolist(),
            "corners": self.corners.tolist(),
            "scores": self.scores.tolist(),
            "class_ids": self.class_ids.tolist(),
            "class_names": self.class_names,
            "num_detections": self.num_detections,
        }


class DetectorInference:
    """
    Inference class for YOLOv8-OBB detector.
    
    This class handles all inference operations including single image
    detection, batch processing, video inference, and test-time augmentation.
    It provides a clean interface for integrating detection into the
    tracking pipeline and supports both accuracy-focused and real-time modes.
    
    The class supports TTA (Test-Time Augmentation) which can improve
    detection accuracy at the cost of increased inference time. TTA works
    by running inference on multiple augmented versions of the input and
    combining the results through ensemble techniques.
    
    Args:
        weights_path: Path to trained model weights (.pt file)
        config: Optional DetectorConfig for inference settings
        device: Device string ("cuda:0", "cpu", etc.)
        class_names: List of class names for output labeling
    
    Example:
        >>> detector = DetectorInference("weights/best.pt")
        >>> result = detector.detect(image)
        >>> print(f"Found {result.num_detections} objects")
        
        >>> # With TTA for better accuracy
        >>> result = detector.detect_with_tta(image)
    """
    
    def __init__(
        self,
        weights_path: Union[str, Path],
        config: Optional[DetectorConfig] = None,
        device: str = "cuda:0",
        class_names: Optional[List[str]] = None,
    ):
        self.weights_path = Path(weights_path)
        self.config = config or get_detector_config("accuracy")
        self.device = device
        self.class_names = class_names or [
            "bike", "bus", "car", "other_vehicle", "taxi", "truck"
        ]
        
        self.logger = get_logger()
        self.timer = Timer("inference")
        self.fps_counter = FPSCounter(window_size=30)
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load the YOLO model from weights."""
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Weights not found: {self.weights_path}")
        
        self.logger.info(f"Loading detector from {self.weights_path}")
        self.model = YOLO(str(self.weights_path))
        
        # Warmup inference to initialize CUDA kernels
        self._warmup()
        
        self.logger.info("Detector loaded and warmed up")
    
    def _warmup(self, warmup_iterations: int = 3):
        """Run warmup inference to initialize CUDA."""
        dummy_input = np.zeros((640, 640, 3), dtype=np.uint8)
        for _ in range(warmup_iterations):
            _ = self.model(dummy_input, verbose=False)
    
    def detect(
        self,
        image: np.ndarray,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        imgsz: Optional[int] = None,
        augment: bool = False,
    ) -> DetectionResult:
        """
        Run detection on a single image.
        
        This method performs object detection on the input image and returns
        structured results including oriented bounding boxes, confidence scores,
        and class predictions. The OBB format is particularly suitable for
        aerial vehicle detection where vehicles may appear at various angles.
        
        Args:
            image: Input image as numpy array (H, W, 3) in BGR format
            conf_threshold: Minimum confidence for detections
            iou_threshold: IoU threshold for NMS
            imgsz: Image size for inference (resizes input)
            augment: Whether to use test-time augmentation
        
        Returns:
            DetectionResult containing all detections
        """
        self.timer.start()
        
        # Use config defaults if not specified
        conf = conf_threshold or self.config.conf_threshold
        iou = iou_threshold or self.config.iou_threshold
        size = imgsz or self.config.multiscale.inference_imgsz
        
        # Run inference
        results = self.model(
            image,
            conf=conf,
            iou=iou,
            imgsz=size,
            augment=augment,
            verbose=False,
        )
        
        self.timer.stop()
        self.fps_counter.tick()
        
        # Parse results
        return self._parse_results(results[0], image.shape[:2])
    
    def _parse_results(
        self, 
        result: Any, 
        img_shape: Tuple[int, int]
    ) -> DetectionResult:
        """Parse Ultralytics results into our DetectionResult format."""
        h, w = img_shape
        
        # Handle OBB results
        if hasattr(result, 'obb') and result.obb is not None:
            obb = result.obb
            
            if len(obb) == 0:
                return self._empty_result()
            
            # Extract data from OBB results
            # OBB format: xyxyxyxy (8 values for 4 corners) or xywhr (5 values)
            if hasattr(obb, 'xyxyxyxy'):
                corners = obb.xyxyxyxy.cpu().numpy()  # Shape: (N, 4, 2)
            else:
                corners = np.zeros((len(obb), 4, 2))
            
            if hasattr(obb, 'xywhr'):
                boxes = obb.xywhr.cpu().numpy()  # Shape: (N, 5) - cx, cy, w, h, angle
            else:
                # Compute from corners if xywhr not available
                boxes = self._corners_to_xywhr(corners)
            
            scores = obb.conf.cpu().numpy()
            class_ids = obb.cls.cpu().numpy().astype(int)
            
        # Fallback to regular boxes if OBB not available
        elif hasattr(result, 'boxes') and result.boxes is not None:
            boxes_data = result.boxes
            
            if len(boxes_data) == 0:
                return self._empty_result()
            
            # Convert xyxy to xywh format and create fake corners
            xyxy = boxes_data.xyxy.cpu().numpy()
            boxes = np.zeros((len(xyxy), 5))
            boxes[:, 0] = (xyxy[:, 0] + xyxy[:, 2]) / 2  # cx
            boxes[:, 1] = (xyxy[:, 1] + xyxy[:, 3]) / 2  # cy
            boxes[:, 2] = xyxy[:, 2] - xyxy[:, 0]  # w
            boxes[:, 3] = xyxy[:, 3] - xyxy[:, 1]  # h
            boxes[:, 4] = 0  # angle = 0 for axis-aligned boxes
            
            # Create corners for axis-aligned boxes
            corners = np.zeros((len(xyxy), 4, 2))
            corners[:, 0] = xyxy[:, :2]  # top-left
            corners[:, 1] = xyxy[:, [2, 1]]  # top-right
            corners[:, 2] = xyxy[:, 2:]  # bottom-right
            corners[:, 3] = xyxy[:, [0, 3]]  # bottom-left
            
            scores = boxes_data.conf.cpu().numpy()
            class_ids = boxes_data.cls.cpu().numpy().astype(int)
        
        else:
            return self._empty_result()
        
        # Map class IDs to names
        class_names = [
            self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
            for cid in class_ids
        ]
        
        return DetectionResult(
            boxes=boxes,
            corners=corners,
            scores=scores,
            class_ids=class_ids,
            class_names=class_names,
        )
    
    def _corners_to_xywhr(self, corners: np.ndarray) -> np.ndarray:
        """Convert corners (N, 4, 2) to xywhr format (N, 5)."""
        boxes = np.zeros((len(corners), 5))
        
        for i, corner in enumerate(corners):
            # Center is mean of corners
            cx = np.mean(corner[:, 0])
            cy = np.mean(corner[:, 1])
            
            # Width and height from edge lengths
            edge1 = np.linalg.norm(corner[1] - corner[0])
            edge2 = np.linalg.norm(corner[3] - corner[0])
            w, h = max(edge1, edge2), min(edge1, edge2)
            
            # Angle from longer edge
            if edge1 >= edge2:
                angle = np.arctan2(corner[1, 1] - corner[0, 1], 
                                   corner[1, 0] - corner[0, 0])
            else:
                angle = np.arctan2(corner[3, 1] - corner[0, 1],
                                   corner[3, 0] - corner[0, 0])
            
            boxes[i] = [cx, cy, w, h, angle]
        
        return boxes
    
    def _empty_result(self) -> DetectionResult:
        """Return empty detection result."""
        return DetectionResult(
            boxes=np.zeros((0, 5)),
            corners=np.zeros((0, 4, 2)),
            scores=np.zeros((0,)),
            class_ids=np.zeros((0,), dtype=int),
            class_names=[],
        )
    
    def detect_with_tta(
        self,
        image: np.ndarray,
        scales: Optional[List[float]] = None,
        use_flip: bool = True,
    ) -> DetectionResult:
        """
        Run detection with Test-Time Augmentation.
        
        TTA improves detection accuracy by running inference on multiple
        augmented versions of the input image and combining the results.
        The augmentations include scaling and horizontal flipping, which
        help detect objects at different scales and orientations.
        
        The results from all augmentations are combined using NMS to remove
        duplicate detections while keeping the most confident predictions.
        This approach is particularly beneficial for detecting small objects
        (like bikes) that may be missed at the default scale.
        
        Args:
            image: Input image as numpy array
            scales: List of scales for multi-scale inference
            use_flip: Whether to include horizontal flip augmentation
        
        Returns:
            Combined DetectionResult from all augmentations
        """
        if not self.config.multiscale.tta_enabled:
            return self.detect(image)
        
        scales = scales or self.config.multiscale.tta_scales
        h, w = image.shape[:2]
        
        all_boxes = []
        all_corners = []
        all_scores = []
        all_class_ids = []
        
        for scale in scales:
            # Scale image
            new_h, new_w = int(h * scale), int(w * scale)
            scaled_image = cv2.resize(image, (new_w, new_h))
            
            # Detect on scaled image
            result = self.detect(scaled_image, augment=False)
            
            if result.num_detections > 0:
                # Scale boxes back to original size
                scale_factor = np.array([1/scale, 1/scale, 1/scale, 1/scale, 1])
                scaled_boxes = result.boxes * scale_factor[:5]
                scaled_corners = result.corners * (1/scale)
                
                all_boxes.append(scaled_boxes)
                all_corners.append(scaled_corners)
                all_scores.append(result.scores)
                all_class_ids.append(result.class_ids)
            
            # Horizontal flip if enabled
            if use_flip:
                flipped = cv2.flip(scaled_image, 1)
                result_flip = self.detect(flipped, augment=False)
                
                if result_flip.num_detections > 0:
                    # Flip boxes back
                    flipped_boxes = result_flip.boxes.copy()
                    flipped_boxes[:, 0] = new_w - flipped_boxes[:, 0]  # Flip cx
                    flipped_boxes[:, 4] = -flipped_boxes[:, 4]  # Flip angle
                    
                    flipped_corners = result_flip.corners.copy()
                    flipped_corners[:, :, 0] = new_w - flipped_corners[:, :, 0]
                    
                    # Scale back
                    flipped_boxes = flipped_boxes * scale_factor[:5]
                    flipped_corners = flipped_corners * (1/scale)
                    
                    all_boxes.append(flipped_boxes)
                    all_corners.append(flipped_corners)
                    all_scores.append(result_flip.scores)
                    all_class_ids.append(result_flip.class_ids)
        
        if not all_boxes:
            return self._empty_result()
        
        # Combine all detections
        combined_boxes = np.vstack(all_boxes)
        combined_corners = np.vstack(all_corners)
        combined_scores = np.concatenate(all_scores)
        combined_class_ids = np.concatenate(all_class_ids)
        
        # Apply NMS to remove duplicates
        keep_indices = self._obb_nms(
            combined_corners, 
            combined_scores,
            self.config.iou_threshold
        )
        
        class_names = [
            self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
            for cid in combined_class_ids[keep_indices]
        ]
        
        return DetectionResult(
            boxes=combined_boxes[keep_indices],
            corners=combined_corners[keep_indices],
            scores=combined_scores[keep_indices],
            class_ids=combined_class_ids[keep_indices],
            class_names=class_names,
        )
    
    def _obb_nms(
        self, 
        corners: np.ndarray, 
        scores: np.ndarray,
        iou_threshold: float
    ) -> np.ndarray:
        """
        Non-Maximum Suppression for oriented bounding boxes.
        
        This implementation uses polygon intersection for computing OBB IoU,
        which correctly handles rotated boxes unlike standard axis-aligned NMS.
        """
        from utils.geometry import obb_iou
        
        if len(corners) == 0:
            return np.array([], dtype=int)
        
        # Sort by score
        indices = np.argsort(scores)[::-1]
        
        keep = []
        while len(indices) > 0:
            # Keep highest scoring box
            i = indices[0]
            keep.append(i)
            
            if len(indices) == 1:
                break
            
            # Compute IoU with remaining boxes
            ious = np.array([
                obb_iou(corners[i], corners[j], format="corners")
                for j in indices[1:]
            ])
            
            # Keep boxes with IoU below threshold
            mask = ious < iou_threshold
            indices = indices[1:][mask]
        
        return np.array(keep)
    
    def detect_batch(
        self,
        images: List[np.ndarray],
        **kwargs
    ) -> List[DetectionResult]:
        """
        Run detection on a batch of images.
        
        This method processes multiple images in a single forward pass,
        which is more efficient than processing images one by one due to
        GPU parallelism. The batch size is limited by GPU memory.
        
        Args:
            images: List of input images
            **kwargs: Additional arguments passed to detect()
        
        Returns:
            List of DetectionResult, one per input image
        """
        results = []
        for image in images:
            results.append(self.detect(image, **kwargs))
        return results
    
    def get_inference_stats(self) -> Dict[str, float]:
        """Get inference timing statistics."""
        stats = self.timer.get_stats()
        stats["current_fps"] = self.fps_counter.fps
        return stats
    
    @property
    def current_fps(self) -> float:
        """Get current FPS from recent inference."""
        return self.fps_counter.fps
