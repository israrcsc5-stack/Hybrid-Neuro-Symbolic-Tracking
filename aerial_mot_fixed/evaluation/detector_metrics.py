"""
Detector Metrics Evaluator for Aerial MOT
Computes detection metrics including mAP, precision, recall.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple
from collections import defaultdict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.geometry import obb_iou
from utils.io_utils import load_yolo_obb_labels, Detection


class DetectorMetricsEvaluator:
    """
    Evaluator for object detection metrics.
    
    This class computes standard detection metrics including precision, recall,
    and mean Average Precision (mAP) at various IoU thresholds. These metrics
    are essential for evaluating detector performance before tracking.
    
    The evaluator supports both axis-aligned and oriented bounding boxes,
    using polygon IoU for OBB evaluation which correctly handles rotated
    boxes. This is important for aerial vehicle detection where vehicles
    often appear at various orientations.
    
    Metrics computed include mAP@0.5 (standard COCO), mAP@0.5:0.95 (strict),
    per-class AP, and precision-recall curves for detailed analysis.
    """
    
    def __init__(
        self,
        iou_thresholds: Optional[List[float]] = None,
        class_names: Optional[List[str]] = None,
    ):
        """
        Initialize the evaluator.
        
        Args:
            iou_thresholds: IoU thresholds for AP computation.
                          Default is [0.5] for mAP@0.5.
            class_names: List of class names for per-class reporting.
        """
        self.iou_thresholds = iou_thresholds or [0.5]
        self.class_names = class_names or [
            "bike", "bus", "car", "other_vehicle", "taxi", "truck"
        ]
        
        self.all_predictions: List[Dict] = []
        self.all_ground_truth: List[Dict] = []
    
    def add_batch(
        self,
        predictions: List[Detection],
        ground_truth: List[Detection],
        image_id: int,
    ):
        """
        Add a batch of predictions and ground truth for a single image.
        
        This method accumulates detection results across multiple images
        for later metric computation. Each prediction and ground truth
        is tagged with an image ID for matching during evaluation.
        
        Args:
            predictions: List of Detection objects (predictions)
            ground_truth: List of Detection objects (ground truth)
            image_id: Unique identifier for the image
        """
        for pred in predictions:
            self.all_predictions.append({
                'image_id': image_id,
                'class_id': pred.class_id,
                'confidence': pred.confidence,
                'corners': pred.corners_abs if pred.corners_abs is not None else pred.corners,
            })
        
        for gt in ground_truth:
            self.all_ground_truth.append({
                'image_id': image_id,
                'class_id': gt.class_id,
                'corners': gt.corners_abs if gt.corners_abs is not None else gt.corners,
                'matched': False,
            })
    
    def compute_metrics(self) -> Dict[str, Any]:
        """
        Compute detection metrics from accumulated data.
        
        This method computes AP for each class at each IoU threshold, then
        aggregates to produce mAP scores. The computation follows the
        VOC/COCO evaluation protocol with interpolated precision-recall curves.
        
        Returns:
            Dictionary containing mAP, per-class AP, and other metrics.
        """
        if not self.all_predictions or not self.all_ground_truth:
            return self._empty_metrics()
        
        metrics = {
            'per_class_ap': {},
            'per_threshold_map': {},
        }
        
        all_aps = []
        
        for iou_thresh in self.iou_thresholds:
            class_aps = {}
            
            for class_id, class_name in enumerate(self.class_names):
                ap = self._compute_ap_for_class(class_id, iou_thresh)
                class_aps[class_name] = ap
                all_aps.append(ap)
            
            metrics['per_threshold_map'][f'mAP@{iou_thresh}'] = np.mean(list(class_aps.values()))
            
            if iou_thresh == 0.5:
                metrics['per_class_ap'] = class_aps
        
        metrics['mAP'] = np.mean(all_aps) if all_aps else 0.0
        metrics['mAP50'] = metrics['per_threshold_map'].get('mAP@0.5', 0.0)
        
        if 0.75 in self.iou_thresholds:
            metrics['mAP75'] = metrics['per_threshold_map'].get('mAP@0.75', 0.0)
        
        total_preds = len(self.all_predictions)
        total_gt = len(self.all_ground_truth)
        
        metrics['total_predictions'] = total_preds
        metrics['total_ground_truth'] = total_gt
        
        return metrics
    
    def _compute_ap_for_class(self, class_id: int, iou_threshold: float) -> float:
        """Compute AP for a single class at a specific IoU threshold."""
        class_preds = [p for p in self.all_predictions if p['class_id'] == class_id]
        class_gt = [g for g in self.all_ground_truth if g['class_id'] == class_id]
        
        if not class_gt:
            return 0.0
        
        class_preds = sorted(class_preds, key=lambda x: x['confidence'], reverse=True)
        
        gt_matched = {i: False for i in range(len(class_gt))}
        
        tp = []
        fp = []
        
        for pred in class_preds:
            best_iou = 0.0
            best_gt_idx = -1
            
            for gt_idx, gt in enumerate(class_gt):
                if gt['image_id'] != pred['image_id']:
                    continue
                if gt_matched[gt_idx]:
                    continue
                
                iou = obb_iou(pred['corners'], gt['corners'], format='corners')
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            if best_iou >= iou_threshold and best_gt_idx >= 0:
                tp.append(1)
                fp.append(0)
                gt_matched[best_gt_idx] = True
            else:
                tp.append(0)
                fp.append(1)
        
        if not tp:
            return 0.0
        
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        recall = tp_cumsum / len(class_gt)
        precision = tp_cumsum / (tp_cumsum + fp_cumsum)
        
        ap = self._compute_ap_from_pr(precision, recall)
        
        return ap
    
    def _compute_ap_from_pr(self, precision: np.ndarray, recall: np.ndarray) -> float:
        """Compute AP from precision-recall curve using 11-point interpolation."""
        recall = np.concatenate([[0], recall, [1]])
        precision = np.concatenate([[0], precision, [0]])
        
        for i in range(len(precision) - 2, -1, -1):
            precision[i] = max(precision[i], precision[i + 1])
        
        recall_thresholds = np.linspace(0, 1, 11)
        
        ap = 0.0
        for t in recall_thresholds:
            precisions_at_recall = precision[recall >= t]
            if len(precisions_at_recall) > 0:
                ap += np.max(precisions_at_recall)
        
        ap /= 11.0
        
        return ap
    
    def _empty_metrics(self) -> Dict[str, Any]:
        """Return empty metrics structure."""
        return {
            'mAP': 0.0,
            'mAP50': 0.0,
            'per_class_ap': {name: 0.0 for name in self.class_names},
            'per_threshold_map': {},
            'total_predictions': 0,
            'total_ground_truth': 0,
        }
    
    def get_summary_string(self, metrics: Dict[str, Any]) -> str:
        """Format metrics as a readable summary string."""
        lines = [
            "=" * 50,
            "Detection Metrics Summary",
            "=" * 50,
            f"mAP@0.5:    {metrics.get('mAP50', 0):.2f}%",
            f"mAP:        {metrics.get('mAP', 0):.2f}%",
            "-" * 50,
            "Per-class AP@0.5:",
        ]
        
        for class_name, ap in metrics.get('per_class_ap', {}).items():
            lines.append(f"  {class_name:15s}: {ap:.2f}%")
        
        lines.extend([
            "-" * 50,
            f"Total Predictions:  {metrics.get('total_predictions', 0)}",
            f"Total Ground Truth: {metrics.get('total_ground_truth', 0)}",
            "=" * 50,
        ])
        
        return "\n".join(lines)
    
    def reset(self):
        """Reset accumulated data."""
        self.all_predictions = []
        self.all_ground_truth = []
