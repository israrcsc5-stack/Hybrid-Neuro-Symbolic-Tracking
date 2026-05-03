"""
MOT Metrics Evaluator for Aerial MOT
Computes standard multi-object tracking metrics using motmetrics library.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import motmetrics as mm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.io_utils import load_mot_gt, TrackResult


class MOTMetricsEvaluator:
    """
    Evaluator for standard MOT metrics.
    
    This class computes the standard multi-object tracking metrics used in
    MOTChallenge benchmarks. These metrics provide a comprehensive view of
    tracking quality including both detection and association performance.
    
    Key metrics computed include MOTA (Multi-Object Tracking Accuracy), which
    combines false positives, false negatives, and identity switches into a
    single score. IDF1 measures identity preservation quality, and is often
    considered more important for re-identification tasks. Additional metrics
    like MT (mostly tracked), ML (mostly lost), and fragmentation provide
    insights into specific failure modes.
    
    The evaluator uses the motmetrics library for standardized computation
    that matches the official MOTChallenge evaluation protocol. Results can
    be computed per-sequence or aggregated across multiple sequences for
    overall dataset performance.
    """
    
    def __init__(self, iou_threshold: float = 0.5):
        """
        Initialize the evaluator.
        
        Args:
            iou_threshold: IoU threshold for matching GT to predictions.
                          The standard MOTChallenge threshold is 0.5.
        """
        self.iou_threshold = iou_threshold
        self.accumulators: Dict[str, mm.MOTAccumulator] = {}
    
    def add_sequence(
        self,
        sequence_name: str,
        gt_path: Union[str, Path],
        predictions: List[TrackResult],
        gt_format: str = "mot",
    ):
        """
        Add a sequence for evaluation.
        
        This method loads ground truth annotations and compares them with
        predictions for a single video sequence. The comparison results are
        stored in an accumulator for later metric computation.
        
        Args:
            sequence_name: Name identifier for the sequence
            gt_path: Path to ground truth file
            predictions: List of TrackResult predictions
            gt_format: Format of GT file ("mot" or "visdrone")
        """
        gt_by_frame = load_mot_gt(gt_path, format=gt_format)
        
        pred_by_frame: Dict[int, List[TrackResult]] = {}
        for pred in predictions:
            if pred.frame_id not in pred_by_frame:
                pred_by_frame[pred.frame_id] = []
            pred_by_frame[pred.frame_id].append(pred)
        
        all_frames = sorted(set(gt_by_frame.keys()) | set(pred_by_frame.keys()))
        
        acc = mm.MOTAccumulator(auto_id=True)
        
        for frame_id in all_frames:
            gt_objects = gt_by_frame.get(frame_id, [])
            pred_objects = pred_by_frame.get(frame_id, [])
            
            gt_ids = [obj['track_id'] for obj in gt_objects]
            gt_bboxes = [obj['bbox'] for obj in gt_objects]
            
            pred_ids = [pred.track_id for pred in pred_objects]
            pred_bboxes = [pred.bbox for pred in pred_objects]
            
            if gt_bboxes and pred_bboxes:
                distances = mm.distances.iou_matrix(
                    np.array(gt_bboxes),
                    np.array(pred_bboxes),
                    max_iou=1 - self.iou_threshold,
                )
            else:
                distances = np.empty((len(gt_bboxes), len(pred_bboxes)))
            
            acc.update(gt_ids, pred_ids, distances)
        
        self.accumulators[sequence_name] = acc
    
    def compute_metrics(
        self,
        sequences: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Compute MOT metrics for specified sequences.
        
        This method computes the full suite of MOT metrics either for specific
        sequences or for all sequences that have been added. When multiple
        sequences are specified, both per-sequence and aggregate metrics are
        returned.
        
        The metrics are computed using the standard MOTChallenge protocol,
        ensuring comparability with published results on standard benchmarks.
        
        Args:
            sequences: List of sequence names to evaluate, or None for all
        
        Returns:
            Dictionary containing metric values with keys like 'mota', 'idf1',
            'num_switches', etc. Also includes 'per_sequence' with individual
            sequence results when multiple sequences are evaluated.
        """
        if sequences is None:
            sequences = list(self.accumulators.keys())
        
        if not sequences:
            return {}
        
        accs = [self.accumulators[seq] for seq in sequences if seq in self.accumulators]
        names = [seq for seq in sequences if seq in self.accumulators]
        
        if not accs:
            return {}
        
        mh = mm.metrics.create()
        
        summary = mh.compute_many(
            accs,
            names=names,
            metrics=mm.metrics.motchallenge_metrics,
            generate_overall=True,
        )
        
        metrics = self._extract_metrics(summary)
        
        return metrics
    
    def _extract_metrics(self, summary: pd.DataFrame) -> Dict[str, Any]:
        """Extract metrics from motmetrics summary DataFrame."""
        if 'OVERALL' in summary.index:
            overall = summary.loc['OVERALL']
        else:
            overall = summary.iloc[-1]
        
        metrics = {
            'mota': float(overall.get('mota', 0)) * 100,
            'motp': float(overall.get('motp', 0)) * 100,
            'idf1': float(overall.get('idf1', 0)) * 100,
            'idr': float(overall.get('idr', 0)) * 100,
            'idp': float(overall.get('idp', 0)) * 100,
            'num_switches': int(overall.get('num_switches', 0)),
            'num_fragmentations': int(overall.get('num_fragmentations', 0)),
            'num_false_positives': int(overall.get('num_false_positives', 0)),
            'num_misses': int(overall.get('num_misses', 0)),
            'mostly_tracked': int(overall.get('mostly_tracked', 0)),
            'mostly_lost': int(overall.get('mostly_lost', 0)),
            'partially_tracked': int(overall.get('partially_tracked', 0)),
            'num_objects': int(overall.get('num_objects', 0)),
            'num_predictions': int(overall.get('num_predictions', 0)),
            'num_unique_objects': int(overall.get('num_unique_objects', 0)),
        }
        
        per_sequence = {}
        for seq_name in summary.index:
            if seq_name != 'OVERALL':
                row = summary.loc[seq_name]
                per_sequence[seq_name] = {
                    'mota': float(row.get('mota', 0)) * 100,
                    'idf1': float(row.get('idf1', 0)) * 100,
                    'num_switches': int(row.get('num_switches', 0)),
                }
        
        metrics['per_sequence'] = per_sequence
        
        return metrics
    
    def get_summary_string(self, metrics: Dict[str, Any]) -> str:
        """Format metrics as a readable summary string."""
        lines = [
            "=" * 50,
            "MOT Metrics Summary",
            "=" * 50,
            f"MOTA:  {metrics.get('mota', 0):.2f}%",
            f"IDF1:  {metrics.get('idf1', 0):.2f}%",
            f"MOTP:  {metrics.get('motp', 0):.2f}%",
            "-" * 50,
            f"ID Switches:     {metrics.get('num_switches', 0)}",
            f"Fragmentations:  {metrics.get('num_fragmentations', 0)}",
            f"False Positives: {metrics.get('num_false_positives', 0)}",
            f"Misses:          {metrics.get('num_misses', 0)}",
            "-" * 50,
            f"Mostly Tracked:    {metrics.get('mostly_tracked', 0)}",
            f"Partially Tracked: {metrics.get('partially_tracked', 0)}",
            f"Mostly Lost:       {metrics.get('mostly_lost', 0)}",
            "=" * 50,
        ]
        return "\n".join(lines)
    
    def reset(self):
        """Reset all accumulators."""
        self.accumulators = {}


def compute_mot_metrics(
    gt_path: Union[str, Path],
    predictions: List[TrackResult],
    iou_threshold: float = 0.5,
    gt_format: str = "mot",
) -> Dict[str, Any]:
    """
    Convenience function to compute MOT metrics for a single sequence.
    
    This function provides a simple interface for evaluating tracking results
    against ground truth without needing to manage the evaluator object directly.
    It is suitable for quick evaluations or when only a single sequence needs
    to be evaluated.
    
    Args:
        gt_path: Path to ground truth annotations
        predictions: List of TrackResult predictions
        iou_threshold: IoU threshold for matching
        gt_format: Format of GT file
    
    Returns:
        Dictionary of metric values
    """
    evaluator = MOTMetricsEvaluator(iou_threshold=iou_threshold)
    evaluator.add_sequence("sequence", gt_path, predictions, gt_format)
    return evaluator.compute_metrics()
