#!/usr/bin/env python3
"""
Evaluate Script for Aerial MOT
Computes MOT metrics and generates evaluation reports.
"""

import argparse
import sys
import json
from pathlib import Path
from typing import Dict, List, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation import MOTMetricsEvaluator, DetectorMetricsEvaluator, ProxyMetricsEvaluator
from utils.io_utils import load_mot_results, load_mot_gt, TrackResult
from utils.logging_utils import get_logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate tracking results against ground truth",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Input arguments
    parser.add_argument(
        "--results",
        type=str,
        required=True,
        help="Path to tracking results file (MOT format)",
    )
    parser.add_argument(
        "--gt",
        type=str,
        default=None,
        help="Path to ground truth file (MOT format). If not provided, uses proxy metrics.",
    )
    parser.add_argument(
        "--gt-format",
        type=str,
        default="mot",
        choices=["mot", "visdrone", "uavdt"],
        help="Ground truth format",
    )
    
    # Output arguments
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for reports",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="evaluation",
        help="Evaluation name for output files",
    )
    
    # Evaluation arguments
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for matching",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Video FPS (for proxy metrics)",
    )
    
    return parser.parse_args()


def load_results(results_path: Path) -> List[TrackResult]:
    """Load tracking results from file."""
    results = []
    
    with open(results_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 6:
                result = TrackResult(
                    frame_id=int(parts[0]) - 1,  # Convert to 0-indexed
                    track_id=int(parts[1]),
                    bbox=(
                        float(parts[2]),
                        float(parts[3]),
                        float(parts[4]),
                        float(parts[5]),
                    ),
                    confidence=float(parts[6]) if len(parts) > 6 else 1.0,
                    class_id=int(parts[7]) if len(parts) > 7 else 0,
                )
                results.append(result)
    
    return results


def evaluate_with_gt(
    results: List[TrackResult],
    gt_path: Path,
    gt_format: str,
    iou_threshold: float,
    logger,
) -> Dict:
    """Evaluate using ground truth annotations."""
    logger.info(f"Loading ground truth from: {gt_path}")
    
    evaluator = MOTMetricsEvaluator(iou_threshold=iou_threshold)
    evaluator.add_sequence("sequence", gt_path, results, gt_format)
    
    metrics = evaluator.compute_metrics()
    
    # Print summary
    summary = evaluator.get_summary_string(metrics)
    logger.info("\n" + summary)
    
    return metrics


def evaluate_proxy(
    results: List[TrackResult],
    fps: float,
    logger,
) -> Dict:
    """Evaluate using proxy metrics (no ground truth)."""
    logger.info("No ground truth provided, computing proxy metrics...")
    
    evaluator = ProxyMetricsEvaluator(fps=fps)
    evaluator.add_sequence(results)
    
    metrics = evaluator.compute_metrics()
    
    # Print summary
    summary = evaluator.get_summary_string(metrics)
    logger.info("\n" + summary)
    
    return metrics


def main():
    """Main evaluation function."""
    args = parse_args()
    
    logger = get_logger()
    logger.info("=" * 60)
    logger.info("Aerial MOT - Evaluation")
    logger.info("=" * 60)
    
    # Load results
    results_path = Path(args.results)
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")
    
    logger.info(f"Loading results from: {results_path}")
    results = load_results(results_path)
    logger.info(f"Loaded {len(results)} tracking results")
    
    # Evaluate
    if args.gt:
        gt_path = Path(args.gt)
        if not gt_path.exists():
            raise FileNotFoundError(f"Ground truth file not found: {gt_path}")
        
        metrics = evaluate_with_gt(
            results, gt_path, args.gt_format, args.iou_threshold, logger
        )
        metrics_type = "mot"
    else:
        metrics = evaluate_proxy(results, args.fps, logger)
        metrics_type = "proxy"
    
    # Save results
    if args.output:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save metrics JSON
        metrics_path = output_dir / f"{args.name}_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Metrics saved to: {metrics_path}")
        
        # Save human-readable report
        report_path = output_dir / f"{args.name}_report.txt"
        with open(report_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write(f"Evaluation Report: {args.name}\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Results file: {results_path}\n")
            f.write(f"Ground truth: {args.gt or 'Not provided'}\n")
            f.write(f"Metrics type: {metrics_type}\n")
            f.write(f"IoU threshold: {args.iou_threshold}\n\n")
            
            if metrics_type == "mot":
                f.write(f"MOTA: {metrics.get('mota', 0):.2f}%\n")
                f.write(f"IDF1: {metrics.get('idf1', 0):.2f}%\n")
                f.write(f"MOTP: {metrics.get('motp', 0):.2f}%\n\n")
                f.write(f"ID Switches: {metrics.get('num_switches', 0)}\n")
                f.write(f"Fragmentations: {metrics.get('num_fragmentations', 0)}\n")
                f.write(f"False Positives: {metrics.get('num_false_positives', 0)}\n")
                f.write(f"Misses: {metrics.get('num_misses', 0)}\n\n")
                f.write(f"Mostly Tracked: {metrics.get('mostly_tracked', 0)}\n")
                f.write(f"Mostly Lost: {metrics.get('mostly_lost', 0)}\n")
            else:
                f.write(f"Total Unique Tracks: {metrics.get('total_unique_tracks', 0)}\n")
                f.write(f"Total Detections: {metrics.get('total_detections', 0)}\n")
                f.write(f"Avg Track Lifetime: {metrics.get('avg_track_lifetime_seconds', 0):.2f}s\n\n")
                f.write(f"ID Stability Score: {metrics.get('id_stability_score', 0):.2%}\n")
                f.write(f"Spatial Consistency: {metrics.get('spatial_consistency_score', 0):.2%}\n")
                f.write(f"Fragmentation Indicator: {metrics.get('fragmentation_indicator', 0):.2%}\n")
        
        logger.info(f"Report saved to: {report_path}")
    
    logger.info("=" * 60)
    logger.info("Evaluation Complete!")
    logger.info("=" * 60)
    
    return metrics


if __name__ == "__main__":
    main()
