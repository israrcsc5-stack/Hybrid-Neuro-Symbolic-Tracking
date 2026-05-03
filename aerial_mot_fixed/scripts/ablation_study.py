#!/usr/bin/env python3
"""
Ablation Study Script for Aerial MOT
Runs systematic ablation experiments to evaluate component contributions.
"""

import argparse
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np

from configs.tracker import get_tracker_config, TRACKER_PRESETS
from configs.ablation_presets import ABLATION_PRESETS
from detector import DetectorInference
from tracker import HybridTracker
from tracker.baseline_trackers import SORTTracker, ByteTrackWrapper
from evaluation import MOTMetricsEvaluator, ProxyMetricsEvaluator
from visualization.comparison import create_metrics_comparison, create_ablation_table
from utils.seed import set_seed
from utils.logging_utils import get_logger, JSONLogger
from utils.io_utils import TrackResult, save_mot_results
from utils.timer import Timer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run ablation study for tracker components",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Input arguments
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input video or image sequence",
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to detector weights",
    )
    parser.add_argument(
        "--gt",
        type=str,
        default=None,
        help="Path to ground truth file (optional)",
    )
    
    # Output arguments
    parser.add_argument(
        "--output",
        type=str,
        default="runs/ablation",
        help="Output directory",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Experiment name (default: timestamp)",
    )
    
    # Ablation arguments
    parser.add_argument(
        "--presets",
        type=str,
        nargs="+",
        default=None,
        help="Specific presets to run (default: all)",
    )
    parser.add_argument(
        "--include-baselines",
        action="store_true",
        help="Include SORT and ByteTrack baselines",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: run only key configurations",
    )
    
    # Detection arguments
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.25,
        help="Detection confidence threshold",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Input image size",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="CUDA device",
    )
    
    # Other arguments
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames to process (for testing)",
    )
    
    return parser.parse_args()


def run_tracker_on_video(
    input_path: Path,
    detector: DetectorInference,
    tracker: Any,
    args,
    logger,
    tracker_name: str,
) -> List[TrackResult]:
    """Run a tracker on the video and return results."""
    
    logger.info(f"Running {tracker_name}...")
    
    all_results = []
    
    # Open video
    if input_path.is_file():
        cap = cv2.VideoCapture(str(input_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if args.max_frames:
            total_frames = min(total_frames, args.max_frames)
        frame_source = "video"
    else:
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = sorted([
            f for f in input_path.iterdir()
            if f.suffix.lower() in image_extensions
        ])
        total_frames = len(image_files)
        if args.max_frames:
            total_frames = min(total_frames, args.max_frames)
        frame_source = "images"
    
    timer = Timer(tracker_name)
    
    for frame_id in range(total_frames):
        # Read frame
        if frame_source == "video":
            ret, frame = cap.read()
            if not ret:
                break
        else:
            frame = cv2.imread(str(image_files[frame_id]))
        
        timer.start()
        
        # Run detection
        detections = detector.detect(
            frame,
            conf_threshold=args.conf_threshold,
            imgsz=args.imgsz,
        )
        
        # Convert to tracker format
        det_list = []
        for i in range(len(detections.scores)):
            det_list.append({
                'bbox': detections.boxes[i],
                'corners': detections.corners[i] if detections.corners is not None else None,
                'class_id': detections.class_ids[i],
                'confidence': detections.scores[i],
            })
        
        # Run tracking
        if hasattr(tracker, 'update'):
            tracker.update(det_list, frame_id)
        
        timer.stop()
        
        # Get results
        if hasattr(tracker, 'get_results_for_frame'):
            frame_results = tracker.get_results_for_frame(frame_id)
        else:
            # Handle baseline trackers
            frame_results = []
            if hasattr(tracker, 'tracks'):
                for track in tracker.tracks:
                    if hasattr(track, 'time_since_update') and track.time_since_update == 0:
                        bbox = track.get_state() if hasattr(track, 'get_state') else (0, 0, 0, 0)
                        frame_results.append(TrackResult(
                            frame_id=frame_id,
                            track_id=track.track_id,
                            class_id=getattr(track, 'class_id', 0),
                            confidence=getattr(track, 'confidence', 1.0),
                            bbox=tuple(bbox),
                        ))
        
        all_results.extend(frame_results)
        
        if frame_id % 500 == 0:
            logger.info(f"  {tracker_name}: Frame {frame_id}/{total_frames}")
    
    if frame_source == "video":
        cap.release()
    
    avg_time = timer.average * 1000  # Convert to ms
    fps = 1.0 / timer.average if timer.average > 0 else 0
    
    logger.info(f"  {tracker_name}: Completed ({avg_time:.1f}ms/frame, {fps:.1f} FPS)")
    
    return all_results


def main():
    """Main ablation study function."""
    args = parse_args()
    
    set_seed(args.seed)
    
    logger = get_logger()
    logger.info("=" * 60)
    logger.info("Aerial MOT - Ablation Study")
    logger.info("=" * 60)
    
    # Create output directory
    if args.name is None:
        args.name = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    output_dir = Path(args.output) / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize detector
    logger.info(f"Loading detector from: {args.weights}")
    detector = DetectorInference(
        weights_path=args.weights,
        device=args.device,
    )
    
    # Determine which configurations to run
    if args.presets:
        configs_to_run = {name: ABLATION_PRESETS[name] for name in args.presets if name in ABLATION_PRESETS}
    elif args.quick:
        # Quick mode: just key configurations
        quick_presets = ["baseline_full", "tracker_motion_only", "tracker_antiswap_only", "tracker_burst_only", "tracker_full"]
        configs_to_run = {name: ABLATION_PRESETS[name] for name in quick_presets if name in ABLATION_PRESETS}
    else:
        configs_to_run = ABLATION_PRESETS.copy()
    
    logger.info(f"Running {len(configs_to_run)} configurations:")
    for name in configs_to_run:
        logger.info(f"  - {name}")
    
    # Run ablation experiments
    all_results: Dict[str, Dict] = {}
    all_tracking_results: Dict[str, List[TrackResult]] = {}
    
    input_path = Path(args.input)
    
    for config_name, preset in configs_to_run.items():
        logger.info("-" * 40)
        
        # Create tracker with this configuration
        # AblationPreset contains both detector and tracker configs
        tracker_config = preset.tracker
        tracker = HybridTracker(tracker_config)
        
        # Run tracking
        results = run_tracker_on_video(
            input_path, detector, tracker, args, logger, config_name
        )
        
        all_tracking_results[config_name] = results
        
        # Save intermediate results
        results_path = output_dir / f"{config_name}_results.txt"
        save_mot_results(results, results_path)
        
        # Get tracker statistics
        stats = tracker.get_statistics()
        all_results[config_name] = {
            "config": config_name,
            "preset_name": preset.name,
            "description": preset.description,
            "ablation_code": tracker_config.get_ablation_code(),
            "enabled_components": tracker_config.get_enabled_components(),
            "stats": stats,
        }
        
        # Reset tracker for next run
        tracker.reset()
    
    # Run baseline trackers if requested
    if args.include_baselines:
        logger.info("-" * 40)
        logger.info("Running baseline trackers...")
        
        # SORT
        sort_tracker = SORTTracker(max_age=30, min_hits=3, iou_threshold=0.3)
        sort_results = run_tracker_on_video(
            input_path, detector, sort_tracker, args, logger, "SORT"
        )
        all_tracking_results["SORT"] = sort_results
        save_mot_results(sort_results, output_dir / "SORT_results.txt")
        all_results["SORT"] = {"config": "SORT", "stats": {}}
        
        # ByteTrack
        byte_tracker = ByteTrackWrapper(max_age=30, min_hits=3)
        byte_results = run_tracker_on_video(
            input_path, detector, byte_tracker, args, logger, "ByteTrack"
        )
        all_tracking_results["ByteTrack"] = byte_results
        save_mot_results(byte_results, output_dir / "ByteTrack_results.txt")
        all_results["ByteTrack"] = {"config": "ByteTrack", "stats": {}}
    
    # Evaluate all results
    logger.info("=" * 60)
    logger.info("Evaluating results...")
    
    metrics_results: Dict[str, Dict] = {}
    
    for config_name, results in all_tracking_results.items():
        if args.gt:
            evaluator = MOTMetricsEvaluator(iou_threshold=0.5)
            evaluator.add_sequence("sequence", args.gt, results, "mot")
            metrics = evaluator.compute_metrics()
        else:
            evaluator = ProxyMetricsEvaluator(fps=30.0)
            evaluator.add_sequence(results)
            metrics = evaluator.compute_metrics()
        
        metrics_results[config_name] = metrics
        all_results[config_name]["metrics"] = metrics
    
    # Save all results
    results_json_path = output_dir / "ablation_results.json"
    with open(results_json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"Results saved to: {results_json_path}")
    
    # Generate comparison visualization
    if args.gt:
        comparison_path = output_dir / "metrics_comparison.png"
        create_metrics_comparison(
            metrics_results,
            output_path=comparison_path,
            title="Ablation Study Results",
        )
        logger.info(f"Comparison plot saved to: {comparison_path}")
    
    # Generate ablation table
    table_path = output_dir / "ablation_table.md"
    if args.gt:
        table = create_ablation_table(metrics_results, output_path=table_path)
        logger.info(f"Ablation table saved to: {table_path}")
    
    # Print summary
    logger.info("=" * 60)
    logger.info("Ablation Study Complete!")
    logger.info("=" * 60)
    logger.info("\nResults Summary:")
    logger.info("-" * 60)
    
    for config_name, result in all_results.items():
        metrics = result.get("metrics", {})
        if args.gt:
            mota = metrics.get('mota', 0)
            idf1 = metrics.get('idf1', 0)
            idsw = metrics.get('num_switches', 0)
            logger.info(f"{config_name:20s}: MOTA={mota:5.1f}% IDF1={idf1:5.1f}% IDSW={idsw:4d}")
        else:
            tracks = metrics.get('total_unique_tracks', 0)
            stability = metrics.get('id_stability_score', 0)
            logger.info(f"{config_name:20s}: Tracks={tracks:4d} Stability={stability:.2%}")
    
    logger.info("-" * 60)
    logger.info(f"All outputs saved to: {output_dir}")
    
    return all_results


if __name__ == "__main__":
    main()
