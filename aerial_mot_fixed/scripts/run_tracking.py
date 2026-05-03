#!/usr/bin/env python3
"""
Run Tracking Script for Aerial MOT - Version 4 (Fixed)
Runs the hybrid tracker on video or image sequence.

Key Fixes:
1. OBB visualization uses actual detection corners (not Kalman predicted)
2. ID labels placed at actual detection position (not predicted)
3. This prevents OBB lagging behind vehicles and IDs flying around
"""

import argparse
import sys
import json
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np

from configs.tracker import get_tracker_config, TRACKER_PRESETS
from detector import DetectorInference
from tracker import HybridTracker
from utils.seed import set_seed
from utils.logging_utils import get_logger
from utils.io_utils import save_mot_results, TrackResult
from utils.timer import Timer, FPSCounter


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run tracking on video or image sequence",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    parser.add_argument("--input", type=str, required=True, help="Path to input video or image directory")
    parser.add_argument("--output", type=str, default="runs/track", help="Output directory for results")
    parser.add_argument("--name", type=str, default="run", help="Experiment name")
    parser.add_argument("--weights", type=str, required=True, help="Path to detector weights")
    parser.add_argument("--conf-threshold", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--iou-threshold", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=1280, help="Input image size for detector")
    parser.add_argument("--tracker-preset", type=str, default="full", choices=list(TRACKER_PRESETS.keys()), help="Tracker configuration preset")
    parser.add_argument("--max-age", type=int, default=None, help="Override max age for track deletion")
    parser.add_argument("--min-hits", type=int, default=None, help="Override min hits for track confirmation")
    parser.add_argument("--device", type=str, default="0", help="CUDA device")
    parser.add_argument("--save-video", action="store_true", help="Save visualization video")
    parser.add_argument("--save-mot", action="store_true", help="Save results in MOT format")
    parser.add_argument("--show", action="store_true", help="Display results in window")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    return parser.parse_args()


def draw_rotated_box(frame, corners, color, thickness=2):
    """Draw a rotated bounding box from corner points."""
    if corners is None:
        return
    pts = np.array(corners, dtype=np.int32)
    cv2.polylines(frame, [pts], True, color, thickness)


def run_tracking(
    input_path: Path,
    detector: DetectorInference,
    tracker: HybridTracker,
    args,
    logger,
) -> List[TrackResult]:
    """Run tracking on video or image sequence with FIXED visualization."""
    
    all_results = []
    
    # Check display availability
    if args.show:
        import os
        if os.environ.get('DISPLAY') is None and os.name != 'nt':
            logger.warning("No display detected. Disabling --show.")
            args.show = False
    
    # Determine input type
    if input_path.is_file():
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {input_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(f"Video: {input_path}")
        logger.info(f"Frames: {total_frames}, FPS: {fps:.1f}, Size: {width}x{height}")
        frame_source = "video"
    else:
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = sorted([f for f in input_path.iterdir() if f.suffix.lower() in image_extensions])
        
        if not image_files:
            raise RuntimeError(f"No images found in: {input_path}")
        
        total_frames = len(image_files)
        fps = 30.0
        first_img = cv2.imread(str(image_files[0]))
        height, width = first_img.shape[:2]
        
        logger.info(f"Image sequence: {input_path}")
        logger.info(f"Frames: {total_frames}, Size: {width}x{height}")
        frame_source = "images"
    
    # Video writer setup
    video_writer = None
    if args.save_video:
        output_video_path = Path(args.output) / args.name / "tracking.mp4"
        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
    
    fps_counter = FPSCounter(window_size=30)
    timer = Timer("total")
    
    # Class-specific colors (BGR format)
    class_colors = {
        0: (0, 255, 0),    # bike - green
        1: (255, 0, 0),    # bus - blue
        2: (0, 255, 255),  # car - yellow
        3: (255, 0, 255),  # other_vehicle - magenta
        4: (0, 165, 255),  # taxi - orange
        5: (255, 255, 0),  # truck - cyan
    }
    class_names = ["bike", "bus", "car", "other", "taxi", "truck"]
    
    # Store current detections for visualization
    current_detections = {}
    
    frame_id = 0
    
    while True:
        # Read frame
        if frame_source == "video":
            ret, frame = cap.read()
            if not ret:
                break
        else:
            if frame_id >= len(image_files):
                break
            frame = cv2.imread(str(image_files[frame_id]))
        
        timer.start()
        
        # Run detection
        detections = detector.detect(
            frame,
            conf_threshold=args.conf_threshold,
            iou_threshold=args.iou_threshold,
            imgsz=args.imgsz,
        )
        
        # Convert to tracker format and store for visualization
        det_list = []
        current_detections = {}  # Reset for this frame
        
        for i in range(len(detections.scores)):
            det = {
                'bbox': detections.boxes[i],
                'corners': detections.corners[i] if detections.corners is not None else None,
                'class_id': detections.class_ids[i],
                'confidence': detections.scores[i],
            }
            det_list.append(det)
            
            # Store detection corners for visualization (indexed by detection index)
            if detections.corners is not None:
                current_detections[i] = {
                    'corners': detections.corners[i],
                    'bbox': detections.boxes[i],
                    'class_id': detections.class_ids[i],
                }
        
        # Run tracking
        tracks = tracker.update(det_list, frame_id)
        
        timer.stop()
        fps_counter.tick()
        
        # Get results for this frame
        frame_results = tracker.get_results_for_frame(frame_id)
        all_results.extend(frame_results)
        
        # ===== FIXED VISUALIZATION =====
        if args.save_video or args.show:
            vis_frame = frame.copy()
            
            # Draw tracks using DETECTION corners (not predicted)
            for track in tracks:
                class_id = track.class_id if hasattr(track, 'class_id') else 0
                color = class_colors.get(class_id, (0, 255, 0))
                class_name = class_names[class_id] if class_id < len(class_names) else f"cls{class_id}"
                
                # Get detection data from cache
                det_corners = tracker.get_detection_corners(track.track_id)
                det_pos = tracker.get_detection_position(track.track_id)
                
                # CRITICAL FIX: Only draw full visualization if we have DETECTION data
                # This prevents labels from "flying" when using Kalman predictions
                if det_corners is not None and det_pos is not None:
                    # Draw OBB box using actual detection corners
                    draw_rotated_box(vis_frame, det_corners, color, 2)
                    
                    # Draw label at actual detection position
                    cx, cy = det_pos
                    label = f"{class_name}:ID{track.track_id}"
                    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    
                    label_x = int(cx) - text_w // 2
                    label_y = int(cy) - 15
                    
                    # Draw background rectangle
                    cv2.rectangle(vis_frame,
                                  (label_x - 2, label_y - text_h - 2),
                                  (label_x + text_w + 2, label_y + 2),
                                  color, -1)
                    
                    # Draw text
                    cv2.putText(vis_frame, label, (label_x, label_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                # Skip drawing occluded tracks entirely - no flying labels!
            
            # Draw FPS and track count
            cv2.putText(vis_frame, f"FPS: {fps_counter.fps:.1f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(vis_frame, f"Tracks: {len(tracks)}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(vis_frame, f"Lost Bank: {tracker.stats.get('lost_bank_size', 0)}",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            
            if video_writer:
                video_writer.write(vis_frame)
            
            if args.show:
                try:
                    cv2.imshow("Tracking", vis_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                except cv2.error:
                    logger.warning("Display not available. Disabling --show mode.")
                    args.show = False
        
        # Progress
        if frame_id % 100 == 0:
            logger.info(
                f"Frame {frame_id}/{total_frames} | "
                f"FPS: {fps_counter.fps:.1f} | "
                f"Tracks: {len(tracks)} | "
                f"Recoveries: {tracker.stats.get('total_lost_recoveries', 0)}"
            )
        
        frame_id += 1
    
    # Cleanup
    if frame_source == "video":
        cap.release()
    if video_writer:
        video_writer.release()
    if args.show:
        cv2.destroyAllWindows()
    
    return all_results


def main():
    """Main function."""
    args = parse_args()
    set_seed(args.seed)
    
    logger = get_logger()
    logger.info("=" * 60)
    logger.info("Aerial MOT - Run Tracking (Version 5 - FIXED with Mahjong Logic)")
    logger.info("=" * 60)
    
    # Create output directory
    output_dir = Path(args.output) / args.name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize detector
    logger.info(f"Loading detector from: {args.weights}")
    detector = DetectorInference(weights_path=args.weights, device=args.device)
    
    # Initialize tracker
    logger.info(f"Initializing tracker with preset: {args.tracker_preset}")
    config = get_tracker_config(args.tracker_preset)
    
    if args.max_age is not None:
        config.management.max_age = args.max_age
    if args.min_hits is not None:
        config.management.n_init = args.min_hits
    
    tracker = HybridTracker(config)
    
    # Run tracking
    input_path = Path(args.input)
    results = run_tracking(input_path, detector, tracker, args, logger)
    
    # Save results
    if args.save_mot:
        mot_path = output_dir / "results.txt"
        save_mot_results(results, mot_path)
        logger.info(f"MOT results saved to: {mot_path}")
    
    # Save statistics
    stats = tracker.get_statistics()
    stats_path = output_dir / "statistics.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2, default=str)
    logger.info(f"Statistics saved to: {stats_path}")
    
    # Print summary
    logger.info("=" * 60)
    logger.info("Tracking Complete!")
    logger.info(f"Total tracks created: {stats['total_tracks_created']}")
    logger.info(f"Total associations: {stats['total_associations']}")
    logger.info(f"Total ID recoveries: {stats.get('total_lost_recoveries', 0)}")
    logger.info(f"Average FPS: {stats['current_fps']:.1f}")
    logger.info(f"Results saved to: {output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
