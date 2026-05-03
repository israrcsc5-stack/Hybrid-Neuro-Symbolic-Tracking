#!/usr/bin/env python3
"""
Visualize Script for Aerial MOT
Generates various visualizations for tracking results.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np

from visualization import VideoOverlay, TrajectoryVisualizer
from utils.io_utils import TrackResult
from utils.logging_utils import get_logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate visualizations for tracking results",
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
        "--video",
        type=str,
        default=None,
        help="Path to input video (for video overlay)",
    )
    
    # Output arguments
    parser.add_argument(
        "--output",
        type=str,
        default="runs/visualize",
        help="Output directory",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="vis",
        help="Output name prefix",
    )
    
    # Visualization options
    parser.add_argument(
        "--video-overlay",
        action="store_true",
        help="Generate video with tracking overlay",
    )
    parser.add_argument(
        "--trajectories",
        action="store_true",
        help="Generate trajectory plot",
    )
    parser.add_argument(
        "--heatmap",
        action="store_true",
        help="Generate density heatmap",
    )
    parser.add_argument(
        "--lifetimes",
        action="store_true",
        help="Generate lifetime distribution plot",
    )
    parser.add_argument(
        "--stability",
        action="store_true",
        help="Generate ID stability plot",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate all visualizations",
    )
    
    # Overlay options
    parser.add_argument(
        "--color-by",
        type=str,
        default="id",
        choices=["id", "class"],
        help="Color tracks by ID or class",
    )
    parser.add_argument(
        "--draw-trajectory",
        action="store_true",
        help="Draw trajectory trails in video",
    )
    parser.add_argument(
        "--trajectory-length",
        type=int,
        default=30,
        help="Length of trajectory trail (frames)",
    )
    
    # Image size
    parser.add_argument(
        "--img-width",
        type=int,
        default=1920,
        help="Image width for plots",
    )
    parser.add_argument(
        "--img-height",
        type=int,
        default=1080,
        help="Image height for plots",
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


def organize_by_frame(results: List[TrackResult]) -> Dict[int, List[TrackResult]]:
    """Organize results by frame ID."""
    by_frame = {}
    for result in results:
        if result.frame_id not in by_frame:
            by_frame[result.frame_id] = []
        by_frame[result.frame_id].append(result)
    return by_frame


def main():
    """Main visualization function."""
    args = parse_args()
    
    logger = get_logger()
    logger.info("=" * 60)
    logger.info("Aerial MOT - Visualization")
    logger.info("=" * 60)
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load results
    results_path = Path(args.results)
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")
    
    logger.info(f"Loading results from: {results_path}")
    results = load_results(results_path)
    logger.info(f"Loaded {len(results)} tracking results")
    
    # Determine which visualizations to generate
    if args.all:
        args.video_overlay = args.video is not None
        args.trajectories = True
        args.heatmap = True
        args.lifetimes = True
        args.stability = True
    
    # Generate video overlay
    if args.video_overlay:
        if args.video is None:
            logger.warning("Video path required for video overlay, skipping...")
        else:
            video_path = Path(args.video)
            if not video_path.exists():
                logger.warning(f"Video not found: {video_path}, skipping...")
            else:
                logger.info("Generating video overlay...")
                
                overlay = VideoOverlay(
                    color_by=args.color_by,
                    draw_trajectory=args.draw_trajectory,
                    trajectory_length=args.trajectory_length,
                )
                
                results_by_frame = organize_by_frame(results)
                output_video = output_dir / f"{args.name}_tracking.mp4"
                
                overlay.process_video(
                    video_path,
                    output_video,
                    results_by_frame,
                    show_progress=True,
                )
                
                logger.info(f"Video saved to: {output_video}")
    
    # Create trajectory visualizer
    img_size = (args.img_width, args.img_height)
    traj_vis = TrajectoryVisualizer(img_size=img_size)
    
    # Get background image if video is available
    background_img = None
    if args.video:
        video_path = Path(args.video)
        if video_path.exists():
            cap = cv2.VideoCapture(str(video_path))
            ret, background_img = cap.read()
            cap.release()
    
    # Generate trajectory plot
    if args.trajectories:
        logger.info("Generating trajectory plot...")
        output_path = output_dir / f"{args.name}_trajectories.png"
        
        traj_vis.plot_trajectories(
            results,
            background_img=background_img,
            color_by=args.color_by,
            output_path=output_path,
            title="Track Trajectories",
        )
        
        logger.info(f"Trajectory plot saved to: {output_path}")
    
    # Generate heatmap
    if args.heatmap:
        logger.info("Generating density heatmap...")
        output_path = output_dir / f"{args.name}_heatmap.png"
        
        traj_vis.plot_trajectory_heatmap(
            results,
            output_path=output_path,
            title="Track Density Heatmap",
        )
        
        logger.info(f"Heatmap saved to: {output_path}")
    
    # Generate lifetime distribution
    if args.lifetimes:
        logger.info("Generating lifetime distribution...")
        output_path = output_dir / f"{args.name}_lifetimes.png"
        
        traj_vis.plot_track_lifetimes(
            results,
            output_path=output_path,
            title="Track Lifetime Distribution",
        )
        
        logger.info(f"Lifetime plot saved to: {output_path}")
    
    # Generate ID stability plot
    if args.stability:
        logger.info("Generating ID stability plot...")
        output_path = output_dir / f"{args.name}_stability.png"
        
        traj_vis.plot_id_stability(
            results,
            output_path=output_path,
            title="ID Stability Over Time",
        )
        
        logger.info(f"Stability plot saved to: {output_path}")
    
    logger.info("=" * 60)
    logger.info("Visualization Complete!")
    logger.info(f"Outputs saved to: {output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
