#!/usr/bin/env python3
"""
Aerial MOT CLI
Main command-line interface for the aerial vehicle tracking system.
"""

import click
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """
    Aerial MOT: Multi-Object Tracking for Aerial Urban Vehicle Detection
    
    A paper-quality tracking system for rooftop camera footage with:
    - YOLOv8-OBB detection with attention modules
    - Hybrid tracker with anti-swap and burst occlusion handling
    - Systematic ablation study support
    - Comprehensive evaluation metrics
    """
    pass


@cli.command()
@click.option("--data", required=True, help="Path to dataset YAML file")
@click.option("--model", default="yolov8n-obb", help="Base model name")
@click.option("--preset", default="accuracy", help="Configuration preset")
@click.option("--epochs", default=100, help="Training epochs")
@click.option("--batch-size", default=16, help="Batch size")
@click.option("--imgsz", default=1280, help="Image size")
@click.option("--device", default="0", help="CUDA device")
@click.option("--project", default="runs/detect", help="Project directory")
@click.option("--name", default="train", help="Experiment name")
@click.option("--seed", default=42, help="Random seed")
def train(data, model, preset, epochs, batch_size, imgsz, device, project, name, seed):
    """Train the YOLOv8-OBB detector."""
    from scripts.train_detector import main as train_main
    import sys
    
    sys.argv = [
        "train_detector.py",
        "--data", data,
        "--model", model,
        "--preset", preset,
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--imgsz", str(imgsz),
        "--device", device,
        "--project", project,
        "--name", name,
        "--seed", str(seed),
    ]
    
    train_main()


@cli.command()
@click.option("--input", required=True, help="Input video or image directory")
@click.option("--weights", required=True, help="Detector weights path")
@click.option("--output", default="runs/track", help="Output directory")
@click.option("--name", default="run", help="Experiment name")
@click.option("--tracker-preset", default="full", help="Tracker preset")
@click.option("--conf-threshold", default=0.25, help="Detection confidence threshold")
@click.option("--imgsz", default=1280, help="Image size")
@click.option("--device", default="0", help="CUDA device")
@click.option("--save-video", is_flag=True, help="Save visualization video")
@click.option("--save-mot", is_flag=True, help="Save MOT format results")
@click.option("--show", is_flag=True, help="Display results in window")
def track(input, weights, output, name, tracker_preset, conf_threshold, imgsz, device, save_video, save_mot, show):
    """Run tracking on video or image sequence."""
    from scripts.run_tracking import main as track_main
    import sys
    
    argv = [
        "run_tracking.py",
        "--input", input,
        "--weights", weights,
        "--output", output,
        "--name", name,
        "--tracker-preset", tracker_preset,
        "--conf-threshold", str(conf_threshold),
        "--imgsz", str(imgsz),
        "--device", device,
    ]
    
    if save_video:
        argv.append("--save-video")
    if save_mot:
        argv.append("--save-mot")
    if show:
        argv.append("--show")
    
    sys.argv = argv
    track_main()


@cli.command()
@click.option("--results", required=True, help="Path to tracking results file")
@click.option("--gt", default=None, help="Path to ground truth file")
@click.option("--gt-format", default="mot", help="Ground truth format")
@click.option("--output", default=None, help="Output directory for reports")
@click.option("--name", default="evaluation", help="Evaluation name")
@click.option("--iou-threshold", default=0.5, help="IoU threshold")
def evaluate(results, gt, gt_format, output, name, iou_threshold):
    """Evaluate tracking results against ground truth."""
    from scripts.evaluate import main as eval_main
    import sys
    
    argv = [
        "evaluate.py",
        "--results", results,
        "--iou-threshold", str(iou_threshold),
        "--name", name,
    ]
    
    if gt:
        argv.extend(["--gt", gt, "--gt-format", gt_format])
    if output:
        argv.extend(["--output", output])
    
    sys.argv = argv
    eval_main()


@cli.command()
@click.option("--results", required=True, help="Path to tracking results file")
@click.option("--video", default=None, help="Path to input video")
@click.option("--output", default="runs/visualize", help="Output directory")
@click.option("--name", default="vis", help="Output name prefix")
@click.option("--video-overlay", is_flag=True, help="Generate video overlay")
@click.option("--trajectories", is_flag=True, help="Generate trajectory plot")
@click.option("--heatmap", is_flag=True, help="Generate density heatmap")
@click.option("--all", "all_viz", is_flag=True, help="Generate all visualizations")
def visualize(results, video, output, name, video_overlay, trajectories, heatmap, all_viz):
    """Generate visualizations for tracking results."""
    from scripts.visualize import main as viz_main
    import sys
    
    argv = [
        "visualize.py",
        "--results", results,
        "--output", output,
        "--name", name,
    ]
    
    if video:
        argv.extend(["--video", video])
    if video_overlay:
        argv.append("--video-overlay")
    if trajectories:
        argv.append("--trajectories")
    if heatmap:
        argv.append("--heatmap")
    if all_viz:
        argv.append("--all")
    
    sys.argv = argv
    viz_main()


@cli.command()
@click.option("--input", required=True, help="Input video or image directory")
@click.option("--weights", required=True, help="Detector weights path")
@click.option("--gt", default=None, help="Ground truth file")
@click.option("--output", default="runs/ablation", help="Output directory")
@click.option("--name", default=None, help="Experiment name")
@click.option("--presets", multiple=True, help="Specific presets to run")
@click.option("--include-baselines", is_flag=True, help="Include SORT/ByteTrack")
@click.option("--quick", is_flag=True, help="Quick mode (key configs only)")
@click.option("--device", default="0", help="CUDA device")
@click.option("--max-frames", default=None, type=int, help="Max frames to process")
def ablation(input, weights, gt, output, name, presets, include_baselines, quick, device, max_frames):
    """Run ablation study for tracker components."""
    from scripts.ablation_study import main as ablation_main
    import sys
    
    argv = [
        "ablation_study.py",
        "--input", input,
        "--weights", weights,
        "--output", output,
        "--device", device,
    ]
    
    if gt:
        argv.extend(["--gt", gt])
    if name:
        argv.extend(["--name", name])
    if presets:
        argv.extend(["--presets"] + list(presets))
    if include_baselines:
        argv.append("--include-baselines")
    if quick:
        argv.append("--quick")
    if max_frames:
        argv.extend(["--max-frames", str(max_frames)])
    
    sys.argv = argv
    ablation_main()


@cli.command()
def info():
    """Display system information and configuration."""
    import torch
    
    click.echo("=" * 60)
    click.echo("Aerial MOT System Information")
    click.echo("=" * 60)
    
    # Python version
    click.echo(f"Python: {sys.version.split()[0]}")
    
    # PyTorch version
    click.echo(f"PyTorch: {torch.__version__}")
    
    # CUDA availability
    if torch.cuda.is_available():
        click.echo(f"CUDA: {torch.version.cuda}")
        click.echo(f"GPU: {torch.cuda.get_device_name(0)}")
        click.echo(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        click.echo("CUDA: Not available")
    
    # Available presets
    from configs.tracker import TRACKER_PRESETS
    from configs.detector import DETECTOR_PRESETS
    from configs.ablation_presets import ABLATION_PRESETS
    
    click.echo("\nTracker Presets:")
    for name in TRACKER_PRESETS:
        click.echo(f"  - {name}")
    
    click.echo("\nDetector Presets:")
    for name in DETECTOR_PRESETS:
        click.echo(f"  - {name}")
    
    click.echo(f"\nAblation Configurations: {len(ABLATION_PRESETS)}")
    click.echo("=" * 60)


if __name__ == "__main__":
    cli()
