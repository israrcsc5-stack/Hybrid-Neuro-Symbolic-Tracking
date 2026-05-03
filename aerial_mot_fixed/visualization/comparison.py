"""
Comparison Visualization for Aerial MOT
Creates side-by-side comparison videos and metrics charts.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.io_utils import TrackResult
from .video_overlay import draw_tracks_on_frame


def create_comparison_video(
    input_video: Union[str, Path],
    output_path: Union[str, Path],
    results_dict: Dict[str, Dict[int, List[TrackResult]]],
    class_names: Optional[List[str]] = None,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    layout: str = "horizontal",
    show_progress: bool = True,
):
    """
    Create a comparison video showing multiple tracker outputs side by side.
    
    This function generates a video that displays the outputs of multiple
    trackers simultaneously, making it easy to visually compare their
    performance. This is particularly useful for ablation studies where
    you want to see how different configurations affect tracking behavior.
    
    Args:
        input_video: Path to input video
        output_path: Path for output comparison video
        results_dict: Dict mapping tracker_name to {frame_id: [TrackResult]}
        class_names: List of class names
        start_frame: First frame to process
        end_frame: Last frame to process
        layout: "horizontal" or "vertical" or "grid"
        show_progress: Whether to print progress
    """
    input_video = Path(input_video)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {input_video}")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if end_frame is None:
        end_frame = total_frames
    
    tracker_names = list(results_dict.keys())
    n_trackers = len(tracker_names)
    
    if layout == "horizontal":
        out_width = width * n_trackers
        out_height = height
        grid = (1, n_trackers)
    elif layout == "vertical":
        out_width = width
        out_height = height * n_trackers
        grid = (n_trackers, 1)
    else:
        cols = int(np.ceil(np.sqrt(n_trackers)))
        rows = int(np.ceil(n_trackers / cols))
        out_width = width * cols
        out_height = height * rows
        grid = (rows, cols)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_width, out_height))
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    for frame_id in range(start_frame, end_frame):
        ret, frame = cap.read()
        if not ret:
            break
        
        panels = []
        for tracker_name in tracker_names:
            frame_results = results_dict[tracker_name].get(frame_id, [])
            vis_frame = draw_tracks_on_frame(
                frame.copy(), frame_results, class_names=class_names
            )
            
            cv2.putText(
                vis_frame, tracker_name, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2
            )
            panels.append(vis_frame)
        
        if layout == "horizontal":
            combined = np.hstack(panels)
        elif layout == "vertical":
            combined = np.vstack(panels)
        else:
            rows_list = []
            idx = 0
            for r in range(grid[0]):
                row_panels = []
                for c in range(grid[1]):
                    if idx < len(panels):
                        row_panels.append(panels[idx])
                    else:
                        row_panels.append(np.zeros_like(panels[0]))
                    idx += 1
                rows_list.append(np.hstack(row_panels))
            combined = np.vstack(rows_list)
        
        writer.write(combined)
        
        if show_progress and frame_id % 100 == 0:
            progress = (frame_id - start_frame) / (end_frame - start_frame) * 100
            print(f"Comparison video: {progress:.1f}%")
    
    cap.release()
    writer.release()
    
    if show_progress:
        print(f"Comparison video saved to: {output_path}")


def create_metrics_comparison(
    metrics_dict: Dict[str, Dict[str, float]],
    output_path: Optional[Union[str, Path]] = None,
    title: str = "Tracker Comparison",
    metrics_to_plot: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Create a bar chart comparing metrics across different trackers.
    
    This visualization makes it easy to compare performance metrics
    across different tracker configurations or ablation settings.
    
    Args:
        metrics_dict: Dict mapping tracker_name to {metric_name: value}
        output_path: Optional path to save the figure
        title: Figure title
        metrics_to_plot: List of metric names to include
    
    Returns:
        Matplotlib Figure object
    """
    if metrics_to_plot is None:
        metrics_to_plot = ['mota', 'idf1', 'num_switches']
    
    tracker_names = list(metrics_dict.keys())
    n_metrics = len(metrics_to_plot)
    n_trackers = len(tracker_names)
    
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6))
    if n_metrics == 1:
        axes = [axes]
    
    x = np.arange(n_trackers)
    
    for ax, metric in zip(axes, metrics_to_plot):
        values = [metrics_dict[name].get(metric, 0) for name in tracker_names]
        
        bars = ax.bar(x, values, color=plt.cm.tab10(np.arange(n_trackers)))
        
        ax.set_xlabel('Tracker')
        ax.set_ylabel(metric.upper())
        ax.set_title(metric.upper())
        ax.set_xticks(x)
        ax.set_xticklabels(tracker_names, rotation=45, ha='right')
        
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(
                f'{val:.1f}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom', fontsize=9
            )
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig


def create_ablation_heatmap(
    ablation_results: Dict[str, Dict[str, float]],
    output_path: Optional[Union[str, Path]] = None,
    title: str = "Ablation Study Results",
) -> plt.Figure:
    """
    Create a heatmap showing ablation study results.
    
    Visualizes how different component combinations affect metrics,
    making it easy to identify which components contribute most to
    tracking performance.
    
    Args:
        ablation_results: Dict mapping config_name to metrics dict
        output_path: Optional path to save the figure
        title: Figure title
    
    Returns:
        Matplotlib Figure object
    """
    config_names = list(ablation_results.keys())
    
    if not config_names:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha='center', va='center')
        return fig
    
    metric_names = ['mota', 'idf1', 'num_switches', 'fragmentation_indicator']
    available_metrics = [m for m in metric_names if m in ablation_results[config_names[0]]]
    
    data = np.zeros((len(config_names), len(available_metrics)))
    
    for i, config in enumerate(config_names):
        for j, metric in enumerate(available_metrics):
            data[i, j] = ablation_results[config].get(metric, 0)
    
    for j in range(data.shape[1]):
        col = data[:, j]
        if col.max() != col.min():
            data[:, j] = (col - col.min()) / (col.max() - col.min())
    
    fig, ax = plt.subplots(figsize=(10, max(6, len(config_names) * 0.4)))
    
    im = ax.imshow(data, cmap='RdYlGn', aspect='auto')
    
    ax.set_xticks(np.arange(len(available_metrics)))
    ax.set_yticks(np.arange(len(config_names)))
    ax.set_xticklabels(available_metrics)
    ax.set_yticklabels(config_names)
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    for i in range(len(config_names)):
        for j in range(len(available_metrics)):
            original_val = ablation_results[config_names[i]].get(available_metrics[j], 0)
            ax.text(j, i, f'{original_val:.1f}', ha='center', va='center', color='black', fontsize=8)
    
    ax.set_title(title)
    fig.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig


def create_ablation_table(
    ablation_results: Dict[str, Dict[str, Any]],
    output_path: Optional[Union[str, Path]] = None,
    format: str = "markdown",
) -> str:
    """
    Create a table showing ablation study results.
    
    Generates a formatted table suitable for papers or reports showing
    how different configurations perform on various metrics.
    
    Args:
        ablation_results: Dict mapping config_name to metrics dict
        output_path: Optional path to save the table
        format: Output format ("markdown", "latex", or "csv")
    
    Returns:
        Formatted table string
    """
    if not ablation_results:
        return "No results available"
    
    config_names = list(ablation_results.keys())
    
    # Determine available metrics
    metric_keys = ['mota', 'idf1', 'motp', 'num_switches', 'num_fragmentations', 'mt', 'ml', 'fp', 'fn']
    available_metrics = []
    for m in metric_keys:
        if any(m in ablation_results[c] for c in config_names):
            available_metrics.append(m)
    
    # If no standard metrics, use proxy metrics
    if not available_metrics:
        proxy_keys = ['avg_track_lifetime', 'id_stability', 'fragmentation_indicator', 'spatial_consistency']
        for m in proxy_keys:
            if any(m in ablation_results[c] for c in config_names):
                available_metrics.append(m)
    
    if not available_metrics:
        # Use whatever metrics are available
        available_metrics = list(ablation_results[config_names[0]].keys())[:5]
    
    # Build table
    if format == "markdown":
        header = "| Configuration | " + " | ".join(available_metrics) + " |"
        separator = "|" + "|".join(["---"] * (len(available_metrics) + 1)) + "|"
        rows = [header, separator]
        
        for config in config_names:
            values = []
            for metric in available_metrics:
                val = ablation_results[config].get(metric, "-")
                if isinstance(val, float):
                    values.append(f"{val:.2f}")
                else:
                    values.append(str(val))
            rows.append(f"| {config} | " + " | ".join(values) + " |")
        
        table = "\n".join(rows)
    
    elif format == "latex":
        header = " & ".join(["Configuration"] + available_metrics) + " \\\\"
        rows = ["\\begin{tabular}{l" + "c" * len(available_metrics) + "}", "\\hline", header, "\\hline"]
        
        for config in config_names:
            values = [config]
            for metric in available_metrics:
                val = ablation_results[config].get(metric, "-")
                if isinstance(val, float):
                    values.append(f"{val:.2f}")
                else:
                    values.append(str(val))
            rows.append(" & ".join(values) + " \\\\")
        
        rows.extend(["\\hline", "\\end{tabular}"])
        table = "\n".join(rows)
    
    elif format == "csv":
        rows = [",".join(["Configuration"] + available_metrics)]
        for config in config_names:
            values = [config]
            for metric in available_metrics:
                val = ablation_results[config].get(metric, "")
                if isinstance(val, float):
                    values.append(f"{val:.4f}")
                else:
                    values.append(str(val))
            rows.append(",".join(values))
        table = "\n".join(rows)
    
    else:
        raise ValueError(f"Unknown format: {format}")
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write(table)
    
    return table
