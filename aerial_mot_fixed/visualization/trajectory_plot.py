"""
Trajectory Visualization for Aerial MOT
Creates trajectory plots and heatmaps for track analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union
from collections import defaultdict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.io_utils import TrackResult


class TrajectoryVisualizer:
    """
    Visualizer for track trajectories and motion analysis.
    
    This class creates various visualizations of tracking results including
    trajectory plots showing the paths of tracked objects, heatmaps of
    object density, and motion pattern analysis. These visualizations are
    valuable for understanding tracking behavior and identifying potential
    issues like ID switches or fragmentation.
    """
    
    def __init__(
        self,
        img_size: Tuple[int, int] = (1920, 1080),
        class_names: Optional[List[str]] = None,
    ):
        self.img_size = img_size
        self.class_names = class_names or [
            "bike", "bus", "car", "other_vehicle", "taxi", "truck"
        ]
        
        self.class_colors = plt.cm.tab10(np.linspace(0, 1, len(self.class_names)))
    
    def plot_trajectories(
        self,
        results: List[TrackResult],
        background_img: Optional[np.ndarray] = None,
        color_by: str = "id",
        output_path: Optional[Union[str, Path]] = None,
        title: str = "Track Trajectories",
        figsize: Tuple[int, int] = (16, 9),
    ) -> plt.Figure:
        """
        Plot all track trajectories on a single figure.
        
        Creates a visualization showing the paths of all tracked objects
        overlaid on an optional background image. This provides an overview
        of traffic flow patterns and can reveal issues like fragmented tracks.
        
        Args:
            results: List of TrackResult containing all tracking data
            background_img: Optional background image (first frame)
            color_by: Color trajectories by "id" or "class"
            output_path: Optional path to save the figure
            title: Figure title
            figsize: Figure size in inches
        
        Returns:
            Matplotlib Figure object
        """
        tracks_by_id = self._organize_by_track(results)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        if background_img is not None:
            ax.imshow(background_img[:, :, ::-1])
        else:
            ax.set_xlim(0, self.img_size[0])
            ax.set_ylim(self.img_size[1], 0)
        
        cmap = plt.cm.tab20
        
        for track_id, track_data in tracks_by_id.items():
            positions = np.array(track_data['positions'])
            
            if len(positions) < 2:
                continue
            
            if color_by == "class":
                class_id = track_data['class_id']
                color = self.class_colors[class_id % len(self.class_colors)]
            else:
                color = cmap(track_id % 20)
            
            ax.plot(
                positions[:, 0],
                positions[:, 1],
                color=color,
                linewidth=1.5,
                alpha=0.7,
            )
            
            ax.scatter(positions[0, 0], positions[0, 1], color=color, s=30, marker='o')
            ax.scatter(positions[-1, 0], positions[-1, 1], color=color, s=30, marker='s')
        
        ax.set_title(title, fontsize=14)
        ax.set_xlabel('X Position (pixels)')
        ax.set_ylabel('Y Position (pixels)')
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_trajectory_heatmap(
        self,
        results: List[TrackResult],
        grid_size: Tuple[int, int] = (48, 27),
        output_path: Optional[Union[str, Path]] = None,
        title: str = "Track Density Heatmap",
    ) -> plt.Figure:
        """
        Create a heatmap showing track density across the image.
        
        This visualization shows where tracked objects spend most of their time,
        which can reveal traffic patterns, common paths, and potential occlusion
        zones where tracks are frequently lost.
        
        Args:
            results: List of TrackResult
            grid_size: Resolution of the heatmap grid
            output_path: Optional path to save the figure
            title: Figure title
        
        Returns:
            Matplotlib Figure object
        """
        # FIXED: heatmap shape should be (rows, cols) = (grid_size[1], grid_size[0])
        # grid_size is (cols, rows) but numpy array is indexed [row, col]
        heatmap = np.zeros((grid_size[1], grid_size[0]))
        
        cell_w = self.img_size[0] / grid_size[0]  # width / cols
        cell_h = self.img_size[1] / grid_size[1]  # height / rows
        
        for result in results:
            if result.corners is not None:
                cx = np.mean(result.corners[:, 0])
                cy = np.mean(result.corners[:, 1])
            else:
                cx = result.bbox[0] + result.bbox[2] / 2
                cy = result.bbox[1] + result.bbox[3] / 2
            
            # FIXED: Properly clamp indices to valid range
            grid_x = max(0, min(int(cx / cell_w), grid_size[0] - 1))
            grid_y = max(0, min(int(cy / cell_h), grid_size[1] - 1))
            
            # FIXED: Ensure indices are within bounds (grid_size is [cols, rows])
            if 0 <= grid_x < grid_size[0] and 0 <= grid_y < grid_size[1]:
                heatmap[grid_y, grid_x] += 1
        
        fig, ax = plt.subplots(figsize=(16, 9))
        
        im = ax.imshow(heatmap, cmap='hot', interpolation='nearest', aspect='auto')
        plt.colorbar(im, ax=ax, label='Track Count')
        
        ax.set_title(title, fontsize=14)
        ax.set_xlabel('X Grid')
        ax.set_ylabel('Y Grid')
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_track_lifetimes(
        self,
        results: List[TrackResult],
        output_path: Optional[Union[str, Path]] = None,
        title: str = "Track Lifetime Distribution",
    ) -> plt.Figure:
        """
        Plot histogram of track lifetimes.
        
        This visualization shows the distribution of how long tracks persist,
        which can reveal fragmentation issues (many short tracks) or occlusion
        handling problems (tracks dying prematurely).
        
        Args:
            results: List of TrackResult
            output_path: Optional path to save the figure
            title: Figure title
        
        Returns:
            Matplotlib Figure object
        """
        tracks_by_id = self._organize_by_track(results)
        
        lifetimes = []
        for track_id, track_data in tracks_by_id.items():
            frames = track_data['frames']
            lifetime = max(frames) - min(frames) + 1
            lifetimes.append(lifetime)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].hist(lifetimes, bins=50, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Track Lifetime (frames)')
        axes[0].set_ylabel('Count')
        axes[0].set_title('Lifetime Distribution')
        axes[0].axvline(np.median(lifetimes), color='r', linestyle='--', label=f'Median: {np.median(lifetimes):.0f}')
        axes[0].legend()
        
        sorted_lifetimes = sorted(lifetimes, reverse=True)
        axes[1].bar(range(len(sorted_lifetimes[:50])), sorted_lifetimes[:50], alpha=0.7)
        axes[1].set_xlabel('Track Rank')
        axes[1].set_ylabel('Lifetime (frames)')
        axes[1].set_title('Top 50 Longest Tracks')
        
        fig.suptitle(title, fontsize=14)
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_id_stability(
        self,
        results: List[TrackResult],
        output_path: Optional[Union[str, Path]] = None,
        title: str = "ID Stability Over Time",
    ) -> plt.Figure:
        """
        Plot track count over time to visualize ID stability.
        
        This visualization shows how the number of active tracks changes over
        time, which can reveal issues like track explosion (many spurious tracks)
        or excessive fragmentation (frequent track creation/deletion).
        
        Args:
            results: List of TrackResult
            output_path: Optional path to save the figure
            title: Figure title
        
        Returns:
            Matplotlib Figure object
        """
        tracks_by_frame = defaultdict(set)
        
        for result in results:
            tracks_by_frame[result.frame_id].add(result.track_id)
        
        frames = sorted(tracks_by_frame.keys())
        track_counts = [len(tracks_by_frame[f]) for f in frames]
        
        cumulative_ids = set()
        cumulative_counts = []
        new_track_counts = []
        
        for frame in frames:
            new_tracks = tracks_by_frame[frame] - cumulative_ids
            new_track_counts.append(len(new_tracks))
            cumulative_ids.update(tracks_by_frame[frame])
            cumulative_counts.append(len(cumulative_ids))
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        
        axes[0].plot(frames, track_counts, linewidth=1)
        axes[0].fill_between(frames, track_counts, alpha=0.3)
        axes[0].set_ylabel('Active Tracks')
        axes[0].set_title('Active Tracks per Frame')
        
        axes[1].plot(frames, cumulative_counts, linewidth=1, label='Cumulative IDs')
        axes[1].bar(frames, new_track_counts, alpha=0.5, label='New Tracks', width=1.0)
        axes[1].set_xlabel('Frame')
        axes[1].set_ylabel('Count')
        axes[1].set_title('Track Creation Over Time')
        axes[1].legend()
        
        fig.suptitle(title, fontsize=14)
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def _organize_by_track(self, results: List[TrackResult]) -> Dict[int, Dict[str, Any]]:
        """Organize results by track ID."""
        tracks = {}
        
        for result in results:
            track_id = result.track_id
            
            if track_id not in tracks:
                tracks[track_id] = {
                    'positions': [],
                    'frames': [],
                    'class_id': result.class_id,
                }
            
            if result.corners is not None:
                cx = np.mean(result.corners[:, 0])
                cy = np.mean(result.corners[:, 1])
            else:
                cx = result.bbox[0] + result.bbox[2] / 2
                cy = result.bbox[1] + result.bbox[3] / 2
            
            tracks[track_id]['positions'].append((cx, cy))
            tracks[track_id]['frames'].append(result.frame_id)
        
        return tracks
