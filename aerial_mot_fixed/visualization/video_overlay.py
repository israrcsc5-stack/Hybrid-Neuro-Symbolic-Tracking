"""
Video Overlay Visualization for Aerial MOT
Draws tracking results on video frames.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.io_utils import TrackResult


# Color palette for different classes (BGR format for OpenCV)
CLASS_COLORS = {
    0: (255, 100, 100),   # bike - light blue
    1: (0, 165, 255),     # bus - orange
    2: (0, 255, 0),       # car - green
    3: (255, 255, 0),     # other_vehicle - cyan
    4: (0, 255, 255),     # taxi - yellow
    5: (0, 0, 255),       # truck - red
}

# Color palette for track IDs (for ID-based coloring)
ID_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
    (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
    (255, 128, 0), (255, 0, 128), (128, 255, 0), (0, 255, 128),
]


def get_color_for_track(track_id: int, class_id: int, color_by: str = "class") -> Tuple[int, int, int]:
    """Get color for a track based on class or ID."""
    if color_by == "class":
        return CLASS_COLORS.get(class_id, (255, 255, 255))
    else:  # color by ID
        return ID_COLORS[track_id % len(ID_COLORS)]


def draw_tracks_on_frame(
    frame: np.ndarray,
    tracks: List[Union[TrackResult, Dict]],
    class_names: Optional[List[str]] = None,
    color_by: str = "class",
    show_id: bool = True,
    show_class: bool = True,
    show_confidence: bool = False,
    line_thickness: int = 2,
    font_scale: float = 0.6,
    draw_corners: bool = True,
) -> np.ndarray:
    """
    Draw tracking results on a video frame.
    
    This function visualizes tracking results by drawing bounding boxes, track IDs,
    and optional class labels on the input frame. It supports both axis-aligned
    and oriented bounding boxes, making it suitable for aerial vehicle tracking
    where vehicles appear at various orientations.
    
    The visualization includes color coding based on either class or track ID,
    helping to visually distinguish between different objects or track identities.
    This is particularly useful for debugging tracking behavior and for creating
    demonstration videos showing tracking results.
    
    Args:
        frame: Input frame as numpy array (H, W, 3) in BGR format
        tracks: List of TrackResult or dict objects containing track info
        class_names: Optional list of class names for display
        color_by: Color scheme ("class" or "id")
        show_id: Whether to display track ID
        show_class: Whether to display class name
        show_confidence: Whether to display confidence score
        line_thickness: Thickness of bounding box lines
        font_scale: Scale factor for text
        draw_corners: Whether to draw OBB corners (vs axis-aligned box)
    
    Returns:
        Frame with tracking visualization drawn on it
    """
    if class_names is None:
        class_names = ["bike", "bus", "car", "other_vehicle", "taxi", "truck"]
    
    # Make a copy to avoid modifying the original frame
    vis_frame = frame.copy()
    
    for track in tracks:
        # Handle both TrackResult objects and dictionaries
        if isinstance(track, TrackResult):
            track_id = track.track_id
            class_id = track.class_id
            confidence = track.confidence
            bbox = track.bbox
            corners = track.corners
        else:
            track_id = track.get('track_id', 0)
            class_id = track.get('class_id', 0)
            confidence = track.get('confidence', 1.0)
            bbox = track.get('bbox', (0, 0, 0, 0))
            corners = track.get('corners', None)
        
        color = get_color_for_track(track_id, class_id, color_by)
        
        # Draw bounding box
        if draw_corners and corners is not None:
            # Draw oriented bounding box using corner points
            pts = np.array(corners, dtype=np.int32)
            cv2.polylines(vis_frame, [pts], True, color, line_thickness)
        else:
            # Draw axis-aligned bounding box
            x, y, w, h = bbox[:4]
            x1, y1 = int(x), int(y)
            x2, y2 = int(x + w), int(y + h)
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, line_thickness)
        
        # Prepare label text
        label_parts = []
        if show_id:
            label_parts.append(f"ID:{track_id}")
        if show_class and class_id < len(class_names):
            label_parts.append(class_names[class_id])
        if show_confidence:
            label_parts.append(f"{confidence:.2f}")
        
        if label_parts:
            label = " ".join(label_parts)
            
            # Position label above the box
            if corners is not None:
                label_x = int(np.min(corners[:, 0]))
                label_y = int(np.min(corners[:, 1])) - 5
            else:
                label_x = int(bbox[0])
                label_y = int(bbox[1]) - 5
            
            # Draw label background
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )
            cv2.rectangle(
                vis_frame,
                (label_x, label_y - text_h - 5),
                (label_x + text_w, label_y),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                vis_frame,
                label,
                (label_x, label_y - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )
    
    return vis_frame


class VideoOverlay:
    """
    Video overlay generator for tracking visualization.
    
    This class processes a video file or frame sequence, overlays tracking
    results, and outputs a visualization video. It handles all aspects of
    video I/O and provides progress tracking for long videos.
    
    The output video shows tracking boxes, IDs, and optional trajectory
    trails that help visualize the motion of tracked objects over time.
    This is essential for qualitative evaluation and demonstration of
    tracking performance.
    """
    
    def __init__(
        self,
        class_names: Optional[List[str]] = None,
        color_by: str = "class",
        show_id: bool = True,
        show_class: bool = True,
        show_confidence: bool = False,
        draw_trajectory: bool = True,
        trajectory_length: int = 30,
        output_fps: Optional[float] = None,
    ):
        """
        Initialize the video overlay generator.
        
        Args:
            class_names: List of class names
            color_by: Color scheme ("class" or "id")
            show_id: Show track IDs
            show_class: Show class names
            show_confidence: Show confidence scores
            draw_trajectory: Draw trajectory trails
            trajectory_length: Number of past positions to draw
            output_fps: Output video FPS (uses input FPS if None)
        """
        self.class_names = class_names or [
            "bike", "bus", "car", "other_vehicle", "taxi", "truck"
        ]
        self.color_by = color_by
        self.show_id = show_id
        self.show_class = show_class
        self.show_confidence = show_confidence
        self.draw_trajectory = draw_trajectory
        self.trajectory_length = trajectory_length
        self.output_fps = output_fps
        
        # Store trajectory history for each track
        self.trajectories: Dict[int, List[Tuple[float, float]]] = {}
    
    def process_video(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        results_by_frame: Dict[int, List[TrackResult]],
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        show_progress: bool = True,
    ):
        """
        Process a video file and generate overlay visualization.
        
        This method reads the input video, overlays tracking results on each
        frame, and writes the result to an output video file. Progress is
        optionally displayed during processing.
        
        Args:
            input_path: Path to input video
            output_path: Path for output video
            results_by_frame: Dict mapping frame_id to list of TrackResult
            start_frame: First frame to process
            end_frame: Last frame to process (None for all)
            show_progress: Whether to print progress updates
        """
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Open input video
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {input_path}")
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        input_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        fps = self.output_fps or input_fps
        
        if end_frame is None:
            end_frame = total_frames
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        # Reset trajectories
        self.trajectories = {}
        
        # Process frames
        frame_id = 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        for frame_id in range(start_frame, end_frame):
            ret, frame = cap.read()
            if not ret:
                break
            
            # Get results for this frame
            frame_results = results_by_frame.get(frame_id, [])
            
            # Update trajectories
            self._update_trajectories(frame_results)
            
            # Draw overlay
            vis_frame = self._draw_frame(frame, frame_results)
            
            writer.write(vis_frame)
            
            if show_progress and frame_id % 100 == 0:
                progress = (frame_id - start_frame) / (end_frame - start_frame) * 100
                print(f"Processing: {progress:.1f}% ({frame_id}/{end_frame})")
        
        cap.release()
        writer.release()
        
        if show_progress:
            print(f"Video saved to: {output_path}")
    
    def _update_trajectories(self, results: List[TrackResult]):
        """Update trajectory history with current frame positions."""
        current_ids = set()
        
        for result in results:
            track_id = result.track_id
            current_ids.add(track_id)
            
            # Get center position
            if result.corners is not None:
                cx = np.mean(result.corners[:, 0])
                cy = np.mean(result.corners[:, 1])
            else:
                cx = result.bbox[0] + result.bbox[2] / 2
                cy = result.bbox[1] + result.bbox[3] / 2
            
            if track_id not in self.trajectories:
                self.trajectories[track_id] = []
            
            self.trajectories[track_id].append((cx, cy))
            
            # Limit trajectory length
            if len(self.trajectories[track_id]) > self.trajectory_length:
                self.trajectories[track_id] = self.trajectories[track_id][-self.trajectory_length:]
        
        # Clean up old trajectories
        old_ids = set(self.trajectories.keys()) - current_ids
        for track_id in old_ids:
            if track_id in self.trajectories:
                # Keep trajectory for a while after track disappears
                if len(self.trajectories[track_id]) > 0:
                    self.trajectories[track_id] = self.trajectories[track_id][:-1]
                if len(self.trajectories[track_id]) == 0:
                    del self.trajectories[track_id]
    
    def _draw_frame(self, frame: np.ndarray, results: List[TrackResult]) -> np.ndarray:
        """Draw all overlays on a single frame."""
        vis_frame = frame.copy()
        
        # Draw trajectories first (behind boxes)
        if self.draw_trajectory:
            for track_id, positions in self.trajectories.items():
                if len(positions) < 2:
                    continue
                
                # Find class for coloring
                class_id = 0
                for r in results:
                    if r.track_id == track_id:
                        class_id = r.class_id
                        break
                
                color = get_color_for_track(track_id, class_id, self.color_by)
                
                # Draw trajectory line
                pts = np.array(positions, dtype=np.int32)
                for i in range(1, len(pts)):
                    # Fade older points
                    alpha = i / len(pts)
                    thickness = max(1, int(3 * alpha))
                    cv2.line(vis_frame, tuple(pts[i-1]), tuple(pts[i]), color, thickness)
        
        # Draw boxes and labels
        vis_frame = draw_tracks_on_frame(
            vis_frame,
            results,
            class_names=self.class_names,
            color_by=self.color_by,
            show_id=self.show_id,
            show_class=self.show_class,
            show_confidence=self.show_confidence,
        )
        
        return vis_frame
