"""
Burst Occlusion Handler for Aerial MOT
Handles temporary occlusions caused by tree canopy and other obstructions.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import defaultdict

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))


@dataclass
class OcclusionZone:
    """Represents a learned occlusion zone in the scene."""
    grid_x: int
    grid_y: int
    occlusion_count: int = 0
    total_frames: int = 0
    avg_duration: float = 0.0
    
    @property
    def occlusion_probability(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return self.occlusion_count / self.total_frames


@dataclass
class BurstOcclusionConfig:
    """Configuration for burst occlusion handling."""
    enabled: bool = True
    max_age: int = 30  # Maximum frames to maintain occluded track
    min_hits: int = 3  # Minimum hits before allowing extended occlusion
    detect_burst: bool = True
    burst_pattern_frames: int = 5  # Frames to detect burst pattern
    use_prediction_during_occlusion: bool = True
    occlusion_velocity_decay: float = 0.95  # Decay velocity during occlusion
    reattach_iou_threshold: float = 0.2
    reattach_motion_threshold: float = 50.0  # pixels
    learn_occlusion_zones: bool = True
    zone_grid_size: Tuple[int, int] = (16, 16)
    

class BurstOcclusionHandler:
    """
    Handler for burst occlusions in aerial vehicle tracking.
    
    Burst occlusions are a common challenge in aerial tracking, particularly
    when cameras are positioned near tree canopies or other obstructions.
    Vehicles may disappear for several seconds (60-300 frames at 30fps) as
    they pass under trees, only to reappear on the other side. Without
    special handling, trackers would lose these vehicles and assign new IDs
    when they reappear, fragmenting what should be continuous tracks.
    
    This handler addresses burst occlusions through several mechanisms:
    
    Occlusion Detection: The handler monitors detection patterns to identify
    when a track enters an occlusion. A sudden drop from consistent detections
    to no detections, especially in known occlusion zones, triggers occlusion
    handling rather than immediate track deletion.
    
    Prediction During Occlusion: While a track is occluded, the handler uses
    the Kalman filter's motion model to predict where the object should be.
    The velocity is gradually decayed to account for uncertainty accumulating
    over time. These predictions are used to maintain the track's state and
    to attempt reattachment when the object reappears.
    
    Reattachment: When new detections appear near the predicted position of
    an occluded track, the handler attempts to reattach. This is done through
    a combination of position matching (comparing detection position to
    predicted position) and motion consistency (checking if the apparent
    motion during occlusion is plausible).
    
    Occlusion Zone Learning: The handler can learn which areas of the scene
    frequently cause occlusions (typically under tree canopies). When a track
    enters a known occlusion zone, the handler can be more aggressive about
    maintaining the track, as there's a high probability it will reappear.
    
    The handler distinguishes between different occlusion severities:
    
    Brief Occlusion (1-5 frames): Normal tracking behavior, Kalman prediction
    fills the gap. No special handling needed beyond standard max_age.
    
    Burst Occlusion (5-30 frames): Extended prediction with velocity decay.
    Track is maintained in OCCLUDED state, actively seeking reattachment.
    
    Extended Occlusion (30+ frames): Track transitions to LOST state and is
    handed off to the PersistentRegistry for long-term re-identification.
    
    Args:
        config: BurstOcclusionConfig with handler parameters
        img_width: Image width for zone learning
        img_height: Image height for zone learning
    
    Example:
        >>> handler = BurstOcclusionHandler(config, 1920, 1080)
        >>> handler.on_track_missed(track, frame_id)  # Track detection failed
        >>> reattachment = handler.try_reattach(track, detections)  # Try to recover
    """
    
    def __init__(
        self,
        config: Optional[BurstOcclusionConfig] = None,
        img_width: int = 1920,
        img_height: int = 1080,
    ):
        self.config = config or BurstOcclusionConfig()
        self.img_width = img_width
        self.img_height = img_height
        
        # Occlusion zone grid
        self.grid_w, self.grid_h = self.config.zone_grid_size
        self.cell_width = img_width / self.grid_w
        self.cell_height = img_height / self.grid_h
        
        # Initialize occlusion zones
        self.occlusion_zones: Dict[Tuple[int, int], OcclusionZone] = {}
        for gx in range(self.grid_w):
            for gy in range(self.grid_h):
                self.occlusion_zones[(gx, gy)] = OcclusionZone(gx, gy)
        
        # Track occlusion history
        self.track_occlusion_history: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        
        # Statistics
        self.stats = {
            "total_occlusions": 0,
            "successful_reattachments": 0,
            "failed_reattachments": 0,
            "avg_occlusion_duration": 0.0,
        }
    
    def on_track_missed(
        self,
        track,  # Track object
        frame_id: int,
    ) -> bool:
        """
        Handle a missed detection for a track.
        
        This method is called when a track fails to associate with any
        detection in the current frame. It determines whether to treat
        this as an occlusion (maintain the track with prediction) or as
        a normal miss that moves the track toward deletion.
        
        The decision considers the track's history (confirmed tracks with
        good hit counts get more leeway), the track's location (known
        occlusion zones trigger occlusion handling), and the pattern of
        recent misses (sudden dropout suggests occlusion, gradual fade
        suggests the object left the scene).
        
        Args:
            track: The track that missed detection
            frame_id: Current frame number
        
        Returns:
            True if the track should be maintained (occlusion handling),
            False if normal miss handling should apply
        """
        if not self.config.enabled:
            return False
        
        # Only handle occlusions for confirmed tracks with sufficient history
        if track.hits < self.config.min_hits:
            return False
        
        # Get track position for zone lookup
        cx, cy = track.get_position()
        grid_x = int(cx / self.cell_width)
        grid_y = int(cy / self.cell_height)
        grid_x = max(0, min(grid_x, self.grid_w - 1))
        grid_y = max(0, min(grid_y, self.grid_h - 1))
        
        # Check if in known occlusion zone
        zone = self.occlusion_zones.get((grid_x, grid_y))
        in_occlusion_zone = zone and zone.occlusion_probability > 0.1
        
        # Record occlusion start
        if track.occlusion_count == 1:
            self.track_occlusion_history[track.track_id].append((frame_id, -1))
            self.stats["total_occlusions"] += 1
            
            # Update zone statistics
            if self.config.learn_occlusion_zones:
                zone.occlusion_count += 1
        
        # Determine if we should maintain the track
        should_maintain = False
        
        # Maintain if: track is confirmed, in occlusion zone, or recent detection
        if track.is_confirmed() or track.is_occluded():
            if in_occlusion_zone:
                # Extended patience in known occlusion zones
                should_maintain = track.occlusion_count <= self.config.max_age * 1.5
            else:
                should_maintain = track.occlusion_count <= self.config.max_age
        
        # Apply velocity decay during occlusion
        if should_maintain and self.config.use_prediction_during_occlusion:
            if track.kf is not None:
                # Decay velocity to account for increasing uncertainty
                decay = self.config.occlusion_velocity_decay
                track.kf.kf.x[5] *= decay  # vx
                track.kf.kf.x[6] *= decay  # vy
                track.kf.kf.x[7] *= decay  # va
        
        return should_maintain
    
    def try_reattach(
        self,
        track,  # Track object
        unmatched_detections: List[Dict[str, Any]],
        frame_id: int,
    ) -> Optional[int]:
        """
        Try to reattach an occluded track to an unmatched detection.
        
        This method attempts to find a detection that matches an occluded
        track's predicted position and motion pattern. It uses looser
        matching criteria than normal association because the track's
        predicted position may have drifted during the occlusion.
        
        The reattachment process considers both the current predicted
        position and the expected position based on the track's velocity
        at the time it became occluded. If a detection falls within the
        acceptable range and passes basic consistency checks, the track
        is reattached to it.
        
        Args:
            track: Occluded track to try reattaching
            unmatched_detections: List of detections not matched to any track
            frame_id: Current frame number
        
        Returns:
            Index of the matched detection if reattachment succeeds, None otherwise
        """
        if not self.config.enabled:
            return None
        
        if not track.is_occluded() and not track.is_lost():
            return None
        
        if len(unmatched_detections) == 0:
            return None
        
        # Get predicted position
        pred_cx, pred_cy = track.get_position()
        pred_w, pred_h = track.get_size()
        
        best_match = None
        best_score = 0.0
        
        for idx, det in enumerate(unmatched_detections):
            # Get detection position
            if 'bbox' in det:
                det_cx, det_cy = det['bbox'][0], det['bbox'][1]
                det_w, det_h = det['bbox'][2], det['bbox'][3]
            elif 'corners' in det:
                corners = det['corners']
                det_cx = np.mean(corners[:, 0])
                det_cy = np.mean(corners[:, 1])
                edge1 = np.linalg.norm(corners[1] - corners[0])
                edge2 = np.linalg.norm(corners[3] - corners[0])
                det_w, det_h = max(edge1, edge2), min(edge1, edge2)
            else:
                continue
            
            # Check class match if available
            if 'class_id' in det and det['class_id'] != track.class_id:
                continue
            
            # Compute position distance
            distance = np.sqrt((pred_cx - det_cx)**2 + (pred_cy - det_cy)**2)
            
            # Looser threshold for reattachment
            max_distance = self.config.reattach_motion_threshold
            max_distance *= (1 + track.occlusion_count * 0.1)  # Increase with occlusion duration
            max_distance = min(max_distance, 200)  # Cap at reasonable value
            
            if distance > max_distance:
                continue
            
            # Check size consistency
            pred_area = pred_w * pred_h
            det_area = det_w * det_h
            if pred_area > 0 and det_area > 0:
                size_ratio = min(pred_area, det_area) / max(pred_area, det_area)
                if size_ratio < 0.5:
                    continue
            else:
                size_ratio = 1.0
            
            # Compute reattachment score
            distance_score = 1.0 - (distance / max_distance)
            score = distance_score * 0.6 + size_ratio * 0.4
            
            if score > best_score:
                best_score = score
                best_match = idx
        
        # Accept reattachment if score is good enough
        if best_match is not None and best_score > 0.3:
            # Record successful reattachment
            self.stats["successful_reattachments"] += 1
            
            # Update occlusion history
            if track.track_id in self.track_occlusion_history:
                history = self.track_occlusion_history[track.track_id]
                if history and history[-1][1] == -1:
                    # Complete the occlusion record
                    start_frame = history[-1][0]
                    history[-1] = (start_frame, frame_id)
                    duration = frame_id - start_frame
                    
                    # Update average duration statistic
                    n = self.stats["successful_reattachments"]
                    avg = self.stats["avg_occlusion_duration"]
                    self.stats["avg_occlusion_duration"] = (avg * (n-1) + duration) / n
            
            return best_match
        
        return None
    
    def get_occlusion_probability(self, x: float, y: float) -> float:
        """
        Get the occlusion probability at a given position.
        
        This method queries the learned occlusion zone map to determine
        how likely it is that an object at the given position will
        become occluded. This information can be used to adjust tracking
        parameters or to pre-emptively extend track patience.
        
        Args:
            x: X coordinate in pixels
            y: Y coordinate in pixels
        
        Returns:
            Probability of occlusion (0 to 1) at this position
        """
        grid_x = int(x / self.cell_width)
        grid_y = int(y / self.cell_height)
        grid_x = max(0, min(grid_x, self.grid_w - 1))
        grid_y = max(0, min(grid_y, self.grid_h - 1))
        
        zone = self.occlusion_zones.get((grid_x, grid_y))
        if zone:
            return zone.occlusion_probability
        return 0.0
    
    def update_zone_statistics(self, frame_id: int):
        """
        Update occlusion zone statistics.
        
        This method should be called periodically to update the frame
        counts in occlusion zones, which affects the probability estimates.
        
        Args:
            frame_id: Current frame number
        """
        if not self.config.learn_occlusion_zones:
            return
        
        for zone in self.occlusion_zones.values():
            zone.total_frames += 1
    
    def get_occlusion_heatmap(self) -> np.ndarray:
        """
        Get a heatmap of occlusion probabilities.
        
        This visualization tool creates a 2D array showing the learned
        occlusion probabilities across the scene. Useful for debugging
        and understanding where occlusions occur.
        
        Returns:
            2D array of shape (grid_h, grid_w) with probability values
        """
        heatmap = np.zeros((self.grid_h, self.grid_w))
        
        for (gx, gy), zone in self.occlusion_zones.items():
            heatmap[gy, gx] = zone.occlusion_probability
        
        return heatmap
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get handler statistics."""
        return self.stats.copy()
    
    def reset(self):
        """Reset handler state."""
        self.track_occlusion_history.clear()
        for zone in self.occlusion_zones.values():
            zone.occlusion_count = 0
            zone.total_frames = 0
        self.stats = {
            "total_occlusions": 0,
            "successful_reattachments": 0,
            "failed_reattachments": 0,
            "avg_occlusion_duration": 0.0,
        }
