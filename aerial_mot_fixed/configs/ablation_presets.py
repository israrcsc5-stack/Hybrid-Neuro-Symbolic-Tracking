"""
Ablation Presets for Aerial MOT
Combines detector and tracker configurations for systematic ablation studies.
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional
import copy

from .detector import DetectorConfig, DETECTOR_PRESETS
from .tracker import TrackerConfig, TRACKER_PRESETS


@dataclass
class AblationPreset:
    """A complete configuration preset for ablation study."""
    
    name: str
    description: str
    detector: DetectorConfig
    tracker: TrackerConfig
    
    # Ablation group (for organizing results)
    group: str = "default"
    
    # Expected relative performance (for sanity checking)
    expected_relative_mota: Optional[float] = None  # 1.0 = baseline
    expected_relative_fps: Optional[float] = None


# Define all ablation presets
ABLATION_PRESETS: Dict[str, AblationPreset] = {
    # ==================== BASELINE PRESETS ====================
    
    "baseline_full": AblationPreset(
        name="Baseline (All Off)",
        description="Vanilla YOLOv8-OBB + IoU-Hungarian tracker. No novelty.",
        detector=DETECTOR_PRESETS["baseline"],
        tracker=TRACKER_PRESETS["baseline"],
        group="baseline",
        expected_relative_mota=1.0,
        expected_relative_fps=1.0,
    ),
    
    # ==================== DETECTOR-ONLY ABLATIONS ====================
    
    "detector_attention_only": AblationPreset(
        name="Detector: +Attention Only",
        description="Add CBAM attention module to detector, baseline tracker.",
        detector=DetectorConfig(
            model_name="yolov8s-obb",
            enable_attention=True,
            enable_multiscale=False,
            enable_small_object=False,
            enable_bifpn=False,
        ),
        tracker=TRACKER_PRESETS["baseline"],
        group="detector_ablation",
    ),
    
    "detector_multiscale_only": AblationPreset(
        name="Detector: +MultiScale Only",
        description="Add multi-scale training + TTA, baseline tracker.",
        detector=DetectorConfig(
            model_name="yolov8s-obb",
            enable_attention=False,
            enable_multiscale=True,
            enable_small_object=False,
            enable_bifpn=False,
        ),
        tracker=TRACKER_PRESETS["baseline"],
        group="detector_ablation",
    ),
    
    "detector_smallobj_only": AblationPreset(
        name="Detector: +SmallObject Only",
        description="Add small object head + P2 layer, baseline tracker.",
        detector=DetectorConfig(
            model_name="yolov8s-obb",
            enable_attention=False,
            enable_multiscale=False,
            enable_small_object=True,
            enable_bifpn=False,
        ),
        tracker=TRACKER_PRESETS["baseline"],
        group="detector_ablation",
    ),
    
    "detector_bifpn_only": AblationPreset(
        name="Detector: +BiFPN Only",
        description="Add BiFPN feature fusion, baseline tracker.",
        detector=DetectorConfig(
            model_name="yolov8s-obb",
            enable_attention=False,
            enable_multiscale=False,
            enable_small_object=False,
            enable_bifpn=True,
        ),
        tracker=TRACKER_PRESETS["baseline"],
        group="detector_ablation",
    ),
    
    "detector_full": AblationPreset(
        name="Detector: Full Novelty",
        description="All detector novelties enabled, baseline tracker.",
        detector=DETECTOR_PRESETS["accuracy"],
        tracker=TRACKER_PRESETS["baseline"],
        group="detector_ablation",
    ),
    
    # ==================== TRACKER-ONLY ABLATIONS ====================
    
    "tracker_motion_only": AblationPreset(
        name="Tracker: +Motion Only",
        description="Baseline detector, add Kalman motion prediction.",
        detector=DETECTOR_PRESETS["baseline"],
        tracker=TRACKER_PRESETS["motion_only"],
        group="tracker_ablation",
    ),
    
    "tracker_antiswap_only": AblationPreset(
        name="Tracker: +AntiSwap Only",
        description="Baseline detector, add anti-swap gate.",
        detector=DETECTOR_PRESETS["baseline"],
        tracker=TRACKER_PRESETS["antiswap_only"],
        group="tracker_ablation",
    ),
    
    "tracker_burst_only": AblationPreset(
        name="Tracker: +Burst Only",
        description="Baseline detector, add burst occlusion handling.",
        detector=DETECTOR_PRESETS["baseline"],
        tracker=TRACKER_PRESETS["burst_only"],
        group="tracker_ablation",
    ),
    
    "tracker_registry_only": AblationPreset(
        name="Tracker: +Registry Only",
        description="Baseline detector, add persistent registry.",
        detector=DETECTOR_PRESETS["baseline"],
        tracker=TRACKER_PRESETS["registry_only"],
        group="tracker_ablation",
    ),
    
    "tracker_full": AblationPreset(
        name="Tracker: Full Novelty",
        description="Baseline detector, all tracker novelties enabled.",
        detector=DETECTOR_PRESETS["baseline"],
        tracker=TRACKER_PRESETS["full"],
        group="tracker_ablation",
    ),
    
    # ==================== COMBINED ABLATIONS ====================
    
    "combined_detector_tracker": AblationPreset(
        name="Combined: Full System",
        description="All detector AND tracker novelties. Our proposed method.",
        detector=DETECTOR_PRESETS["accuracy"],
        tracker=TRACKER_PRESETS["full"],
        group="combined",
        expected_relative_mota=1.3,  # Expected 30% improvement
        expected_relative_fps=0.7,   # Expected 30% slower
    ),
    
    "combined_realtime": AblationPreset(
        name="Combined: Realtime Mode",
        description="Lightweight detector + realtime tracker optimizations.",
        detector=DETECTOR_PRESETS["realtime"],
        tracker=TRACKER_PRESETS["full_realtime"],
        group="combined",
        expected_relative_fps=1.5,  # Expected faster than baseline
    ),
    
    # ==================== MODEL SIZE COMPARISONS ====================
    
    "yolov8n_baseline": AblationPreset(
        name="YOLOv8n-OBB + Baseline",
        description="Nano model for speed comparison.",
        detector=DetectorConfig(model_name="yolov8n-obb", enable_attention=False,
                               enable_multiscale=False, enable_small_object=False, enable_bifpn=False),
        tracker=TRACKER_PRESETS["baseline"],
        group="model_size",
    ),
    
    "yolov8s_baseline": AblationPreset(
        name="YOLOv8s-OBB + Baseline",
        description="Small model (our default).",
        detector=DetectorConfig(model_name="yolov8s-obb", enable_attention=False,
                               enable_multiscale=False, enable_small_object=False, enable_bifpn=False),
        tracker=TRACKER_PRESETS["baseline"],
        group="model_size",
    ),
    
    "yolov8m_baseline": AblationPreset(
        name="YOLOv8m-OBB + Baseline",
        description="Medium model for accuracy comparison.",
        detector=DetectorConfig(model_name="yolov8m-obb", enable_attention=False,
                               enable_multiscale=False, enable_small_object=False, enable_bifpn=False),
        tracker=TRACKER_PRESETS["baseline"],
        group="model_size",
    ),
    
    "yolov8l_baseline": AblationPreset(
        name="YOLOv8l-OBB + Baseline",
        description="Large model for upper bound accuracy.",
        detector=DetectorConfig(model_name="yolov8l-obb", enable_attention=False,
                               enable_multiscale=False, enable_small_object=False, enable_bifpn=False),
        tracker=TRACKER_PRESETS["baseline"],
        group="model_size",
    ),
    
    # ==================== INCREMENTAL TRACKER ADDITIONS ====================
    
    "incremental_1_motion": AblationPreset(
        name="Incremental 1: +Motion",
        description="Step 1 of incremental tracker building.",
        detector=DETECTOR_PRESETS["accuracy"],
        tracker=TRACKER_PRESETS["motion_only"],
        group="incremental",
    ),
    
    "incremental_2_antiswap": AblationPreset(
        name="Incremental 2: +Motion+AntiSwap",
        description="Step 2 of incremental tracker building.",
        detector=DETECTOR_PRESETS["accuracy"],
        tracker=TRACKER_PRESETS["motion_antiswap"],
        group="incremental",
    ),
    
    "incremental_3_burst": AblationPreset(
        name="Incremental 3: +Motion+AntiSwap+Burst",
        description="Step 3 of incremental tracker building.",
        detector=DETECTOR_PRESETS["accuracy"],
        tracker=TrackerConfig(
            tracker_name="Incremental3",
            enable_motion=True,
            enable_anti_swap=True,
            enable_burst=True,
            enable_registry=False,
        ),
        group="incremental",
    ),
    
    "incremental_4_full": AblationPreset(
        name="Incremental 4: Full (All)",
        description="Final step: all components enabled.",
        detector=DETECTOR_PRESETS["accuracy"],
        tracker=TRACKER_PRESETS["full"],
        group="incremental",
    ),
}


def get_ablation_config(preset_name: str) -> AblationPreset:
    """Get a specific ablation preset by name."""
    if preset_name not in ABLATION_PRESETS:
        available = list(ABLATION_PRESETS.keys())
        raise ValueError(f"Unknown preset '{preset_name}'. Available: {available}")
    
    # Return a deep copy to prevent modification
    return copy.deepcopy(ABLATION_PRESETS[preset_name])


def get_ablation_group(group_name: str) -> Dict[str, AblationPreset]:
    """Get all presets in a specific ablation group."""
    return {
        name: copy.deepcopy(preset)
        for name, preset in ABLATION_PRESETS.items()
        if preset.group == group_name
    }


def list_ablation_groups() -> List[str]:
    """List all available ablation groups."""
    groups = set(preset.group for preset in ABLATION_PRESETS.values())
    return sorted(groups)


def get_ablation_summary() -> str:
    """Get a formatted summary of all ablation presets."""
    lines = ["=" * 60, "ABLATION PRESETS SUMMARY", "=" * 60, ""]
    
    # Group by category
    groups = {}
    for name, preset in ABLATION_PRESETS.items():
        if preset.group not in groups:
            groups[preset.group] = []
        groups[preset.group].append((name, preset))
    
    for group_name, presets in groups.items():
        lines.append(f"\n[{group_name.upper()}]")
        lines.append("-" * 40)
        for name, preset in presets:
            det_status = preset.detector.get_novelty_summary()
            trk_status = preset.tracker.get_ablation_code()
            lines.append(f"  {name}:")
            lines.append(f"    {preset.description}")
            lines.append(f"    Detector: {det_status}")
            lines.append(f"    Tracker: [{trk_status}]")
    
    return "\n".join(lines)


# Convenience function to run all ablations
def get_all_ablation_presets() -> Dict[str, AblationPreset]:
    """Get all ablation presets."""
    return copy.deepcopy(ABLATION_PRESETS)


# Define which presets to run for quick vs full ablation study
QUICK_ABLATION_PRESETS = [
    "baseline_full",
    "detector_full",
    "tracker_full",
    "combined_detector_tracker",
]

FULL_ABLATION_PRESETS = list(ABLATION_PRESETS.keys())
