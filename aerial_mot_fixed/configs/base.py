"""
Base Configuration for Aerial MOT
Contains the master configuration that encompasses detector and tracker settings.
"""

import os
import json
import yaml
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any
from datetime import datetime


@dataclass
class PathConfig:
    """Path configurations for datasets and outputs."""
    
    # Dataset paths
    dataset_root: str = "data"
    train_images: str = "data/train"
    val_images: str = "data/valid"
    train_labels: str = "data/train"
    val_labels: str = "data/valid"
    
    # Output paths
    output_dir: str = "runs"
    detector_output: str = "runs/detector"
    tracker_output: str = "runs/tracker"
    evaluation_output: str = "runs/evaluation"
    visualization_output: str = "runs/visualization"
    
    # External datasets (for benchmarking)
    visdrone_root: Optional[str] = None
    uavdt_root: Optional[str] = None
    
    # Video/sequence paths
    video_path: Optional[str] = None
    sequence_dir: Optional[str] = None
    
    def create_dirs(self):
        """Create all output directories if they don't exist."""
        for attr_name in ["output_dir", "detector_output", "tracker_output", 
                          "evaluation_output", "visualization_output"]:
            path = getattr(self, attr_name)
            Path(path).mkdir(parents=True, exist_ok=True)


@dataclass
class DataConfig:
    """Data-related configurations."""
    
    # Class definitions
    num_classes: int = 6
    class_names: List[str] = field(default_factory=lambda: [
        "bike", "bus", "car", "other_vehicle", "taxi", "truck"
    ])
    
    # Class size categories for scale-aware processing
    # Indices into class_names
    small_classes: List[int] = field(default_factory=lambda: [0])  # bike
    medium_classes: List[int] = field(default_factory=lambda: [2, 3, 4])  # car, other_vehicle, taxi
    large_classes: List[int] = field(default_factory=lambda: [1, 5])  # bus, truck
    
    # Video specifications
    video_fps: int = 30
    video_width: int = 1920
    video_height: int = 1080
    
    # Data augmentation settings
    mosaic: float = 1.0
    mixup: float = 0.0
    copy_paste: float = 0.0
    degrees: float = 0.0  # OBB rotation augmentation
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    perspective: float = 0.0
    flipud: float = 0.0
    fliplr: float = 0.5
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4


@dataclass
class HardwareConfig:
    """Hardware and performance configurations."""
    
    # Device settings
    device: str = "cuda:0"  # "cuda:0", "cpu", or specific GPU
    
    # Batch sizes
    train_batch_size: int = 8
    val_batch_size: int = 16
    inference_batch_size: int = 1
    
    # Workers
    num_workers: int = 4
    
    # Mixed precision
    amp: bool = True  # Automatic Mixed Precision
    
    # Memory optimization
    cache_images: bool = False  # Cache images in RAM for faster training
    
    # Performance mode
    mode: str = "accuracy"  # "accuracy" or "realtime"


@dataclass
class ExperimentConfig:
    """Experiment tracking and reproducibility."""
    
    # Experiment naming
    experiment_name: str = "aerial_mot_experiment"
    run_id: Optional[str] = None  # Auto-generated if None
    
    # Reproducibility
    seed: int = 42
    deterministic: bool = True
    
    # Logging
    log_level: str = "INFO"
    log_to_file: bool = True
    log_to_console: bool = True
    save_json_logs: bool = True
    save_csv_logs: bool = True
    
    # Checkpointing
    save_period: int = 10  # Save checkpoint every N epochs
    save_best: bool = True
    save_last: bool = True
    
    # Resume training
    resume: bool = False
    resume_path: Optional[str] = None
    
    def generate_run_id(self) -> str:
        """Generate a unique run ID based on timestamp."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{self.experiment_name}_{timestamp}"
        return self.run_id


@dataclass
class BaseConfig:
    """
    Master configuration combining all sub-configurations.
    This is the main config object used throughout the project.
    """
    
    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    
    # Sub-configs (loaded separately for modularity)
    detector_config: Optional[Dict[str, Any]] = None
    tracker_config: Optional[Dict[str, Any]] = None
    
    def __post_init__(self):
        """Post-initialization setup."""
        # Generate run ID if not provided
        if self.experiment.run_id is None:
            self.experiment.generate_run_id()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
    
    def to_yaml(self, path: str):
        """Save configuration to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
    
    def to_json(self, path: str):
        """Save configuration to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def from_yaml(cls, path: str) -> "BaseConfig":
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        return cls._from_dict(data)
    
    @classmethod
    def from_json(cls, path: str) -> "BaseConfig":
        """Load configuration from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        return cls._from_dict(data)
    
    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "BaseConfig":
        """Create configuration from dictionary."""
        paths = PathConfig(**data.get("paths", {}))
        data_cfg = DataConfig(**data.get("data", {}))
        hardware = HardwareConfig(**data.get("hardware", {}))
        experiment = ExperimentConfig(**data.get("experiment", {}))
        
        return cls(
            paths=paths,
            data=data_cfg,
            hardware=hardware,
            experiment=experiment,
            detector_config=data.get("detector_config"),
            tracker_config=data.get("tracker_config"),
        )
    
    def setup(self):
        """Initialize the experiment (create dirs, set seeds, etc.)."""
        from ..utils.seed import set_seed
        from ..utils.logging_utils import setup_logging
        
        # Create directories
        self.paths.create_dirs()
        
        # Set random seed for reproducibility
        set_seed(self.experiment.seed, self.experiment.deterministic)
        
        # Setup logging
        log_dir = Path(self.paths.output_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(
            log_dir=str(log_dir),
            run_id=self.experiment.run_id,
            level=self.experiment.log_level,
            to_file=self.experiment.log_to_file,
            to_console=self.experiment.log_to_console,
        )


def get_config(
    config_path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None
) -> BaseConfig:
    """
    Get configuration, optionally loading from file and applying overrides.
    
    Args:
        config_path: Path to config file (YAML or JSON)
        overrides: Dictionary of values to override
        
    Returns:
        BaseConfig instance
    """
    if config_path is not None:
        path = Path(config_path)
        if path.suffix in [".yaml", ".yml"]:
            config = BaseConfig.from_yaml(config_path)
        elif path.suffix == ".json":
            config = BaseConfig.from_json(config_path)
        else:
            raise ValueError(f"Unknown config format: {path.suffix}")
    else:
        config = BaseConfig()
    
    # Apply overrides if provided
    if overrides:
        config_dict = config.to_dict()
        _deep_update(config_dict, overrides)
        config = BaseConfig._from_dict(config_dict)
    
    return config


def _deep_update(base: Dict, updates: Dict):
    """Recursively update a nested dictionary."""
    for key, value in updates.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
