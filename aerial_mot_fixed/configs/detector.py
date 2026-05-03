"""
Detector Configuration for Aerial MOT
Contains YOLOv8-OBB configuration with novelty features.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class AttentionConfig:
    """Configuration for attention modules."""
    
    # Enable/disable attention modules
    enabled: bool = True
    
    # Attention type: "cbam", "eca", "se", or "none"
    attention_type: str = "cbam"
    
    # Where to insert attention (backbone layer indices)
    # For YOLOv8, layers are indexed from the YAML definition
    insert_after_layers: List[int] = field(default_factory=lambda: [4, 6, 9])
    
    # CBAM-specific settings
    cbam_reduction_ratio: int = 16
    cbam_kernel_size: int = 7
    
    # ECA-specific settings (Efficient Channel Attention)
    eca_kernel_size: int = 3
    
    # SE-specific settings (Squeeze-and-Excitation)
    se_reduction_ratio: int = 16


@dataclass
class MultiScaleConfig:
    """Configuration for multi-scale training and TTA."""
    
    # Multi-scale training
    multiscale_training: bool = True
    scale_range: List[float] = field(default_factory=lambda: [0.5, 1.5])
    
    # Test-Time Augmentation
    tta_enabled: bool = True
    tta_scales: List[float] = field(default_factory=lambda: [0.8, 1.0, 1.2])
    tta_flips: bool = True  # Horizontal flip during TTA
    
    # Image size settings
    train_imgsz: int = 1024  # Training image size
    val_imgsz: int = 1024    # Validation image size
    inference_imgsz: int = 1024  # Inference image size


@dataclass
class SmallObjectConfig:
    """Configuration for small object detection improvements."""
    
    # Enable additional detection head for small objects
    extra_small_head: bool = True
    
    # Feature pyramid settings
    # P2 layer has stride 4 (finest resolution for tiny objects)
    use_p2_layer: bool = True
    
    # Small object specific augmentation
    small_object_augment: bool = True
    mosaic_prob: float = 1.0
    copy_paste_prob: float = 0.5  # Copy-paste small objects


@dataclass
class FeatureFusionConfig:
    """Configuration for feature fusion enhancements (BiFPN-like)."""
    
    # Enable enhanced feature fusion
    enabled: bool = True
    
    # Fusion type: "pan" (default YOLO), "bifpn", "panet_enhanced"
    fusion_type: str = "bifpn"
    
    # BiFPN-specific settings
    bifpn_num_repeats: int = 2
    bifpn_channels: int = 256
    
    # Weighted feature fusion
    use_weighted_fusion: bool = True


@dataclass
class LossConfig:
    """Configuration for loss functions."""
    
    # Box loss
    box_loss_type: str = "ciou"  # "ciou", "giou", "diou", "siou"
    box_loss_weight: float = 7.5
    
    # OBB-specific: rotation loss weight
    angle_loss_weight: float = 0.5
    
    # Classification loss
    cls_loss_weight: float = 0.5
    
    # DFL (Distribution Focal Loss) weight
    dfl_loss_weight: float = 1.5
    
    # Focal loss settings
    focal_loss: bool = False
    focal_gamma: float = 1.5
    focal_alpha: float = 0.25
    
    # Class-balanced loss for imbalanced classes
    class_balanced: bool = True
    class_weights: Optional[List[float]] = None  # Auto-computed if None


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    
    # Epochs
    epochs: int = 300
    patience: int = 50  # Early stopping patience
    
    # Batch and image size
    batch_size: int = 16
    imgsz: int = 1280
    
    # Hardware
    device: str = "0"  # CUDA device
    workers: int = 8   # Data loading workers
    
    # Optimizer
    optimizer: str = "AdamW"  # "SGD", "Adam", "AdamW"
    lr0: float = 0.01  # Initial learning rate
    lrf: float = 0.01  # Final learning rate (lr0 * lrf)
    momentum: float = 0.937
    weight_decay: float = 0.0005
    
    # Warmup
    warmup_epochs: float = 3.0
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1
    
    # Scheduler
    scheduler: str = "cosine"  # "cosine", "linear", "step"
    
    # Regularization
    dropout: float = 0.0
    label_smoothing: float = 0.0
    
    # Gradient settings
    max_grad_norm: float = 10.0  # Gradient clipping


@dataclass
class DetectorConfig:
    """
    Complete detector configuration.
    Controls all YOLOv8-OBB novelty features with ablation switches.
    """
    
    # Model selection
    model_name: str = "yolov8s-obb"  # Base model: n/s/m/l/x
    pretrained: bool = True
    
    # Custom model YAML (if using modified architecture)
    custom_model_yaml: Optional[str] = None
    
    # Confidence thresholds
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45  # NMS IoU threshold
    
    # Max detections per image
    max_det: int = 300
    
    # Novelty feature configs
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    multiscale: MultiScaleConfig = field(default_factory=MultiScaleConfig)
    small_object: SmallObjectConfig = field(default_factory=SmallObjectConfig)
    feature_fusion: FeatureFusionConfig = field(default_factory=FeatureFusionConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    # Ablation master switches
    # Set these to quickly enable/disable groups of features
    enable_attention: bool = True
    enable_multiscale: bool = True
    enable_small_object: bool = True
    enable_bifpn: bool = True
    
    def get_effective_config(self) -> Dict[str, Any]:
        """
        Get the effective configuration with ablation switches applied.
        Returns a flat dict suitable for Ultralytics training.
        """
        config = {
            "model": self.model_name if not self.custom_model_yaml else self.custom_model_yaml,
            "pretrained": self.pretrained,
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "max_det": self.max_det,
            
            # Training params
            "epochs": self.training.epochs,
            "patience": self.training.patience,
            "optimizer": self.training.optimizer,
            "lr0": self.training.lr0,
            "lrf": self.training.lrf,
            "momentum": self.training.momentum,
            "weight_decay": self.training.weight_decay,
            "warmup_epochs": self.training.warmup_epochs,
            "warmup_momentum": self.training.warmup_momentum,
            "warmup_bias_lr": self.training.warmup_bias_lr,
            "dropout": self.training.dropout,
            "label_smoothing": self.training.label_smoothing,
            
            # Loss weights
            "box": self.loss.box_loss_weight,
            "cls": self.loss.cls_loss_weight,
            "dfl": self.loss.dfl_loss_weight,
            
            # Image sizes
            "imgsz": self.multiscale.train_imgsz if self.enable_multiscale else 640,
        }
        
        # Multi-scale training
        if self.enable_multiscale and self.multiscale.multiscale_training:
            config["scale"] = self.multiscale.scale_range[1] - 1.0
        
        return config
    
    def get_novelty_summary(self) -> str:
        """Get a human-readable summary of enabled novelties."""
        novelties = []
        
        if self.enable_attention and self.attention.enabled:
            novelties.append(f"Attention: {self.attention.attention_type.upper()}")
        
        if self.enable_multiscale:
            parts = []
            if self.multiscale.multiscale_training:
                parts.append("MS-Train")
            if self.multiscale.tta_enabled:
                parts.append("TTA")
            if parts:
                novelties.append(f"MultiScale: {'+'.join(parts)}")
        
        if self.enable_small_object:
            parts = []
            if self.small_object.extra_small_head:
                parts.append("ExtraHead")
            if self.small_object.use_p2_layer:
                parts.append("P2")
            if parts:
                novelties.append(f"SmallObj: {'+'.join(parts)}")
        
        if self.enable_bifpn and self.feature_fusion.enabled:
            novelties.append(f"Fusion: {self.feature_fusion.fusion_type.upper()}")
        
        return " | ".join(novelties) if novelties else "Baseline (no novelty)"


# Predefined detector configurations for different use cases
DETECTOR_PRESETS = {
    "baseline": DetectorConfig(
        model_name="yolov8s-obb",
        enable_attention=False,
        enable_multiscale=False,
        enable_small_object=False,
        enable_bifpn=False,
    ),
    
    "accuracy": DetectorConfig(
        model_name="yolov8m-obb",
        enable_attention=True,
        enable_multiscale=True,
        enable_small_object=True,
        enable_bifpn=True,
        attention=AttentionConfig(attention_type="cbam"),
        multiscale=MultiScaleConfig(
            train_imgsz=1280,
            tta_enabled=True,
            tta_scales=[0.8, 1.0, 1.2, 1.5],
        ),
    ),
    
    "realtime": DetectorConfig(
        model_name="yolov8n-obb",
        enable_attention=True,
        enable_multiscale=False,
        enable_small_object=True,
        enable_bifpn=False,
        attention=AttentionConfig(attention_type="eca"),  # Lightweight attention
        multiscale=MultiScaleConfig(
            train_imgsz=640,
            tta_enabled=False,
        ),
    ),
    
    "small_focused": DetectorConfig(
        model_name="yolov8s-obb",
        enable_attention=True,
        enable_multiscale=True,
        enable_small_object=True,
        enable_bifpn=True,
        attention=AttentionConfig(attention_type="cbam"),
        small_object=SmallObjectConfig(
            extra_small_head=True,
            use_p2_layer=True,
            copy_paste_prob=0.7,
        ),
        multiscale=MultiScaleConfig(
            train_imgsz=1280,
            tta_scales=[1.0, 1.5, 2.0],  # Larger scales for small objects
        ),
    ),
}


def get_detector_config(preset: str = "accuracy") -> DetectorConfig:
    """Get a predefined detector configuration."""
    if preset not in DETECTOR_PRESETS:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(DETECTOR_PRESETS.keys())}")
    return DETECTOR_PRESETS[preset]
