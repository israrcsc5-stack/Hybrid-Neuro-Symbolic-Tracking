"""
Detector Trainer for Aerial MOT
Handles YOLOv8-OBB training with novelty features and ablation switches.
"""

import os
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
from datetime import datetime

import torch
import yaml
from ultralytics import YOLO

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.detector import DetectorConfig, get_detector_config
from utils.logging_utils import get_logger, JSONLogger, CSVLogger
from utils.seed import set_seed
from utils.timer import Timer


class DetectorTrainer:
    """
    Trainer class for YOLOv8-OBB detector with novelty features.
    
    This class encapsulates all training functionality including model
    initialization, training loop management, checkpoint handling, and
    logging. It supports the ablation study features specified in the
    detector configuration by applying appropriate modifications to the
    training process and model architecture.
    
    The trainer integrates with Ultralytics' training pipeline while
    providing additional functionality for experiment tracking, resume
    capabilities, and comprehensive logging in both JSON and CSV formats.
    
    Key features supported:
    - Multi-scale training with configurable scales
    - Test-time augmentation (TTA)
    - Attention module integration (CBAM/ECA/SE)
    - Custom loss weighting for OBB
    - Training resume from checkpoint
    - Deterministic training with seed control
    
    Args:
        config: DetectorConfig object with all training parameters
        data_yaml: Path to the data.yaml file for Ultralytics
        output_dir: Directory to save training outputs
        device: Device string ("cuda:0", "cpu", etc.)
    
    Example:
        >>> config = get_detector_config("accuracy")
        >>> trainer = DetectorTrainer(config, "data/data.yaml", "runs/detector")
        >>> trainer.train()
        >>> metrics = trainer.get_metrics()
    """
    
    def __init__(
        self,
        config: DetectorConfig,
        data_yaml: Union[str, Path],
        project: Union[str, Path] = "runs/detect",
        name: str = "train",
        device: Optional[str] = None,
    ):
        self.config = config
        self.data_yaml = Path(data_yaml)
        self.project = Path(project)
        self.name = name
        self.device = device or config.training.device
        
        self.logger = get_logger()
        self.model: Optional[YOLO] = None
        self.results = None
        
        # Create output directory
        self.save_dir = self.project / self.name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize loggers
        self.json_logger = JSONLogger(self.save_dir / "training_log.json")
        self.csv_logger = CSVLogger(self.save_dir / "metrics.csv")
        
        # Save configuration
        self._save_config()
    
    def _save_config(self):
        """Save training configuration for reproducibility."""
        config_path = self.save_dir / "config.yaml"
        
        # Convert config to dictionary for saving
        config_dict = {
            "model_name": self.config.model_name,
            "pretrained": self.config.pretrained,
            "conf_threshold": self.config.conf_threshold,
            "iou_threshold": self.config.iou_threshold,
            "enable_attention": self.config.enable_attention,
            "enable_multiscale": self.config.enable_multiscale,
            "enable_small_object": self.config.enable_small_object,
            "enable_bifpn": self.config.enable_bifpn,
            "training": {
                "epochs": self.config.training.epochs,
                "patience": self.config.training.patience,
                "batch_size": self.config.training.batch_size,
                "imgsz": self.config.training.imgsz,
                "optimizer": self.config.training.optimizer,
                "lr0": self.config.training.lr0,
                "lrf": self.config.training.lrf,
            },
            "multiscale": {
                "train_imgsz": self.config.multiscale.train_imgsz,
                "tta_enabled": self.config.multiscale.tta_enabled,
            },
            "novelty_summary": self.config.get_novelty_summary(),
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
        
        self.json_logger.log_config(config_dict)
        self.logger.info(f"Configuration saved to {config_path}")
    
    def _build_model(self) -> YOLO:
        """
        Build and configure the YOLO model.
        
        This method initializes the YOLOv8-OBB model with the specified
        configuration. If a custom model YAML is provided (for attention
        modules or modified architecture), it uses that instead of the
        standard pretrained model.
        """
        if self.config.custom_model_yaml:
            model_path = self.config.custom_model_yaml
            self.logger.info(f"Loading custom model from {model_path}")
        else:
            model_path = self.config.model_name
            self.logger.info(f"Loading pretrained model: {model_path}")
        
        # Initialize model
        model = YOLO(model_path)
        
        return model
    
    def _get_training_args(self) -> Dict[str, Any]:
        """
        Construct training arguments for Ultralytics trainer.
        
        This method builds the complete argument dictionary for the
        Ultralytics training API, incorporating all novelty features
        that are enabled in the configuration. The arguments control
        everything from basic hyperparameters to augmentation settings.
        """
        # Use config values or multiscale overrides
        imgsz = self.config.training.imgsz
        if self.config.enable_multiscale:
            imgsz = self.config.multiscale.train_imgsz
        
        args = {
            # Data
            "data": str(self.data_yaml),
            "imgsz": imgsz,
            
            # Training
            "epochs": self.config.training.epochs,
            "patience": self.config.training.patience,
            "batch": self.config.training.batch_size,
            "device": self.device,
            "workers": self.config.training.workers,
            
            # Optimizer
            "optimizer": self.config.training.optimizer,
            "lr0": self.config.training.lr0,
            "lrf": self.config.training.lrf,
            "momentum": self.config.training.momentum,
            "weight_decay": self.config.training.weight_decay,
            
            # Warmup
            "warmup_epochs": self.config.training.warmup_epochs,
            "warmup_momentum": self.config.training.warmup_momentum,
            "warmup_bias_lr": self.config.training.warmup_bias_lr,
            
            # Loss weights
            "box": self.config.loss.box_loss_weight,
            "cls": self.config.loss.cls_loss_weight,
            "dfl": self.config.loss.dfl_loss_weight,
            
            # Regularization
            "dropout": self.config.training.dropout,
            "label_smoothing": self.config.training.label_smoothing,
            
            # Output
            "project": str(self.project),
            "name": self.name,
            "exist_ok": True,
            
            # Saving
            "save": True,
            "save_period": 10,
            
            # Misc
            "verbose": True,
            "seed": 42,
            "deterministic": True,
            "plots": True,
        }
        
        # Multi-scale training augmentation
        if self.config.enable_multiscale and self.config.multiscale.multiscale_training:
            scale_factor = self.config.multiscale.scale_range[1] - 1.0
            args["scale"] = scale_factor
            self.logger.info(f"Multi-scale training enabled with scale={scale_factor}")
        
        # Augmentation settings
        args["mosaic"] = 1.0
        args["mixup"] = 0.0
        args["copy_paste"] = 0.0
        args["degrees"] = 0.0  # No rotation augmentation for OBB
        args["translate"] = 0.1
        args["flipud"] = 0.0
        args["fliplr"] = 0.5
        args["hsv_h"] = 0.015
        args["hsv_s"] = 0.7
        args["hsv_v"] = 0.4
        
        return args
    
    def train(
        self,
        weights: Optional[str] = None,
        resume: bool = False,
    ) -> Dict[str, Any]:
        """
        Execute the training process.
        
        This is the main training method that builds the model, configures
        training parameters, and runs the Ultralytics training loop. It
        handles both fresh training and resume from checkpoint scenarios.
        
        The method logs training progress and saves metrics in both JSON
        and CSV formats for later analysis and visualization.
        
        Args:
            weights: Path to pretrained weights for transfer learning
            resume: Whether to resume from a previous checkpoint
        
        Returns:
            Dictionary containing training results and metrics
        """
        self.logger.info("=" * 60)
        self.logger.info("Starting detector training")
        self.logger.info(f"Novelty features: {self.config.get_novelty_summary()}")
        self.logger.info("=" * 60)
        
        timer = Timer("training")
        timer.start()
        
        # Build model
        if weights:
            self.logger.info(f"Loading weights from {weights}")
            self.model = YOLO(weights)
        else:
            self.model = self._build_model()
        
        # Get training arguments
        train_args = self._get_training_args()
        
        # Handle resume
        if resume:
            train_args["resume"] = True
        
        # Log training configuration
        self.logger.info(f"Training arguments: {json.dumps(train_args, indent=2, default=str)}")
        
        try:
            # Run training
            self.results = self.model.train(**train_args)
            
            timer.stop()
            
            # Extract and log final metrics
            metrics = self._extract_metrics()
            metrics["training_time_seconds"] = timer.elapsed
            
            self.json_logger.log("training_complete", metrics)
            
            self.logger.info("=" * 60)
            self.logger.info("Training completed successfully")
            self.logger.info(f"Total training time: {timer.elapsed:.2f} seconds")
            self.logger.info(f"Best mAP50: {metrics.get('mAP50', 'N/A')}")
            self.logger.info(f"Best mAP50-95: {metrics.get('mAP50_95', 'N/A')}")
            self.logger.info("=" * 60)
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Training failed with error: {str(e)}")
            raise
    
    def _extract_metrics(self) -> Dict[str, Any]:
        """Extract metrics from training results."""
        metrics = {}
        
        if self.results is not None:
            # Get metrics from results
            if hasattr(self.results, 'results_dict'):
                results_dict = self.results.results_dict
                metrics["mAP50"] = results_dict.get("metrics/mAP50(B)", 0)
                metrics["mAP50_95"] = results_dict.get("metrics/mAP50-95(B)", 0)
                metrics["precision"] = results_dict.get("metrics/precision(B)", 0)
                metrics["recall"] = results_dict.get("metrics/recall(B)", 0)
        
        return metrics
    
    def validate(
        self,
        weights_path: Optional[str] = None,
        data_yaml: Optional[str] = None,
        imgsz: Optional[int] = None,
        conf: float = 0.001,
        iou: float = 0.6,
        split: str = "val",
    ) -> Dict[str, Any]:
        """
        Run validation on the trained model.
        
        This method performs inference on the validation set and computes
        detection metrics including mAP at various IoU thresholds and
        per-class metrics. The results are useful for evaluating model
        performance and comparing different configurations.
        
        Args:
            weights_path: Path to model weights (uses best.pt if None)
            data_yaml: Data configuration file (uses training data.yaml if None)
            imgsz: Image size for validation
            conf: Confidence threshold for detections
            iou: IoU threshold for NMS
            split: Dataset split to validate on
        
        Returns:
            Dictionary containing validation metrics
        """
        if weights_path is None:
            weights_path = str(self.save_dir / "weights" / "best.pt")
        
        if not Path(weights_path).exists():
            raise FileNotFoundError(f"Weights not found: {weights_path}")
        
        self.logger.info(f"Running validation with weights: {weights_path}")
        
        model = YOLO(weights_path)
        
        val_args = {
            "data": data_yaml or str(self.data_yaml),
            "imgsz": imgsz or self.config.multiscale.val_imgsz,
            "conf": conf,
            "iou": iou,
            "split": split,
            "verbose": True,
            "plots": True,
        }
        
        results = model.val(**val_args)
        
        # Extract metrics
        metrics = {
            "mAP50": float(results.box.map50),
            "mAP50_95": float(results.box.map),
            "precision": float(results.box.mp),
            "recall": float(results.box.mr),
        }
        
        # Per-class metrics
        if hasattr(results.box, 'ap_class_index'):
            class_metrics = {}
            for i, class_idx in enumerate(results.box.ap_class_index):
                class_metrics[f"class_{class_idx}_ap50"] = float(results.box.ap50[i])
            metrics["per_class"] = class_metrics
        
        self.json_logger.log_evaluation("validation", metrics, weights_path)
        
        return metrics
    
    def export(
        self,
        weights_path: Optional[str] = None,
        format: str = "onnx",
        imgsz: int = 1024,
        half: bool = False,
        dynamic: bool = False,
    ) -> str:
        """
        Export the trained model to different formats.
        
        This method converts the trained PyTorch model to other formats
        for deployment, including ONNX for cross-platform inference and
        TensorRT for optimized NVIDIA GPU inference.
        
        Args:
            weights_path: Path to model weights
            format: Export format ("onnx", "torchscript", "engine")
            imgsz: Image size for exported model
            half: Use FP16 precision
            dynamic: Use dynamic input shapes
        
        Returns:
            Path to the exported model file
        """
        if weights_path is None:
            weights_path = str(self.save_dir / "weights" / "best.pt")
        
        self.logger.info(f"Exporting model to {format} format")
        
        model = YOLO(weights_path)
        
        export_path = model.export(
            format=format,
            imgsz=imgsz,
            half=half,
            dynamic=dynamic,
        )
        
        self.logger.info(f"Model exported to: {export_path}")
        
        return str(export_path)
    
    def get_best_weights(self) -> str:
        """Get path to the best model weights."""
        return str(self.save_dir / "weights" / "best.pt")
    
    def get_last_weights(self) -> str:
        """Get path to the last checkpoint weights."""
        return str(self.save_dir / "weights" / "last.pt")


def train_detector(
    config_preset: str = "accuracy",
    data_yaml: str = "data/data.yaml",
    project: str = "runs/detect",
    name: str = "train",
    device: str = "0",
    resume: bool = False,
    weights: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Convenience function to train a detector with a preset configuration.
    
    This function provides a simple interface for training with one of the
    predefined configuration presets. It handles all setup including logging,
    seeding, and directory creation.
    
    Args:
        config_preset: Name of configuration preset ("baseline", "accuracy", "realtime")
        data_yaml: Path to data configuration file
        project: Project directory for training artifacts
        name: Experiment name
        device: Device to use for training
        resume: Whether to resume from checkpoint
        weights: Path to pretrained weights
    
    Returns:
        Dictionary containing training results and metrics
    """
    # Set seed for reproducibility
    set_seed(42, deterministic=True)
    
    # Get configuration
    config = get_detector_config(config_preset)
    config.training.device = device
    
    # Create trainer
    trainer = DetectorTrainer(
        config=config,
        data_yaml=data_yaml,
        project=project,
        name=name,
    )
    
    # Train
    metrics = trainer.train(weights=weights, resume=resume)
    
    return metrics
