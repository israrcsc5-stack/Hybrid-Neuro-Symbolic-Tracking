#!/usr/bin/env python3
"""
Train Detector Script for Aerial MOT
Trains YOLOv8-OBB detector with configurable novelty features.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.detector import get_detector_config, DETECTOR_PRESETS
from detector import DetectorTrainer
from utils.seed import set_seed
from utils.logging_utils import get_logger, JSONLogger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train YOLOv8-OBB detector for aerial vehicle detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Data arguments
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to dataset YAML file",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs/detect",
        help="Project directory for saving results",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="train",
        help="Experiment name",
    )
    
    # Model arguments
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n-obb",
        help="Base model (yolov8n-obb, yolov8s-obb, etc.)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to pretrained weights (for resume or transfer)",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="accuracy",
        choices=list(DETECTOR_PRESETS.keys()),
        help="Configuration preset",
    )
    
    # Training arguments
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Input image size",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="CUDA device (0, 1, 2, etc.) or 'cpu'",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of data loading workers",
    )
    
    # Novelty feature toggles
    parser.add_argument(
        "--attention",
        type=str,
        default=None,
        choices=["cbam", "eca", "se", "none"],
        help="Attention module type",
    )
    parser.add_argument(
        "--p2-head",
        action="store_true",
        help="Enable P2 (stride 4) detection head for small objects",
    )
    parser.add_argument(
        "--bifpn",
        action="store_true",
        help="Enable BiFPN feature fusion",
    )
    parser.add_argument(
        "--multi-scale",
        action="store_true",
        help="Enable multi-scale training",
    )
    
    # Other arguments
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last checkpoint",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable deterministic training (slower but reproducible)",
    )
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Set random seed for reproducibility
    set_seed(args.seed, deterministic=args.deterministic)
    
    # Initialize logging
    logger = get_logger()
    logger.info("=" * 60)
    logger.info("Aerial MOT - Detector Training")
    logger.info("=" * 60)
    
    # Load configuration preset and apply overrides
    config = get_detector_config(args.preset)
    
    # Apply command line overrides
    config.model_name = args.model  # Override model from command line
    config.training.epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.imgsz = args.imgsz
    config.training.device = args.device
    config.training.workers = args.workers
    
    if args.attention:
        config.attention.enabled = args.attention != "none"
        if args.attention != "none":
            config.attention.attention_type = args.attention
    
    if args.p2_head:
        config.small_object.use_p2_layer = True
    
    if args.bifpn:
        config.feature_fusion.enabled = True
        config.feature_fusion.fusion_type = "bifpn"
    
    if args.multi_scale:
        config.multiscale.multiscale_training = True
    
    # Log configuration
    logger.info(f"Preset: {args.preset}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Data: {args.data}")
    logger.info(f"Epochs: {config.training.epochs}")
    logger.info(f"Batch size: {config.training.batch_size}")
    logger.info(f"Image size: {config.training.imgsz}")
    logger.info(f"Device: {config.training.device}")
    logger.info(f"Attention: {config.attention.attention_type if config.attention.enabled else 'disabled'}")
    logger.info(f"P2 Head: {config.small_object.use_p2_layer}")
    logger.info(f"BiFPN: {config.feature_fusion.enabled and config.feature_fusion.fusion_type == 'bifpn'}")
    logger.info(f"Multi-scale: {config.multiscale.multiscale_training}")
    logger.info("=" * 60)
    
    # Create trainer
    trainer = DetectorTrainer(
        config=config,
        data_yaml=args.data,
        project=args.project,
        name=args.name,
    )
    
    # Train
    logger.info("Starting training...")
    results = trainer.train(
        weights=args.weights,
        resume=args.resume,
    )
    
    # Log final results
    logger.info("=" * 60)
    logger.info("Training Complete!")
    logger.info(f"Best mAP@0.5: {results.get('mAP50', 0):.4f}")
    logger.info(f"Best mAP@0.5:0.95: {results.get('mAP50-95', 0):.4f}")
    logger.info(f"Results saved to: {trainer.save_dir}")
    logger.info("=" * 60)
    
    return results


if __name__ == "__main__":
    main()
