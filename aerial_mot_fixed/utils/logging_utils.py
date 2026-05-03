"""
Logging Utilities for Aerial MOT
Provides structured logging with JSON, CSV, and console output.
"""

import os
import sys
import json
import csv
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, asdict
import threading


# Global logger instance
_logger: Optional[logging.Logger] = None
_json_logger: Optional["JSONLogger"] = None
_csv_logger: Optional["CSVLogger"] = None


def setup_logging(
    log_dir: str,
    run_id: str,
    level: str = "INFO",
    to_file: bool = True,
    to_console: bool = True,
    json_logging: bool = True,
    csv_logging: bool = True,
) -> logging.Logger:
    """
    Set up logging for the experiment.
    
    This function configures both standard Python logging and custom
    structured logging (JSON and CSV) for experiment tracking.
    
    Args:
        log_dir: Directory to save log files
        run_id: Unique identifier for this run
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        to_file: Whether to log to a file
        to_console: Whether to log to console
        json_logging: Whether to enable JSON structured logging
        csv_logging: Whether to enable CSV metric logging
        
    Returns:
        Configured logger instance
    """
    global _logger, _json_logger, _csv_logger
    
    # Create log directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger("aerial_mot")
    logger.setLevel(getattr(logging, level.upper()))
    logger.handlers = []  # Clear existing handlers
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    simple_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%H:%M:%S'
    )
    
    # Console handler
    if to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)
        console_handler.setFormatter(simple_formatter)
        logger.addHandler(console_handler)
    
    # File handler
    if to_file:
        log_file = log_path / f"{run_id}.log"
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(detailed_formatter)
        logger.addHandler(file_handler)
    
    # Initialize structured loggers
    if json_logging:
        _json_logger = JSONLogger(log_path / f"{run_id}_structured.json")
    
    if csv_logging:
        _csv_logger = CSVLogger(log_path / f"{run_id}_metrics.csv")
    
    _logger = logger
    
    # Log initialization
    logger.info(f"Logging initialized: run_id={run_id}, level={level}")
    logger.info(f"Log directory: {log_path.absolute()}")
    
    return logger


def get_logger() -> logging.Logger:
    """Get the global logger instance."""
    global _logger
    if _logger is None:
        # Create a basic logger if setup_logging hasn't been called
        _logger = logging.getLogger("aerial_mot")
        _logger.setLevel(logging.INFO)
        if not _logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
            _logger.addHandler(handler)
    return _logger


def get_json_logger() -> Optional["JSONLogger"]:
    """Get the global JSON logger instance."""
    return _json_logger


def get_csv_logger() -> Optional["CSVLogger"]:
    """Get the global CSV logger instance."""
    return _csv_logger


class JSONLogger:
    """
    Structured JSON logger for experiment tracking.
    
    Logs events, metrics, and configurations in a structured JSON format
    that is easy to parse and analyze programmatically.
    """
    
    def __init__(self, filepath: Union[str, Path]):
        """Initialize JSON logger with output file path."""
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        
        # Initialize with empty list
        self._write_json([])
    
    def _read_json(self) -> List[Dict]:
        """Read existing JSON data."""
        try:
            with open(self.filepath, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []
    
    def _write_json(self, data: List[Dict]):
        """Write JSON data to file."""
        with open(self.filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def log(
        self,
        event_type: str,
        data: Dict[str, Any],
        level: str = "INFO"
    ):
        """
        Log a structured event.
        
        Args:
            event_type: Type of event (e.g., "training_epoch", "evaluation", "config")
            data: Dictionary of event data
            level: Log level for filtering
        """
        with self._lock:
            entries = self._read_json()
            
            entry = {
                "timestamp": datetime.now().isoformat(),
                "level": level,
                "event_type": event_type,
                "data": data
            }
            entries.append(entry)
            
            self._write_json(entries)
    
    def log_config(self, config: Dict[str, Any]):
        """Log experiment configuration."""
        self.log("config", config, level="INFO")
    
    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: Optional[float] = None,
        metrics: Optional[Dict[str, float]] = None,
        lr: Optional[float] = None,
        time_seconds: Optional[float] = None,
    ):
        """Log training epoch results."""
        data = {
            "epoch": epoch,
            "train_loss": train_loss,
        }
        if val_loss is not None:
            data["val_loss"] = val_loss
        if metrics is not None:
            data["metrics"] = metrics
        if lr is not None:
            data["learning_rate"] = lr
        if time_seconds is not None:
            data["time_seconds"] = time_seconds
        
        self.log("training_epoch", data)
    
    def log_evaluation(
        self,
        dataset: str,
        metrics: Dict[str, float],
        model_path: Optional[str] = None,
    ):
        """Log evaluation results."""
        data = {
            "dataset": dataset,
            "metrics": metrics,
        }
        if model_path is not None:
            data["model_path"] = model_path
        
        self.log("evaluation", data)
    
    def log_tracking(
        self,
        sequence: str,
        metrics: Dict[str, float],
        tracker_config: Optional[Dict] = None,
    ):
        """Log tracking results for a sequence."""
        data = {
            "sequence": sequence,
            "metrics": metrics,
        }
        if tracker_config is not None:
            data["tracker_config"] = tracker_config
        
        self.log("tracking", data)


class CSVLogger:
    """
    CSV logger for tabular metric tracking.
    
    Logs metrics in CSV format for easy import into spreadsheets
    and plotting tools.
    """
    
    def __init__(self, filepath: Union[str, Path]):
        """Initialize CSV logger with output file path."""
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._columns: Optional[List[str]] = None
    
    def log(self, row: Dict[str, Any]):
        """
        Log a row of data.
        
        Args:
            row: Dictionary mapping column names to values
        """
        with self._lock:
            # Add timestamp
            row = {"timestamp": datetime.now().isoformat(), **row}
            
            file_exists = self.filepath.exists()
            
            with open(self.filepath, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                
                # Write header if file is new or columns changed
                if not file_exists or self._columns != list(row.keys()):
                    if not file_exists:
                        writer.writeheader()
                    self._columns = list(row.keys())
                
                writer.writerow(row)
    
    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: Optional[float] = None,
        mAP50: Optional[float] = None,
        mAP50_95: Optional[float] = None,
        lr: Optional[float] = None,
        time_seconds: Optional[float] = None,
    ):
        """Log training epoch metrics."""
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
        }
        if val_loss is not None:
            row["val_loss"] = val_loss
        if mAP50 is not None:
            row["mAP50"] = mAP50
        if mAP50_95 is not None:
            row["mAP50_95"] = mAP50_95
        if lr is not None:
            row["lr"] = lr
        if time_seconds is not None:
            row["time_seconds"] = time_seconds
        
        self.log(row)
    
    def log_tracking_metrics(
        self,
        sequence: str,
        mota: float,
        idf1: float,
        idsw: int,
        frag: int,
        mt: int,
        ml: int,
        fp: int,
        fn: int,
        fps: float,
        tracker_name: Optional[str] = None,
    ):
        """Log tracking metrics for a sequence."""
        row = {
            "sequence": sequence,
            "MOTA": mota,
            "IDF1": idf1,
            "IDSW": idsw,
            "Frag": frag,
            "MT": mt,
            "ML": ml,
            "FP": fp,
            "FN": fn,
            "FPS": fps,
        }
        if tracker_name is not None:
            row["tracker"] = tracker_name
        
        self.log(row)


@dataclass
class MetricSummary:
    """
    Summary of metrics for reporting.
    Provides convenient methods for formatting and exporting.
    """
    
    name: str
    metrics: Dict[str, float]
    timestamp: str = ""
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_markdown_row(self, columns: List[str]) -> str:
        """Format as a Markdown table row."""
        values = [self.name]
        for col in columns:
            val = self.metrics.get(col, "N/A")
            if isinstance(val, float):
                values.append(f"{val:.4f}")
            else:
                values.append(str(val))
        return "| " + " | ".join(values) + " |"
    
    def __str__(self) -> str:
        lines = [f"=== {self.name} ==="]
        for key, value in self.metrics.items():
            if isinstance(value, float):
                lines.append(f"  {key}: {value:.4f}")
            else:
                lines.append(f"  {key}: {value}")
        return "\n".join(lines)
