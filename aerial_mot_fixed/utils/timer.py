"""
Timer Utilities for Aerial MOT
Provides timing and performance measurement tools.
"""

import time
from typing import Optional, Dict, List
from collections import deque
import threading


class Timer:
    """
    A flexible timer for measuring code execution time.
    
    This timer supports multiple timing modes: one-shot measurements,
    cumulative timing for repeated operations, and context manager usage
    for clean timing of code blocks.
    
    The timer stores timing history for statistical analysis and can
    compute averages, standard deviations, and other metrics.
    
    Example usage:
        # Context manager (recommended)
        with Timer("inference") as t:
            results = model(image)
        print(f"Inference took {t.elapsed:.3f}s")
        
        # Manual start/stop
        timer = Timer("training")
        timer.start()
        train_step()
        timer.stop()
        print(f"Training step: {timer.elapsed:.3f}s")
        
        # Cumulative timing
        timer = Timer("batch_processing")
        for batch in data_loader:
            timer.start()
            process(batch)
            timer.stop()
        print(f"Total time: {timer.total:.3f}s, Avg: {timer.average:.3f}s")
    """
    
    def __init__(
        self,
        name: str = "timer",
        max_history: int = 1000,
        verbose: bool = False
    ):
        """
        Initialize the timer.
        
        Args:
            name: Descriptive name for the timer (used in logging)
            max_history: Maximum number of timing records to keep
            verbose: If True, print timing information on each stop
        """
        self.name = name
        self.verbose = verbose
        
        # Timing state
        self._start_time: Optional[float] = None
        self._elapsed: float = 0.0
        
        # Cumulative statistics
        self._total: float = 0.0
        self._count: int = 0
        self._history: deque = deque(maxlen=max_history)
        
        # Thread safety
        self._lock = threading.Lock()
    
    def start(self) -> "Timer":
        """
        Start the timer.
        
        Returns self for method chaining.
        """
        with self._lock:
            self._start_time = time.perf_counter()
        return self
    
    def stop(self) -> float:
        """
        Stop the timer and record elapsed time.
        
        Returns:
            Elapsed time in seconds since start was called
        
        Raises:
            RuntimeError: If timer was not started
        """
        with self._lock:
            if self._start_time is None:
                raise RuntimeError(f"Timer '{self.name}' was not started")
            
            self._elapsed = time.perf_counter() - self._start_time
            self._start_time = None
            
            # Update cumulative statistics
            self._total += self._elapsed
            self._count += 1
            self._history.append(self._elapsed)
            
            if self.verbose:
                print(f"[{self.name}] Elapsed: {self._elapsed:.4f}s")
            
            return self._elapsed
    
    def reset(self):
        """Reset all timing statistics."""
        with self._lock:
            self._start_time = None
            self._elapsed = 0.0
            self._total = 0.0
            self._count = 0
            self._history.clear()
    
    @property
    def elapsed(self) -> float:
        """Get the most recent elapsed time."""
        return self._elapsed
    
    @property
    def total(self) -> float:
        """Get the cumulative total time."""
        return self._total
    
    @property
    def count(self) -> int:
        """Get the number of timing measurements."""
        return self._count
    
    @property
    def average(self) -> float:
        """Get the average elapsed time."""
        if self._count == 0:
            return 0.0
        return self._total / self._count
    
    @property
    def fps(self) -> float:
        """Get frames per second based on average time."""
        avg = self.average
        if avg <= 0:
            return 0.0
        return 1.0 / avg
    
    def get_stats(self) -> Dict[str, float]:
        """
        Get comprehensive timing statistics.
        
        Returns:
            Dictionary containing total, count, average, min, max, and std
        """
        import numpy as np
        
        with self._lock:
            history = list(self._history)
        
        if not history:
            return {
                "total": 0.0,
                "count": 0,
                "average": 0.0,
                "min": 0.0,
                "max": 0.0,
                "std": 0.0,
                "fps": 0.0,
            }
        
        arr = np.array(history)
        return {
            "total": self._total,
            "count": self._count,
            "average": float(np.mean(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "std": float(np.std(arr)),
            "fps": 1.0 / float(np.mean(arr)) if np.mean(arr) > 0 else 0.0,
        }
    
    def __enter__(self) -> "Timer":
        """Context manager entry: start timing."""
        self.start()
        return self
    
    def __exit__(self, *args):
        """Context manager exit: stop timing."""
        self.stop()
    
    def __repr__(self) -> str:
        return f"Timer('{self.name}', count={self._count}, avg={self.average:.4f}s)"


class FPSCounter:
    """
    Real-time FPS (Frames Per Second) counter.
    
    This class maintains a sliding window of frame timestamps to compute
    a smoothed FPS estimate, which is more stable than measuring individual
    frame times. This is useful for real-time applications where you want
    to display current performance.
    
    The FPS is computed as the number of frames in the window divided by
    the time span, giving a reliable estimate even with variable frame times.
    
    Example usage:
        fps_counter = FPSCounter(window_size=30)
        
        while running:
            fps_counter.tick()
            process_frame()
            print(f"FPS: {fps_counter.fps:.1f}")
    """
    
    def __init__(self, window_size: int = 30):
        """
        Initialize the FPS counter.
        
        Args:
            window_size: Number of frames to use for FPS calculation.
                        Larger values give more stable readings but respond
                        slower to changes.
        """
        self.window_size = window_size
        self._timestamps: deque = deque(maxlen=window_size)
        self._lock = threading.Lock()
    
    def tick(self) -> float:
        """
        Record a frame and return current FPS.
        
        Call this method once per frame. The FPS is computed based on
        the timestamps of recent frames.
        
        Returns:
            Current FPS estimate
        """
        current_time = time.perf_counter()
        
        with self._lock:
            self._timestamps.append(current_time)
            return self._compute_fps()
    
    def _compute_fps(self) -> float:
        """Compute FPS from timestamp history."""
        if len(self._timestamps) < 2:
            return 0.0
        
        time_span = self._timestamps[-1] - self._timestamps[0]
        if time_span <= 0:
            return 0.0
        
        # FPS = (number of intervals) / time_span
        # Number of intervals = len - 1 (between len timestamps)
        return (len(self._timestamps) - 1) / time_span
    
    @property
    def fps(self) -> float:
        """Get current FPS estimate."""
        with self._lock:
            return self._compute_fps()
    
    def reset(self):
        """Reset the FPS counter."""
        with self._lock:
            self._timestamps.clear()
    
    def __repr__(self) -> str:
        return f"FPSCounter(window={self.window_size}, fps={self.fps:.1f})"


class MultiTimer:
    """
    Manager for multiple named timers.
    
    This class provides a convenient way to manage multiple timers for
    profiling different parts of a pipeline. Each timer is identified by
    a unique name and can be accessed using dictionary-like syntax.
    
    Example usage:
        timers = MultiTimer()
        
        with timers["preprocess"]:
            preprocess_image()
        
        with timers["inference"]:
            model(image)
        
        with timers["postprocess"]:
            postprocess_results()
        
        print(timers.summary())
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize the multi-timer.
        
        Args:
            verbose: If True, print timing info for each timer stop
        """
        self.verbose = verbose
        self._timers: Dict[str, Timer] = {}
        self._lock = threading.Lock()
    
    def __getitem__(self, name: str) -> Timer:
        """
        Get or create a timer by name.
        
        Args:
            name: Timer name
        
        Returns:
            Timer instance
        """
        with self._lock:
            if name not in self._timers:
                self._timers[name] = Timer(name, verbose=self.verbose)
            return self._timers[name]
    
    def get_timer(self, name: str) -> Timer:
        """Get or create a timer by name."""
        return self[name]
    
    def reset_all(self):
        """Reset all timers."""
        with self._lock:
            for timer in self._timers.values():
                timer.reset()
    
    def summary(self) -> str:
        """
        Get a formatted summary of all timers.
        
        Returns:
            Multi-line string with timing statistics for each timer
        """
        lines = ["=" * 50, "Timing Summary", "=" * 50]
        
        with self._lock:
            total_time = sum(t.total for t in self._timers.values())
            
            for name, timer in sorted(self._timers.items()):
                stats = timer.get_stats()
                pct = (timer.total / total_time * 100) if total_time > 0 else 0
                lines.append(
                    f"  {name:20s}: "
                    f"avg={stats['average']*1000:7.2f}ms, "
                    f"total={timer.total:7.3f}s ({pct:5.1f}%), "
                    f"count={timer.count}"
                )
            
            lines.append("-" * 50)
            lines.append(f"  {'TOTAL':20s}: {total_time:.3f}s")
        
        return "\n".join(lines)
    
    def to_dict(self) -> Dict[str, Dict[str, float]]:
        """
        Export all timer statistics as a dictionary.
        
        Returns:
            Nested dictionary with timer names as keys and stats as values
        """
        with self._lock:
            return {name: timer.get_stats() for name, timer in self._timers.items()}
    
    def __repr__(self) -> str:
        return f"MultiTimer({list(self._timers.keys())})"
