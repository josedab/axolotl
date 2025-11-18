"""
Metrics collection for the observability dashboard.

This module provides data structures and collectors for training metrics
that are displayed in the dashboard.
"""

import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class TrainingMetrics:
    """Container for training metrics at a specific step."""

    timestamp: float
    step: int
    epoch: float
    loss: float
    learning_rate: float
    grad_norm: Optional[float] = None
    samples_per_second: float = 0.0
    gpu_memory_allocated: float = 0.0  # GB
    gpu_memory_reserved: float = 0.0  # GB
    gpu_utilization: float = 0.0  # %
    custom_metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert metrics to dictionary for JSON serialization."""
        return asdict(self)


@dataclass
class TrainingSummary:
    """Summary of current training state."""

    current_step: int = 0
    current_epoch: float = 0.0
    current_loss: float = 0.0
    current_lr: float = 0.0
    samples_per_second: float = 0.0
    gpu_memory_gb: float = 0.0
    total_steps: int = 0
    max_steps: int = 0
    start_time: float = 0.0
    elapsed_time: float = 0.0
    estimated_remaining: float = 0.0

    def to_dict(self) -> dict:
        """Convert summary to dictionary for JSON serialization."""
        return asdict(self)


class MetricsCollector:
    """Collects and stores training metrics for the dashboard."""

    def __init__(self, max_history: int = 10000):
        """
        Initialize the metrics collector.

        Args:
            max_history: Maximum number of metrics to keep in history
        """
        self.metrics: list[TrainingMetrics] = []
        self.max_history = max_history
        self.max_steps = 0
        self.start_time = time.time()
        self._lock = threading.Lock()
        self._config: dict = {}
        self._logs: list[dict] = []
        self._max_logs = 1000

    def log(self, metrics: TrainingMetrics) -> None:
        """
        Log a new metrics entry.

        Args:
            metrics: The training metrics to log
        """
        with self._lock:
            self.metrics.append(metrics)

            # Trim history to avoid memory issues
            if len(self.metrics) > self.max_history:
                self.metrics = self.metrics[-self.max_history :]

    def get_recent(self, n: int = 100) -> list[TrainingMetrics]:
        """
        Get the most recent metrics.

        Args:
            n: Number of recent metrics to return

        Returns:
            List of recent TrainingMetrics
        """
        with self._lock:
            return self.metrics[-n:]

    def get_all(self) -> list[TrainingMetrics]:
        """
        Get all metrics in history.

        Returns:
            List of all TrainingMetrics
        """
        with self._lock:
            return self.metrics.copy()

    def get_summary(self) -> TrainingSummary:
        """
        Get a summary of the current training state.

        Returns:
            TrainingSummary with current training information
        """
        with self._lock:
            if not self.metrics:
                return TrainingSummary(
                    start_time=self.start_time,
                    elapsed_time=time.time() - self.start_time,
                    max_steps=self.max_steps,
                )

            latest = self.metrics[-1]
            elapsed = time.time() - self.start_time

            # Estimate remaining time
            if latest.step > 0 and self.max_steps > 0:
                steps_per_second = latest.step / elapsed if elapsed > 0 else 0
                remaining_steps = self.max_steps - latest.step
                estimated_remaining = (
                    remaining_steps / steps_per_second if steps_per_second > 0 else 0
                )
            else:
                estimated_remaining = 0

            return TrainingSummary(
                current_step=latest.step,
                current_epoch=latest.epoch,
                current_loss=latest.loss,
                current_lr=latest.learning_rate,
                samples_per_second=latest.samples_per_second,
                gpu_memory_gb=latest.gpu_memory_allocated,
                total_steps=len(self.metrics),
                max_steps=self.max_steps,
                start_time=self.start_time,
                elapsed_time=elapsed,
                estimated_remaining=estimated_remaining,
            )

    def set_max_steps(self, max_steps: int) -> None:
        """
        Set the maximum number of training steps.

        Args:
            max_steps: Total number of training steps
        """
        with self._lock:
            self.max_steps = max_steps

    def set_config(self, config: dict) -> None:
        """
        Store the training configuration.

        Args:
            config: Training configuration dictionary
        """
        with self._lock:
            self._config = config

    def get_config(self) -> dict:
        """
        Get the training configuration.

        Returns:
            Training configuration dictionary
        """
        with self._lock:
            return self._config.copy()

    def add_log(self, level: str, message: str) -> None:
        """
        Add a log message.

        Args:
            level: Log level (info, warning, error)
            message: Log message
        """
        with self._lock:
            self._logs.append(
                {"timestamp": time.time(), "level": level, "message": message}
            )

            # Trim logs
            if len(self._logs) > self._max_logs:
                self._logs = self._logs[-self._max_logs :]

    def get_logs(self, n: int = 100) -> list[dict]:
        """
        Get recent log messages.

        Args:
            n: Number of log messages to return

        Returns:
            List of log dictionaries
        """
        with self._lock:
            return self._logs[-n:]

    def clear(self) -> None:
        """Clear all collected metrics and logs."""
        with self._lock:
            self.metrics = []
            self._logs = []
            self.start_time = time.time()
