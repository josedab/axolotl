"""
Trainer callback for the observability dashboard.

This callback collects training metrics and sends them to the dashboard.
"""

import logging
import time
from typing import Optional

from transformers import TrainerCallback, TrainerControl, TrainerState
from transformers.training_args import TrainingArguments

from axolotl.dashboard.collector import MetricsCollector, TrainingMetrics
from axolotl.dashboard.server import DashboardServer

LOG = logging.getLogger("axolotl.dashboard.callback")


class DashboardCallback(TrainerCallback):
    """
    Trainer callback to collect metrics for the observability dashboard.

    This callback starts a web server and collects metrics during training,
    making them available through a real-time dashboard.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        max_history: int = 10000,
    ):
        """
        Initialize the dashboard callback.

        Args:
            host: Host to bind the dashboard server to
            port: Port to bind the dashboard server to
            max_history: Maximum number of metrics to keep in history
        """
        self.host = host
        self.port = port
        self.collector = MetricsCollector(max_history=max_history)
        self.server: Optional[DashboardServer] = None
        self._server_started = False

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        """Called at the beginning of training."""
        # Start the dashboard server
        if not self._server_started:
            self.server = DashboardServer(
                collector=self.collector,
                host=self.host,
                port=self.port,
            )
            self.server.start(background=True)
            self._server_started = True

            LOG.info("Dashboard started at http://%s:%d", self.host, self.port)

        # Set max steps
        if state.max_steps:
            self.collector.set_max_steps(state.max_steps)

        # Log training start
        self.collector.add_log("info", "Training started")

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Optional[dict] = None,
        **kwargs,
    ):
        """Called when logging metrics."""
        if logs is None:
            return

        # Get GPU metrics
        gpu_memory = 0.0
        gpu_reserved = 0.0
        gpu_util = 0.0

        try:
            import torch

            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_allocated() / 1e9
                gpu_reserved = torch.cuda.memory_reserved() / 1e9
                gpu_util = self._get_gpu_utilization()
        except Exception:  # pylint: disable=broad-except
            pass

        # Extract standard metrics
        loss = logs.get("loss", 0.0)
        learning_rate = logs.get("learning_rate", 0.0)
        grad_norm = logs.get("grad_norm")
        samples_per_second = logs.get(
            "train_samples_per_second", logs.get("samples_per_second", 0.0)
        )

        # Build custom metrics (everything else)
        standard_keys = {
            "loss",
            "learning_rate",
            "grad_norm",
            "train_samples_per_second",
            "samples_per_second",
            "epoch",
            "step",
            "total_flos",
            "train_loss",
            "train_runtime",
            "train_steps_per_second",
        }
        custom_metrics = {k: v for k, v in logs.items() if k not in standard_keys}

        # Create metrics entry
        metrics = TrainingMetrics(
            timestamp=time.time(),
            step=state.global_step,
            epoch=state.epoch or 0.0,
            loss=loss,
            learning_rate=learning_rate,
            grad_norm=grad_norm,
            samples_per_second=samples_per_second,
            gpu_memory_allocated=gpu_memory,
            gpu_memory_reserved=gpu_reserved,
            gpu_utilization=gpu_util,
            custom_metrics=custom_metrics,
        )

        self.collector.log(metrics)

        # Add log message for significant events
        if loss > 0:
            self.collector.add_log(
                "info",
                f"Step {state.global_step}: loss={loss:.4f}, lr={learning_rate:.2e}",
            )

    def on_epoch_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        """Called at the end of an epoch."""
        epoch = state.epoch or 0.0
        self.collector.add_log("info", f"Epoch {epoch:.2f} completed")

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        """Called when saving a checkpoint."""
        self.collector.add_log(
            "info", f"Checkpoint saved at step {state.global_step}"
        )

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        """Called at the end of training."""
        self.collector.add_log(
            "info",
            f"Training completed at step {state.global_step}",
        )

        # Keep server running for a bit to allow viewing final results
        LOG.info(
            "Training complete. Dashboard will remain available at http://%s:%d",
            self.host,
            self.port,
        )

    def _get_gpu_utilization(self) -> float:
        """
        Get GPU utilization percentage using pynvml.

        Returns:
            GPU utilization as a percentage (0-100)
        """
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            return float(util.gpu)
        except Exception:  # pylint: disable=broad-except
            return 0.0

    def shutdown(self) -> None:
        """Shutdown the dashboard server."""
        if self.server:
            self.server.stop()
            self._server_started = False
