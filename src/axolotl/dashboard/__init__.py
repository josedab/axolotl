"""
Dashboard module for Axolotl training observability.

Provides a built-in web dashboard for monitoring training runs with real-time
metrics visualization without requiring external services.
"""

from axolotl.dashboard.callback import DashboardCallback
from axolotl.dashboard.collector import MetricsCollector, TrainingMetrics
from axolotl.dashboard.server import DashboardServer

__all__ = [
    "DashboardCallback",
    "DashboardServer",
    "MetricsCollector",
    "TrainingMetrics",
]
