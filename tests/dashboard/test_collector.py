"""Tests for the MetricsCollector class."""

import time

import pytest

from axolotl.dashboard.collector import MetricsCollector, TrainingMetrics


class TestTrainingMetrics:
    """Tests for TrainingMetrics dataclass."""

    def test_to_dict(self):
        """Test conversion to dictionary."""
        metrics = TrainingMetrics(
            timestamp=1234567890.0,
            step=100,
            epoch=1.5,
            loss=0.5,
            learning_rate=1e-4,
            grad_norm=1.0,
            samples_per_second=10.0,
            gpu_memory_allocated=8.0,
            gpu_memory_reserved=10.0,
            gpu_utilization=80.0,
            custom_metrics={"eval_loss": 0.6},
        )

        result = metrics.to_dict()

        assert result["step"] == 100
        assert result["epoch"] == 1.5
        assert result["loss"] == 0.5
        assert result["learning_rate"] == 1e-4
        assert result["custom_metrics"]["eval_loss"] == 0.6


class TestMetricsCollector:
    """Tests for MetricsCollector class."""

    @pytest.fixture
    def collector(self):
        """Create a MetricsCollector instance for testing."""
        return MetricsCollector(max_history=100)

    def test_initialization(self, collector):
        """Test collector initializes correctly."""
        assert collector.max_history == 100
        assert len(collector.metrics) == 0
        assert collector.max_steps == 0

    def test_log_metrics(self, collector):
        """Test logging metrics."""
        metrics = TrainingMetrics(
            timestamp=time.time(),
            step=1,
            epoch=0.1,
            loss=2.5,
            learning_rate=1e-4,
        )

        collector.log(metrics)

        assert len(collector.metrics) == 1
        assert collector.metrics[0].step == 1
        assert collector.metrics[0].loss == 2.5

    def test_log_multiple_metrics(self, collector):
        """Test logging multiple metrics."""
        for i in range(10):
            metrics = TrainingMetrics(
                timestamp=time.time(),
                step=i,
                epoch=i * 0.1,
                loss=2.5 - (i * 0.1),
                learning_rate=1e-4,
            )
            collector.log(metrics)

        assert len(collector.metrics) == 10

    def test_max_history_trimming(self):
        """Test that history is trimmed when exceeding max_history."""
        collector = MetricsCollector(max_history=5)

        for i in range(10):
            metrics = TrainingMetrics(
                timestamp=time.time(),
                step=i,
                epoch=i * 0.1,
                loss=2.5,
                learning_rate=1e-4,
            )
            collector.log(metrics)

        assert len(collector.metrics) == 5
        # Should have the last 5 metrics
        assert collector.metrics[0].step == 5
        assert collector.metrics[-1].step == 9

    def test_get_recent(self, collector):
        """Test getting recent metrics."""
        for i in range(20):
            metrics = TrainingMetrics(
                timestamp=time.time(),
                step=i,
                epoch=i * 0.1,
                loss=2.5,
                learning_rate=1e-4,
            )
            collector.log(metrics)

        recent = collector.get_recent(5)

        assert len(recent) == 5
        assert recent[0].step == 15
        assert recent[-1].step == 19

    def test_get_all(self, collector):
        """Test getting all metrics."""
        for i in range(5):
            metrics = TrainingMetrics(
                timestamp=time.time(),
                step=i,
                epoch=i * 0.1,
                loss=2.5,
                learning_rate=1e-4,
            )
            collector.log(metrics)

        all_metrics = collector.get_all()

        assert len(all_metrics) == 5
        # Should be a copy
        assert all_metrics is not collector.metrics

    def test_get_summary_empty(self, collector):
        """Test getting summary when no metrics logged."""
        summary = collector.get_summary()

        assert summary.current_step == 0
        assert summary.total_steps == 0

    def test_get_summary_with_metrics(self, collector):
        """Test getting summary with logged metrics."""
        collector.set_max_steps(100)

        for i in range(10):
            metrics = TrainingMetrics(
                timestamp=time.time(),
                step=i,
                epoch=i * 0.1,
                loss=2.5 - (i * 0.1),
                learning_rate=1e-4 * (1 - i * 0.05),
                samples_per_second=10.0,
                gpu_memory_allocated=8.0,
            )
            collector.log(metrics)

        summary = collector.get_summary()

        assert summary.current_step == 9
        assert summary.total_steps == 10
        assert summary.max_steps == 100
        assert summary.current_loss == pytest.approx(1.6, rel=0.01)

    def test_set_max_steps(self, collector):
        """Test setting max steps."""
        collector.set_max_steps(1000)

        assert collector.max_steps == 1000

    def test_set_config(self, collector):
        """Test setting and getting config."""
        config = {"model": "llama", "batch_size": 4}

        collector.set_config(config)
        retrieved = collector.get_config()

        assert retrieved == config
        # Should be a copy
        assert retrieved is not config

    def test_add_and_get_logs(self, collector):
        """Test adding and retrieving logs."""
        collector.add_log("info", "Training started")
        collector.add_log("warning", "Low memory")
        collector.add_log("error", "Checkpoint failed")

        logs = collector.get_logs()

        assert len(logs) == 3
        assert logs[0]["level"] == "info"
        assert logs[0]["message"] == "Training started"
        assert logs[2]["level"] == "error"

    def test_logs_trimming(self):
        """Test that logs are trimmed when exceeding max."""
        collector = MetricsCollector()
        collector._max_logs = 10

        for i in range(20):
            collector.add_log("info", f"Message {i}")

        logs = collector.get_logs()

        assert len(logs) == 10
        assert logs[0]["message"] == "Message 10"

    def test_clear(self, collector):
        """Test clearing all data."""
        for i in range(5):
            metrics = TrainingMetrics(
                timestamp=time.time(),
                step=i,
                epoch=i * 0.1,
                loss=2.5,
                learning_rate=1e-4,
            )
            collector.log(metrics)

        collector.add_log("info", "Test log")

        collector.clear()

        assert len(collector.metrics) == 0
        assert len(collector.get_logs()) == 0

    def test_thread_safety(self, collector):
        """Test thread safety with concurrent operations."""
        import threading

        def log_metrics():
            for i in range(100):
                metrics = TrainingMetrics(
                    timestamp=time.time(),
                    step=i,
                    epoch=i * 0.01,
                    loss=2.5,
                    learning_rate=1e-4,
                )
                collector.log(metrics)

        threads = [threading.Thread(target=log_metrics) for _ in range(5)]

        for thread in threads:
            thread.start()

        for thread in threads:
            thread.join()

        # All metrics should be logged
        assert len(collector.get_all()) == 100  # Only 100 due to max_history
