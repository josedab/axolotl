"""Tests for the DashboardCallback class."""

from unittest.mock import MagicMock, patch

import pytest

from axolotl.dashboard.callback import DashboardCallback


class TestDashboardCallback:
    """Tests for DashboardCallback class."""

    @pytest.fixture
    def callback(self):
        """Create a DashboardCallback instance for testing."""
        return DashboardCallback(
            host="127.0.0.1",
            port=8888,
            max_history=1000,
        )

    def test_initialization(self, callback):
        """Test callback initializes correctly."""
        assert callback.host == "127.0.0.1"
        assert callback.port == 8888
        assert callback.collector.max_history == 1000
        assert callback.server is None
        assert not callback._server_started

    def test_on_train_begin_starts_server(self, callback):
        """Test that on_train_begin starts the dashboard server."""
        args = MagicMock()
        state = MagicMock()
        state.max_steps = 100
        control = MagicMock()

        with patch.object(callback, "server") as mock_server:
            # Mock the server creation
            callback.server = mock_server
            callback._server_started = False

            with patch(
                "axolotl.dashboard.callback.DashboardServer"
            ) as mock_server_class:
                mock_server_instance = MagicMock()
                mock_server_class.return_value = mock_server_instance

                callback.on_train_begin(args, state, control)

                mock_server_class.assert_called_once_with(
                    collector=callback.collector,
                    host="127.0.0.1",
                    port=8888,
                )
                mock_server_instance.start.assert_called_once_with(background=True)
                assert callback._server_started

    def test_on_train_begin_sets_max_steps(self, callback):
        """Test that on_train_begin sets max_steps in collector."""
        args = MagicMock()
        state = MagicMock()
        state.max_steps = 500
        control = MagicMock()

        with patch(
            "axolotl.dashboard.callback.DashboardServer"
        ) as mock_server_class:
            mock_server_instance = MagicMock()
            mock_server_class.return_value = mock_server_instance

            callback.on_train_begin(args, state, control)

            assert callback.collector.max_steps == 500

    def test_on_log_collects_metrics(self, callback):
        """Test that on_log collects training metrics."""
        args = MagicMock()
        state = MagicMock()
        state.global_step = 100
        state.epoch = 1.5
        control = MagicMock()
        logs = {
            "loss": 0.5,
            "learning_rate": 1e-4,
            "grad_norm": 1.0,
            "train_samples_per_second": 10.0,
            "eval_loss": 0.6,
        }

        with patch("torch.cuda.is_available", return_value=False):
            callback.on_log(args, state, control, logs=logs)

        assert len(callback.collector.metrics) == 1
        metrics = callback.collector.metrics[0]
        assert metrics.step == 100
        assert metrics.epoch == 1.5
        assert metrics.loss == 0.5
        assert metrics.learning_rate == 1e-4
        assert metrics.grad_norm == 1.0
        assert metrics.custom_metrics["eval_loss"] == 0.6

    def test_on_log_with_none_logs(self, callback):
        """Test that on_log handles None logs gracefully."""
        args = MagicMock()
        state = MagicMock()
        control = MagicMock()

        callback.on_log(args, state, control, logs=None)

        assert len(callback.collector.metrics) == 0

    def test_on_log_with_gpu_metrics(self, callback):
        """Test that on_log collects GPU metrics when available."""
        args = MagicMock()
        state = MagicMock()
        state.global_step = 50
        state.epoch = 0.5
        control = MagicMock()
        logs = {"loss": 1.0, "learning_rate": 1e-4}

        with patch("torch.cuda.is_available", return_value=True):
            with patch("torch.cuda.memory_allocated", return_value=8e9):
                with patch("torch.cuda.memory_reserved", return_value=10e9):
                    callback.on_log(args, state, control, logs=logs)

        metrics = callback.collector.metrics[0]
        assert metrics.gpu_memory_allocated == pytest.approx(8.0, rel=0.01)
        assert metrics.gpu_memory_reserved == pytest.approx(10.0, rel=0.01)

    def test_on_epoch_end_logs_message(self, callback):
        """Test that on_epoch_end logs a message."""
        args = MagicMock()
        state = MagicMock()
        state.epoch = 2.0
        control = MagicMock()

        callback.on_epoch_end(args, state, control)

        logs = callback.collector.get_logs()
        assert len(logs) == 1
        assert "Epoch 2.00 completed" in logs[0]["message"]

    def test_on_save_logs_message(self, callback):
        """Test that on_save logs a checkpoint message."""
        args = MagicMock()
        state = MagicMock()
        state.global_step = 1000
        control = MagicMock()

        callback.on_save(args, state, control)

        logs = callback.collector.get_logs()
        assert len(logs) == 1
        assert "Checkpoint saved at step 1000" in logs[0]["message"]

    def test_on_train_end_logs_message(self, callback):
        """Test that on_train_end logs a completion message."""
        args = MagicMock()
        state = MagicMock()
        state.global_step = 5000
        control = MagicMock()

        callback.on_train_end(args, state, control)

        logs = callback.collector.get_logs()
        assert len(logs) == 1
        assert "Training completed at step 5000" in logs[0]["message"]

    def test_shutdown(self, callback):
        """Test that shutdown stops the server."""
        callback.server = MagicMock()
        callback._server_started = True

        callback.shutdown()

        callback.server.stop.assert_called_once()
        assert not callback._server_started

    def test_get_gpu_utilization_without_pynvml(self, callback):
        """Test that _get_gpu_utilization returns 0 when pynvml is not available."""
        result = callback._get_gpu_utilization()

        # Should return 0 when pynvml is not available
        assert result == 0.0


class TestDashboardCallbackIntegration:
    """Integration tests for DashboardCallback."""

    @pytest.fixture
    def callback(self):
        """Create a DashboardCallback for integration testing."""
        return DashboardCallback(
            host="127.0.0.1",
            port=0,  # Use port 0 to get a random available port
            max_history=100,
        )

    def test_full_training_simulation(self, callback):
        """Test a full training simulation."""
        args = MagicMock()
        state = MagicMock()
        state.max_steps = 100
        control = MagicMock()

        # Simulate training start
        with patch(
            "axolotl.dashboard.callback.DashboardServer"
        ) as mock_server_class:
            mock_server_instance = MagicMock()
            mock_server_class.return_value = mock_server_instance

            callback.on_train_begin(args, state, control)

        # Simulate logging steps
        with patch("torch.cuda.is_available", return_value=False):
            for i in range(10):
                state.global_step = i * 10
                state.epoch = i * 0.1
                logs = {
                    "loss": 2.5 - (i * 0.1),
                    "learning_rate": 1e-4 * (1 - i * 0.01),
                }
                callback.on_log(args, state, control, logs=logs)

        # Simulate epoch end
        state.epoch = 1.0
        callback.on_epoch_end(args, state, control)

        # Simulate checkpoint save
        state.global_step = 50
        callback.on_save(args, state, control)

        # Simulate training end
        state.global_step = 100
        callback.on_train_end(args, state, control)

        # Verify metrics were collected
        assert len(callback.collector.metrics) == 10

        # Verify logs were recorded
        logs = callback.collector.get_logs()
        assert len(logs) >= 12  # 10 step logs + epoch + save + end

        # Verify summary
        summary = callback.collector.get_summary()
        assert summary.current_step == 90
        assert summary.max_steps == 100
