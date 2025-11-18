"""
Web server for the observability dashboard.

Provides REST API endpoints and WebSocket streaming for real-time metrics.
"""

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Optional

from axolotl.dashboard.collector import MetricsCollector

LOG = logging.getLogger("axolotl.dashboard.server")


class DashboardServer:
    """FastAPI-based server for the training dashboard."""

    def __init__(
        self,
        collector: MetricsCollector,
        host: str = "0.0.0.0",
        port: int = 8080,
    ):
        """
        Initialize the dashboard server.

        Args:
            collector: MetricsCollector instance to get metrics from
            host: Host to bind the server to
            port: Port to bind the server to
        """
        self.collector = collector
        self.host = host
        self.port = port
        self._server_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._app = None
        self._server = None

    def _create_app(self):
        """Create the FastAPI application."""
        try:
            from fastapi import FastAPI, WebSocket, WebSocketDisconnect
            from fastapi.responses import HTMLResponse, JSONResponse
        except ImportError as exc:
            raise ImportError(
                "Dashboard requires FastAPI. Install with: pip install axolotl[dashboard]"
            ) from exc

        app = FastAPI(
            title="Axolotl Training Dashboard",
            description="Real-time training metrics visualization",
            version="1.0.0",
        )

        collector = self.collector

        @app.get("/", response_class=HTMLResponse)
        async def root():
            """Serve the dashboard HTML."""
            return get_dashboard_html()

        @app.get("/api/metrics")
        async def get_metrics():
            """Get all metrics history."""
            metrics = collector.get_all()
            return JSONResponse([m.to_dict() for m in metrics])

        @app.get("/api/metrics/recent")
        async def get_recent_metrics(n: int = 100):
            """Get recent metrics."""
            metrics = collector.get_recent(n)
            return JSONResponse([m.to_dict() for m in metrics])

        @app.get("/api/summary")
        async def get_summary():
            """Get training summary."""
            summary = collector.get_summary()
            return JSONResponse(summary.to_dict())

        @app.get("/api/config")
        async def get_config():
            """Get training configuration."""
            return JSONResponse(collector.get_config())

        @app.get("/api/logs")
        async def get_logs(n: int = 100):
            """Get recent log messages."""
            return JSONResponse(collector.get_logs(n))

        @app.websocket("/ws")
        async def websocket_endpoint(websocket: WebSocket):
            """WebSocket endpoint for real-time metrics streaming."""
            await websocket.accept()

            try:
                last_step = -1
                while not self._stop_event.is_set():
                    # Get latest metrics
                    summary = collector.get_summary()
                    current_step = summary.current_step

                    # Only send if there are new metrics
                    if current_step > last_step:
                        metrics = collector.get_recent(1)
                        if metrics:
                            data = {
                                "type": "metrics",
                                "data": metrics[0].to_dict(),
                                "summary": summary.to_dict(),
                            }
                            await websocket.send_json(data)
                            last_step = current_step

                    await asyncio.sleep(1)
            except WebSocketDisconnect:
                LOG.debug("WebSocket client disconnected")
            except Exception as e:  # pylint: disable=broad-except
                LOG.debug("WebSocket error: %s", e)

        return app

    def start(self, background: bool = True) -> None:
        """
        Start the dashboard server.

        Args:
            background: If True, run in a background thread
        """
        if background:
            self._server_thread = threading.Thread(
                target=self._run_server, daemon=True, name="DashboardServer"
            )
            self._server_thread.start()
            LOG.info("Dashboard available at http://%s:%d", self.host, self.port)
        else:
            self._run_server()

    def _run_server(self) -> None:
        """Run the uvicorn server."""
        try:
            import uvicorn
        except ImportError as exc:
            raise ImportError(
                "Dashboard requires uvicorn. Install with: pip install axolotl[dashboard]"
            ) from exc

        self._app = self._create_app()

        config = uvicorn.Config(
            self._app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)

        # Run the server
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._server.serve())
        finally:
            loop.close()

    def stop(self) -> None:
        """Stop the dashboard server."""
        self._stop_event.set()
        if self._server:
            self._server.should_exit = True
        if self._server_thread and self._server_thread.is_alive():
            self._server_thread.join(timeout=5)
        LOG.info("Dashboard server stopped")


def get_dashboard_html() -> str:
    """
    Get the dashboard HTML content.

    Returns:
        HTML string for the dashboard
    """
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Axolotl Training Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: #0f172a;
            color: #e2e8f0;
            min-height: 100vh;
        }

        .header {
            background: #1e293b;
            padding: 1rem 2rem;
            border-bottom: 1px solid #334155;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .header h1 {
            font-size: 1.5rem;
            font-weight: 600;
            color: #f8fafc;
        }

        .status {
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .status-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #22c55e;
            animation: pulse 2s infinite;
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }

        .container {
            padding: 1.5rem;
            max-width: 1400px;
            margin: 0 auto;
        }

        .summary-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
        }

        .summary-card {
            background: #1e293b;
            border-radius: 8px;
            padding: 1rem;
            border: 1px solid #334155;
        }

        .summary-card .label {
            font-size: 0.75rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.5rem;
        }

        .summary-card .value {
            font-size: 1.5rem;
            font-weight: 600;
            color: #f8fafc;
        }

        .charts-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
        }

        .chart-card {
            background: #1e293b;
            border-radius: 8px;
            padding: 1rem;
            border: 1px solid #334155;
        }

        .chart-card h3 {
            font-size: 0.875rem;
            font-weight: 500;
            color: #94a3b8;
            margin-bottom: 1rem;
        }

        .chart-container {
            height: 200px;
        }

        .logs-card {
            background: #1e293b;
            border-radius: 8px;
            padding: 1rem;
            border: 1px solid #334155;
        }

        .logs-card h3 {
            font-size: 0.875rem;
            font-weight: 500;
            color: #94a3b8;
            margin-bottom: 1rem;
        }

        .logs-container {
            max-height: 200px;
            overflow-y: auto;
            font-family: 'Fira Code', 'Monaco', monospace;
            font-size: 0.75rem;
        }

        .log-entry {
            padding: 0.25rem 0;
            border-bottom: 1px solid #334155;
        }

        .log-entry:last-child {
            border-bottom: none;
        }

        .log-time {
            color: #64748b;
        }

        .log-level-info { color: #3b82f6; }
        .log-level-warning { color: #f59e0b; }
        .log-level-error { color: #ef4444; }

        .progress-bar {
            width: 100%;
            height: 6px;
            background: #334155;
            border-radius: 3px;
            overflow: hidden;
            margin-top: 0.5rem;
        }

        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #3b82f6, #8b5cf6);
            transition: width 0.3s ease;
        }

        @media (max-width: 768px) {
            .charts-grid {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <header class="header">
        <h1>Axolotl Training Dashboard</h1>
        <div class="status">
            <div class="status-dot" id="statusDot"></div>
            <span id="statusText">Connecting...</span>
        </div>
    </header>

    <div class="container">
        <div class="summary-grid">
            <div class="summary-card">
                <div class="label">Current Step</div>
                <div class="value" id="currentStep">0</div>
                <div class="progress-bar">
                    <div class="progress-fill" id="progressBar" style="width: 0%"></div>
                </div>
            </div>
            <div class="summary-card">
                <div class="label">Epoch</div>
                <div class="value" id="currentEpoch">0.00</div>
            </div>
            <div class="summary-card">
                <div class="label">Loss</div>
                <div class="value" id="currentLoss">-</div>
            </div>
            <div class="summary-card">
                <div class="label">Learning Rate</div>
                <div class="value" id="currentLR">-</div>
            </div>
            <div class="summary-card">
                <div class="label">Samples/sec</div>
                <div class="value" id="samplesPerSec">-</div>
            </div>
            <div class="summary-card">
                <div class="label">GPU Memory (GB)</div>
                <div class="value" id="gpuMemory">-</div>
            </div>
        </div>

        <div class="charts-grid">
            <div class="chart-card">
                <h3>Loss</h3>
                <div class="chart-container">
                    <canvas id="lossChart"></canvas>
                </div>
            </div>
            <div class="chart-card">
                <h3>Learning Rate</h3>
                <div class="chart-container">
                    <canvas id="lrChart"></canvas>
                </div>
            </div>
            <div class="chart-card">
                <h3>GPU Memory (GB)</h3>
                <div class="chart-container">
                    <canvas id="memoryChart"></canvas>
                </div>
            </div>
            <div class="chart-card">
                <h3>Throughput (samples/sec)</h3>
                <div class="chart-container">
                    <canvas id="throughputChart"></canvas>
                </div>
            </div>
        </div>

        <div class="logs-card">
            <h3>Training Logs</h3>
            <div class="logs-container" id="logsContainer">
                <div class="log-entry">Waiting for logs...</div>
            </div>
        </div>
    </div>

    <script>
        // Chart configuration
        const chartOptions = {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 0 },
            scales: {
                x: {
                    display: true,
                    grid: { color: '#334155' },
                    ticks: { color: '#94a3b8', maxTicksLimit: 6 }
                },
                y: {
                    display: true,
                    grid: { color: '#334155' },
                    ticks: { color: '#94a3b8' }
                }
            },
            plugins: {
                legend: { display: false }
            }
        };

        // Initialize charts
        const lossChart = new Chart(document.getElementById('lossChart'), {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    data: [],
                    borderColor: '#8b5cf6',
                    backgroundColor: 'rgba(139, 92, 246, 0.1)',
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0
                }]
            },
            options: chartOptions
        });

        const lrChart = new Chart(document.getElementById('lrChart'), {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    data: [],
                    borderColor: '#22c55e',
                    backgroundColor: 'rgba(34, 197, 94, 0.1)',
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0
                }]
            },
            options: chartOptions
        });

        const memoryChart = new Chart(document.getElementById('memoryChart'), {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    data: [],
                    borderColor: '#f59e0b',
                    backgroundColor: 'rgba(245, 158, 11, 0.1)',
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0
                }]
            },
            options: chartOptions
        });

        const throughputChart = new Chart(document.getElementById('throughputChart'), {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    data: [],
                    borderColor: '#3b82f6',
                    backgroundColor: 'rgba(59, 130, 246, 0.1)',
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0
                }]
            },
            options: chartOptions
        });

        // Metrics data store
        const metricsData = {
            steps: [],
            loss: [],
            lr: [],
            memory: [],
            throughput: []
        };

        const MAX_POINTS = 100;

        function updateCharts(metrics) {
            // Add new data point
            metricsData.steps.push(metrics.step);
            metricsData.loss.push(metrics.loss);
            metricsData.lr.push(metrics.learning_rate);
            metricsData.memory.push(metrics.gpu_memory_allocated);
            metricsData.throughput.push(metrics.samples_per_second);

            // Trim to max points
            if (metricsData.steps.length > MAX_POINTS) {
                metricsData.steps.shift();
                metricsData.loss.shift();
                metricsData.lr.shift();
                metricsData.memory.shift();
                metricsData.throughput.shift();
            }

            // Update charts
            lossChart.data.labels = metricsData.steps;
            lossChart.data.datasets[0].data = metricsData.loss;
            lossChart.update('none');

            lrChart.data.labels = metricsData.steps;
            lrChart.data.datasets[0].data = metricsData.lr;
            lrChart.update('none');

            memoryChart.data.labels = metricsData.steps;
            memoryChart.data.datasets[0].data = metricsData.memory;
            memoryChart.update('none');

            throughputChart.data.labels = metricsData.steps;
            throughputChart.data.datasets[0].data = metricsData.throughput;
            throughputChart.update('none');
        }

        function updateSummary(summary) {
            document.getElementById('currentStep').textContent =
                summary.max_steps > 0 ? `${summary.current_step} / ${summary.max_steps}` : summary.current_step;
            document.getElementById('currentEpoch').textContent = summary.current_epoch.toFixed(2);
            document.getElementById('currentLoss').textContent = summary.current_loss.toFixed(4);
            document.getElementById('currentLR').textContent = summary.current_lr.toExponential(2);
            document.getElementById('samplesPerSec').textContent = summary.samples_per_second.toFixed(1);
            document.getElementById('gpuMemory').textContent = summary.gpu_memory_gb.toFixed(2);

            // Update progress bar
            if (summary.max_steps > 0) {
                const progress = (summary.current_step / summary.max_steps) * 100;
                document.getElementById('progressBar').style.width = `${progress}%`;
            }
        }

        function formatTime(timestamp) {
            return new Date(timestamp * 1000).toLocaleTimeString();
        }

        function addLogEntry(log) {
            const container = document.getElementById('logsContainer');
            if (container.children.length === 1 && container.children[0].textContent === 'Waiting for logs...') {
                container.innerHTML = '';
            }

            const entry = document.createElement('div');
            entry.className = 'log-entry';
            entry.innerHTML = `
                <span class="log-time">${formatTime(log.timestamp)}</span>
                <span class="log-level-${log.level}">[${log.level.toUpperCase()}]</span>
                ${log.message}
            `;
            container.appendChild(entry);
            container.scrollTop = container.scrollHeight;

            // Keep only last 100 entries
            while (container.children.length > 100) {
                container.removeChild(container.firstChild);
            }
        }

        // WebSocket connection
        let ws = null;
        let reconnectAttempts = 0;
        const maxReconnectAttempts = 10;

        function connect() {
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            ws = new WebSocket(`${protocol}//${window.location.host}/ws`);

            ws.onopen = () => {
                document.getElementById('statusText').textContent = 'Connected';
                document.getElementById('statusDot').style.background = '#22c55e';
                reconnectAttempts = 0;

                // Load initial data
                fetch('/api/metrics')
                    .then(r => r.json())
                    .then(data => {
                        data.slice(-MAX_POINTS).forEach(m => updateCharts(m));
                    });

                fetch('/api/logs')
                    .then(r => r.json())
                    .then(data => {
                        data.forEach(log => addLogEntry(log));
                    });
            };

            ws.onmessage = (event) => {
                const msg = JSON.parse(event.data);
                if (msg.type === 'metrics') {
                    updateCharts(msg.data);
                    updateSummary(msg.summary);
                }
            };

            ws.onclose = () => {
                document.getElementById('statusText').textContent = 'Disconnected';
                document.getElementById('statusDot').style.background = '#ef4444';

                if (reconnectAttempts < maxReconnectAttempts) {
                    reconnectAttempts++;
                    setTimeout(connect, 2000);
                }
            };

            ws.onerror = () => {
                ws.close();
            };
        }

        // Start connection
        connect();
    </script>
</body>
</html>"""
