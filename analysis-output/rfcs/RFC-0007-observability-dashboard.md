# RFC-0007: Built-in Observability Dashboard

**Status:** Draft
**Author:** Codebase Analysis
**Created:** 2025-11-18
**Commit:** f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71

## Summary

Add a built-in web dashboard for monitoring training runs, providing real-time metrics visualization without requiring external services like WandB or TensorBoard.

## Motivation

Currently, monitoring Axolotl training requires external services:

1. **WandB:** Requires account, sends data to cloud
2. **TensorBoard:** Requires separate process, basic UI
3. **Console logs:** Hard to interpret, no visualization

### User Pain Points

1. **Privacy:** Some users can't send data to external services
2. **Setup overhead:** Configuring external monitoring adds friction
3. **Resource usage:** TensorBoard consumes additional resources
4. **Limited metrics:** Console shows basic metrics only

### Goal

```bash
axolotl train config.yml --dashboard
# Opens http://localhost:8080 with real-time training metrics
```

## Detailed Design

### Architecture

```
┌─────────────────────────────────────────┐
│         Axolotl Training Process        │
│  ┌─────────────────────────────────┐    │
│  │     MetricsCollector            │    │
│  │  - Loss, LR, grad_norm          │    │
│  │  - GPU memory, throughput       │    │
│  │  - Custom metrics               │    │
│  └──────────────┬──────────────────┘    │
│                 │                        │
│                 ▼                        │
│  ┌─────────────────────────────────┐    │
│  │     MetricsServer (FastAPI)     │    │
│  │  - WebSocket for real-time      │    │
│  │  - REST for history             │    │
│  │  - Static file serving          │    │
│  └──────────────┬──────────────────┘    │
└─────────────────┼───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│         Dashboard UI (React)            │
│  - Real-time charts                     │
│  - Training progress                    │
│  - System metrics                       │
│  - Log viewer                           │
└─────────────────────────────────────────┘
```

### Metrics Collection

```python
# src/axolotl/dashboard/collector.py

from dataclasses import dataclass
from typing import Optional
import time

@dataclass
class TrainingMetrics:
    timestamp: float
    step: int
    epoch: float
    loss: float
    learning_rate: float
    grad_norm: Optional[float]
    samples_per_second: float
    gpu_memory_allocated: float  # GB
    gpu_memory_reserved: float   # GB
    gpu_utilization: float       # %
    custom_metrics: dict

class MetricsCollector:
    """Collects and stores training metrics."""

    def __init__(self, max_history: int = 10000):
        self.metrics: list[TrainingMetrics] = []
        self.max_history = max_history

    def log(self, metrics: TrainingMetrics):
        self.metrics.append(metrics)

        # Trim history
        if len(self.metrics) > self.max_history:
            self.metrics = self.metrics[-self.max_history:]

    def get_recent(self, n: int = 100) -> list[TrainingMetrics]:
        return self.metrics[-n:]

    def get_summary(self) -> dict:
        if not self.metrics:
            return {}

        latest = self.metrics[-1]
        return {
            "current_step": latest.step,
            "current_epoch": latest.epoch,
            "current_loss": latest.loss,
            "current_lr": latest.learning_rate,
            "samples_per_second": latest.samples_per_second,
            "gpu_memory_gb": latest.gpu_memory_allocated,
            "total_steps": len(self.metrics),
        }
```

### Metrics Server

```python
# src/axolotl/dashboard/server.py

from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles
import asyncio

app = FastAPI()

# Serve React build
app.mount("/static", StaticFiles(directory="dashboard/build"), name="static")

@app.get("/api/metrics")
async def get_metrics():
    """Get all metrics history."""
    return collector.metrics

@app.get("/api/summary")
async def get_summary():
    """Get training summary."""
    return collector.get_summary()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Real-time metrics streaming."""
    await websocket.accept()

    try:
        while True:
            # Send latest metrics
            if collector.metrics:
                await websocket.send_json(
                    collector.metrics[-1].__dict__
                )
            await asyncio.sleep(1)
    except:
        pass

def start_server(port: int = 8080):
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=port)
```

### Dashboard Callback

```python
# src/axolotl/dashboard/callback.py

from transformers import TrainerCallback
import torch

class DashboardCallback(TrainerCallback):
    """Trainer callback to collect metrics for dashboard."""

    def __init__(self, collector: MetricsCollector):
        self.collector = collector

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return

        # Get GPU metrics
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated() / 1e9
            gpu_reserved = torch.cuda.memory_reserved() / 1e9
            # GPU utilization requires pynvml
            gpu_util = self._get_gpu_utilization()
        else:
            gpu_memory = gpu_reserved = gpu_util = 0

        metrics = TrainingMetrics(
            timestamp=time.time(),
            step=state.global_step,
            epoch=state.epoch,
            loss=logs.get("loss", 0),
            learning_rate=logs.get("learning_rate", 0),
            grad_norm=logs.get("grad_norm"),
            samples_per_second=logs.get("train_samples_per_second", 0),
            gpu_memory_allocated=gpu_memory,
            gpu_memory_reserved=gpu_reserved,
            gpu_utilization=gpu_util,
            custom_metrics={
                k: v for k, v in logs.items()
                if k not in ["loss", "learning_rate", "grad_norm"]
            },
        )

        self.collector.log(metrics)
```

### Dashboard UI

```tsx
// dashboard/src/App.tsx

import React, { useEffect, useState } from 'react';
import { LineChart, Line, XAxis, YAxis, Tooltip } from 'recharts';

function App() {
  const [metrics, setMetrics] = useState([]);
  const [summary, setSummary] = useState({});

  useEffect(() => {
    // WebSocket connection for real-time updates
    const ws = new WebSocket('ws://localhost:8080/ws');

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      setMetrics(prev => [...prev.slice(-100), data]);
    };

    return () => ws.close();
  }, []);

  return (
    <div className="dashboard">
      <header>
        <h1>Axolotl Training Dashboard</h1>
        <div className="summary">
          <span>Step: {summary.current_step}</span>
          <span>Epoch: {summary.current_epoch?.toFixed(2)}</span>
          <span>Loss: {summary.current_loss?.toFixed(4)}</span>
        </div>
      </header>

      <div className="charts">
        <div className="chart">
          <h3>Loss</h3>
          <LineChart width={600} height={300} data={metrics}>
            <XAxis dataKey="step" />
            <YAxis />
            <Tooltip />
            <Line type="monotone" dataKey="loss" stroke="#8884d8" />
          </LineChart>
        </div>

        <div className="chart">
          <h3>Learning Rate</h3>
          <LineChart width={600} height={300} data={metrics}>
            <XAxis dataKey="step" />
            <YAxis />
            <Tooltip />
            <Line type="monotone" dataKey="learning_rate" stroke="#82ca9d" />
          </LineChart>
        </div>

        <div className="chart">
          <h3>GPU Memory (GB)</h3>
          <LineChart width={600} height={300} data={metrics}>
            <XAxis dataKey="step" />
            <YAxis />
            <Tooltip />
            <Line type="monotone" dataKey="gpu_memory_allocated" stroke="#ffc658" />
          </LineChart>
        </div>
      </div>

      <div className="logs">
        <h3>Recent Logs</h3>
        {/* Log viewer component */}
      </div>
    </div>
  );
}
```

### Configuration

```yaml
# config.yml
dashboard: true
dashboard_port: 8080
dashboard_host: 0.0.0.0
```

### CLI Usage

```bash
# Start training with dashboard
axolotl train config.yml --dashboard

# Custom port
axolotl train config.yml --dashboard --dashboard-port 3000

# Dashboard only (attach to running training)
axolotl dashboard --port 8080
```

## Example Usage

### Starting Training with Dashboard

```bash
$ axolotl train config.yml --dashboard

Training starting...
Dashboard available at http://localhost:8080

Epoch 0.01 | Step 100 | Loss 2.345 | LR 1.00e-04
Epoch 0.02 | Step 200 | Loss 2.123 | LR 1.50e-04
...
```

### Dashboard Features

1. **Real-time charts**
   - Loss curve
   - Learning rate schedule
   - Gradient norm
   - GPU memory usage

2. **Training progress**
   - Current epoch/step
   - Estimated time remaining
   - Samples processed

3. **System metrics**
   - GPU utilization
   - Memory usage
   - Throughput (samples/sec)

4. **Log viewer**
   - Searchable logs
   - Filter by level

5. **Config viewer**
   - Current configuration
   - Effective values after preprocessing

## Implementation Plan

### Phase 1: Core Infrastructure (Week 1-2)
- Metrics collector
- FastAPI server
- WebSocket streaming
- Basic UI skeleton

### Phase 2: Charts & Visualization (Week 3-4)
- Loss chart
- LR chart
- GPU metrics charts
- Progress indicators

### Phase 3: Advanced Features (Week 5-6)
- Log viewer
- Config viewer
- Export functionality
- Dark mode

### Phase 4: Polish & Docs (Week 7-8)
- Performance optimization
- Mobile responsiveness
- Documentation
- Tests

## Backwards Compatibility

No breaking changes. Dashboard is optional and doesn't affect existing functionality.

```yaml
# Dashboard disabled by default
dashboard: false  # Default
```

## Alternatives Considered

### 1. Enhance TensorBoard Integration

Improve existing TensorBoard support.

**Cons:** Still requires separate process, limited customization

### 2. WandB Free Tier

Encourage WandB free tier usage.

**Cons:** Requires internet, account, data leaves network

### 3. Grafana + Prometheus

Industry-standard monitoring stack.

**Cons:** Complex setup, overkill for training

### Decision

Built-in dashboard chosen for:
- Zero external dependencies
- Privacy-friendly
- Axolotl-specific features
- Simple to use

## Open Questions

1. **Should we persist metrics to disk?**
   - Could resume dashboard after restart

2. **Multi-run comparison?**
   - Compare current run to previous

3. **Remote access security?**
   - Authentication for non-localhost access

## Success Criteria

- [ ] Dashboard starts with `--dashboard` flag
- [ ] Real-time updates via WebSocket
- [ ] <1% performance overhead
- [ ] Works offline
- [ ] Mobile-friendly

## Effort Estimation

**Total:** 4-8 weeks

| Task | Weeks |
|------|-------|
| Backend infrastructure | 2 |
| Frontend UI | 3 |
| Advanced features | 2 |
| Testing & polish | 1 |

## Rollback Strategy

Dashboard is a separate, optional feature. To remove:

1. Remove `--dashboard` CLI option
2. Remove dashboard module
3. Remove dashboard dependencies from extras

Existing functionality unaffected.

## Dependencies

New dependencies (optional install):

```python
# setup.py extras
"dashboard": [
    "fastapi>=0.100.0",
    "uvicorn>=0.23.0",
    "websockets>=11.0",
]
```

Dashboard UI built as static files, no runtime JS dependencies.
