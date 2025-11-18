# Observability Dashboard

The Axolotl Observability Dashboard provides real-time training metrics visualization without requiring external services like WandB or TensorBoard.

## Installation

Install Axolotl with dashboard support:

```bash
pip install axolotl[dashboard]
```

## Usage

### Enable Dashboard in Config

Add the following to your training configuration:

```yaml
dashboard: true
dashboard_host: 0.0.0.0  # optional, default
dashboard_port: 8080      # optional, default
dashboard_max_history: 10000  # optional, default
```

### Access the Dashboard

When training starts with dashboard enabled, you'll see:

```
Dashboard available at http://localhost:8080
```

Open this URL in your browser to view real-time training metrics.

## Features

- **Real-time Charts**: Loss, learning rate, GPU memory, and throughput
- **Training Progress**: Current step, epoch, and estimated time remaining
- **System Metrics**: GPU memory usage and utilization
- **Log Viewer**: Searchable training logs

## Configuration Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `dashboard` | bool | `false` | Enable the observability dashboard |
| `dashboard_host` | str | `0.0.0.0` | Host to bind the dashboard server |
| `dashboard_port` | int | `8080` | Port for the dashboard server |
| `dashboard_max_history` | int | `10000` | Maximum metrics to keep in history |

## Example Configuration

See `llama-3-8b-dashboard.yml` for a complete example with the dashboard enabled.

## Privacy

The dashboard runs entirely locally and doesn't send any data to external services. All metrics are stored in memory and are lost when training ends.
