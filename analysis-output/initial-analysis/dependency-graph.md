# Dependency Graph and Technology Stack

> **Analysis based on commit:** `f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71`

## Dependency Overview

```
                              ┌─────────────────┐
                              │    Axolotl      │
                              └────────┬────────┘
                                       │
        ┌──────────────────────────────┼──────────────────────────────┐
        │                              │                              │
        ▼                              ▼                              ▼
┌───────────────┐            ┌─────────────────┐            ┌─────────────────┐
│   ML Core     │            │   Optimization  │            │   Infrastructure │
├───────────────┤            ├─────────────────┤            ├─────────────────┤
│ transformers  │            │ flash-attn      │            │ wandb           │
│ torch         │            │ bitsandbytes    │            │ tensorboard     │
│ peft          │            │ deepspeed       │            │ posthog         │
│ trl           │            │ triton          │            │ ray             │
│ accelerate    │            │ xformers        │            │ modal           │
│ datasets      │            │ liger-kernel    │            │ gradio          │
│ tokenizers    │            │ torchao         │            │ numba           │
└───────────────┘            └─────────────────┘            └─────────────────┘
```

## Core Dependencies

### Machine Learning Framework

| Package | Version | Purpose | Last Update |
|---------|---------|---------|-------------|
| `torch` | ≥2.7.1 | Deep learning framework | Active |
| `transformers` | ≥4.47.0 | HuggingFace model hub | Active |
| `accelerate` | ≥1.0.0 | Distributed training utilities | Active |
| `peft` | ≥0.14.0 | Parameter-efficient fine-tuning | Active |
| `trl` | ≥0.15.1 | Reinforcement learning for LLMs | Active |
| `datasets` | ≥4.4.1 | Dataset loading/processing | Active |
| `tokenizers` | ≥0.21.0 | Fast tokenization | Active |

### Performance Optimization

| Package | Version | Purpose | Platform |
|---------|---------|---------|----------|
| `flash-attn` | ≥2.8.0 | Flash Attention 2 | CUDA only |
| `bitsandbytes` | ≥0.45.3 | Quantization (4-bit, 8-bit) | CUDA only |
| `triton` | ≥2.3.0 | Custom CUDA kernels | CUDA only |
| `xformers` | 0.0.30/0.0.31 | Memory-efficient attention | CUDA only |
| `liger-kernel` | ≥0.5.0 | Kernel fusion optimizations | CUDA only |
| `deepspeed` | ≥0.15.4 | ZeRO optimization | All |
| `torchao` | ≥0.11.0 | PyTorch AO (QAT, FP8) | All |

### Data Access

| Package | Version | Purpose |
|---------|---------|---------|
| `huggingface_hub` | ≥0.30.2 | HF Hub API |
| `hf_transfer` | ≥0.1.4 | Fast HF downloads |
| `s3fs` | latest | S3 dataset access |
| `gcsfs` | latest | GCP dataset access |
| `adlfs` | latest | Azure dataset access |
| `ocifs` | latest | OCI dataset access |

### Monitoring & Telemetry

| Package | Version | Purpose |
|---------|---------|---------|
| `wandb` | ≥0.19.8 | Experiment tracking |
| `tensorboard` | latest | Training visualization |
| `posthog` | ≥3.8.0 | Usage analytics |
| `mlflow` | optional | Experiment tracking |
| `comet-ml` | optional | Experiment tracking |

## Dependency Categories

### Extra Groups (pip install axolotl[extra])

```python
# From setup.py
extras = {
    "flash-attn": ["flash-attn>=2.8.0"],
    "fused-dense-lib": ["fused-dense-lib"],
    "mamba-ssm": ["mamba-ssm", "causal_conv1d"],
    "lion-pytorch": ["lion-pytorch"],
    "galore": ["galore-torch>=1.0.0"],
    "optimizers": ["lomo-optim", "galore-torch", "lion-pytorch", "schedule_free"],
    "deepspeed": ["deepspeed>=0.15.4", "mpi4py"],
    "vllm": ["vllm==0.11.0/0.11.1"],  # Version depends on PyTorch
    "ray": ["ray>=2.40.0"],
}
```

## Version Compatibility Matrix

### PyTorch Version Dependencies

| PyTorch | xformers | fbgemm-gpu-genai | vLLM | Notes |
|---------|----------|------------------|------|-------|
| 2.9.0+ | removed | 1.4.1 | 0.11.1 | Latest |
| 2.8.x | 0.0.31 | 1.3.0 | 0.11.0 | Current default |
| 2.7.1 | 0.0.31 | - | - | Minimum supported |
| 2.7.0 | 0.0.30 | - | - | Legacy |

### CUDA Version Support

| CUDA | Tested | Docker Image |
|------|--------|--------------|
| 12.6 | Yes | `axolotlai/axolotl:main-py3.11-cu126-*` |
| 12.8 | Yes | `axolotlai/axolotl:main-py3.11-cu128-*` |
| 13.0 | Yes | `axolotlai/axolotl:main-py3.11-cu130-*` |

## Platform Exclusions

### macOS Incompatible

```python
# From setup.py
if not sys.platform.startswith("darwin"):
    requirements.append("bitsandbytes>=0.45.3")
    requirements.append("triton>=2.3.0")
    requirements.append("xformers>=...")
    # mamba-ssm, liger-kernel also excluded
```

## Git-Based Dependencies

### Supply Chain Considerations

| Package | Source | Branch/Tag | Risk Level |
|---------|--------|------------|------------|
| `mamba-ssm` | GitHub | specific tag | Medium |
| `causal_conv1d` | GitHub | specific tag | Medium |
| `ring-flash-attention` | GitHub | `@main` | High |

**Recommendation**: Pin all git dependencies to specific commits.

## Dependency Flow Diagram

```
User Config (YAML)
        │
        ▼
┌───────────────────┐
│  Configuration    │
│  ─────────────    │
│  pydantic         │
│  pyyaml           │
└────────┬──────────┘
         │
         ▼
┌───────────────────┐     ┌───────────────────┐
│  Model Loading    │     │  Dataset Loading  │
│  ─────────────    │     │  ──────────────   │
│  transformers     │     │  datasets         │
│  peft             │     │  tokenizers       │
│  bitsandbytes     │     │  huggingface_hub  │
│  torchao          │     │  s3fs/gcsfs/etc   │
└────────┬──────────┘     └────────┬──────────┘
         │                         │
         └────────────┬────────────┘
                      │
                      ▼
         ┌───────────────────────┐
         │    Training Loop      │
         │    ─────────────      │
         │    torch              │
         │    accelerate         │
         │    deepspeed          │
         │    flash-attn         │
         │    triton             │
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │    Monitoring         │
         │    ──────────         │
         │    wandb              │
         │    tensorboard        │
         │    posthog            │
         └───────────────────────┘
```

## Security Analysis

### Known Issues

1. **PostHog Telemetry**
   - Public API key: `phc_...` embedded in source
   - Collects hardware and configuration data
   - Opt-out: `AXOLOTL_DO_NOT_TRACK=1`

2. **Git Dependencies**
   - Non-deterministic branch references
   - No integrity verification
   - Potential supply chain attack vector

3. **Deprecated Packages**
   - `nvidia-ml-py`: Last update 2020
   - `langdetect`: Last update 2015

### License Compatibility

| License | Count | Examples |
|---------|-------|----------|
| Apache 2.0 | 40+ | transformers, torch, axolotl |
| MIT | 20+ | pyyaml, numpy |
| BSD | 10+ | scipy, pandas |
| LGPL | 2-3 | potential conflicts |

**Overall**: Compatible with Apache 2.0 distribution.

## Upgrade Considerations

### Breaking Changes to Watch

1. **Transformers 5.x**: Major API changes expected
2. **PyTorch 2.10**: Potential xformers deprecation
3. **PEFT 1.0**: API stabilization changes

### Upgrade Strategy

```yaml
# Recommended pinning approach
dependencies:
  core:
    transformers: ">=4.47.0,<5.0.0"
    torch: ">=2.7.1,<3.0.0"
    peft: ">=0.14.0,<1.0.0"
  optimization:
    flash-attn: ">=2.8.0"  # Often breaks with new torch
    bitsandbytes: ">=0.45.3"
```

## Recommendations

### Immediate

1. **Pin git dependencies** to specific commits
2. **Add CVE scanning** to CI/CD pipeline
3. **Generate SBOM** for transparency

### Medium-term

1. **Create compatibility matrix** documentation
2. **Add automated dependency update testing**
3. **Monitor deprecated package alternatives**

### Long-term

1. **Abstract optimization dependencies** for easier swapping
2. **Create plugin architecture** for monitoring integrations
3. **Support multiple quantization backends**
