# Repository Structure

> **Analysis based on commit:** `f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71`

## Directory Tree Overview

```
axolotl/
├── src/axolotl/              # Main source code (~77k LOC)
│   ├── cli/                  # Command-line interface
│   ├── core/                 # Core training abstractions
│   ├── integrations/         # Plugin system
│   ├── kernels/              # Custom CUDA kernels
│   ├── loaders/              # Model/tokenizer loading
│   ├── monkeypatch/          # Performance optimizations
│   ├── prompt_strategies/    # Dataset format handlers
│   ├── telemetry/            # Usage analytics
│   └── utils/                # Utilities and helpers
├── tests/                    # Test suite (~28k LOC)
├── examples/                 # 166 configuration examples
├── docs/                     # Documentation
├── docker/                   # Docker configurations
├── deepspeed_configs/        # DeepSpeed JSON configs
├── cicd/                     # CI/CD scripts
└── scripts/                  # Development scripts
```

## Detailed Module Breakdown

### `/src/axolotl/` - Main Source (16,755 lines)

#### `/cli/` - Command Line Interface

| File | Lines | Purpose |
|------|-------|---------|
| `main.py` | 350 | Click CLI definitions (train, preprocess, evaluate, merge, etc.) |
| `train.py` | 150 | Training command implementation |
| `preprocess.py` | 100 | Dataset preprocessing command |
| `config.py` | 200 | Configuration loading utilities |
| `utils.py` | 100 | CLI helper functions |

**Key Entry Point**: `main.py:cli()` - Main CLI group

#### `/core/` - Training Core

##### `/core/builders/` - Trainer Construction

| File | Lines | Purpose |
|------|-------|---------|
| `base.py` | 200 | `TrainerBuilderBase` abstract class with template method |
| `causal.py` | 400 | `HFCausalTrainerBuilder` for SFT and reward modeling |
| `rl.py` | 350 | `HFRLTrainerBuilder` for DPO, ORPO, KTO, GRPO |

##### `/core/trainers/` - Trainer Implementation

| File | Lines | Purpose |
|------|-------|---------|
| `base.py` | 600 | `AxolotlTrainer` with 7 mixins |
| `mixins/packing.py` | 300 | Sample packing for efficiency |
| `mixins/scheduler.py` | 200 | Learning rate scheduling |
| `mixins/optimizer.py` | 250 | Optimizer instantiation |
| `mixins/checkpoint.py` | 300 | Advanced checkpointing |
| `mixins/distributed.py` | 350 | Distributed training utilities |

#### `/integrations/` - Plugin System

| File | Lines | Purpose |
|------|-------|---------|
| `base.py` | 150 | `BasePlugin` abstract class with hooks |
| `dpo/` | 400 | DPO training integration |
| `kd/` | 300 | Knowledge distillation |
| `diffusion/` | 500 | Text diffusion training |
| `liger/` | 200 | Liger kernel optimization |
| `cut_cross_entropy/` | 150 | Memory-efficient cross-entropy |

#### `/kernels/` - Custom CUDA Kernels

| File | Lines | Purpose |
|------|-------|---------|
| `lora.py` | 200 | Fused LoRA operations |
| `swiglu.py` | 150 | Fused SwiGLU activation |
| `geglu.py` | 150 | Fused GEGLU activation |

#### `/loaders/` - Model and Data Loading

| File | Lines | Purpose |
|------|-------|---------|
| `model.py` | 700 | `ModelLoader` facade orchestrating model loading |
| `tokenizer.py` | 300 | Tokenizer loading with special tokens |
| `adapter.py` | 400 | LoRA/QLoRA/DoRA adapter loading |
| `patch_manager.py` | 600 | Centralized monkey patch management |
| `processor.py` | 200 | Multimodal processor loading |

**Key Abstraction**: `ModelLoader` class orchestrates the entire loading pipeline.

#### `/monkeypatch/` - Performance Optimizations (60+ patches)

| File | Lines | Purpose |
|------|-------|---------|
| `llama_attn_hijack_flash.py` | 500 | Flash Attention 2 for LLaMA |
| `llama_attn_hijack_xformers.py` | 400 | xFormers attention for LLaMA |
| `falcon_hijack.py` | 300 | Falcon model optimizations |
| `mistral_hijack.py` | 350 | Mistral model optimizations |
| `unsloth.py` | 400 | Unsloth integration patches |
| `ring_flash_attn.py` | 300 | Ring attention for sequence parallelism |
| `multipack.py` | 250 | Sample packing patches |
| `gradient_checkpointing.py` | 200 | Gradient checkpointing utilities |
| `offload_cpu.py` | 150 | CPU offloading for activations |
| `offload_disk.py` | 150 | Disk offloading for activations |

#### `/prompt_strategies/` - Dataset Format Handlers (48+ strategies)

| File | Lines | Purpose |
|------|-------|---------|
| `chat_templates.py` | 800 | Jinja2 chat template processing |
| `alpaca.py` | 300 | Alpaca format handling |
| `messages.py` | 400 | Message format handling |
| `sharegpt.py` | 350 | ShareGPT format handling |
| `dpo.py` | 300 | DPO preference pairs |
| `stepwise.py` | 250 | Step-by-step reasoning |
| `orpo.py` | 200 | ORPO format handling |
| `bradley_terry/` | 300 | Bradley-Terry preference format |
| `input_output/` | 200 | Simple input-output format |

**Key Abstraction**: `PromptTokenizingStrategy` abstract class in `prompt_tokenizers.py`.

#### `/telemetry/` - Usage Analytics

| File | Lines | Purpose |
|------|-------|---------|
| `manager.py` | 250 | `TelemetryManager` singleton |
| `errors.py` | 100 | Error telemetry decorator |
| `events.py` | 150 | Event type definitions |
| `whitelist.yaml` | 50 | Models exempt from redaction |

#### `/utils/` - Utilities

##### `/utils/config/` - Configuration Processing

| File | Lines | Purpose |
|------|-------|---------|
| `__init__.py` | 600 | Main config loading and normalization |
| `distributed.py` | 200 | Distributed config handling |
| `models/` | 400 | Model-specific config helpers |

##### `/utils/schemas/` - Pydantic Validation

| File | Lines | Purpose |
|------|-------|---------|
| `config.py` | 500 | `AxolotlInputConfig` with 17 mixins |
| `models.py` | 200 | Model configuration schemas |
| `lora.py` | 150 | LoRA configuration schemas |
| `hyperparameters.py` | 200 | Training hyperparameter schemas |
| `integrations/` | 300 | Integration-specific schemas |

##### `/utils/data/` - Dataset Utilities

| File | Lines | Purpose |
|------|-------|---------|
| `sft.py` | 400 | SFT dataset preparation |
| `rl.py` | 350 | RL dataset preparation |
| `pretraining.py` | 200 | Pretraining dataset handling |
| `streaming.py` | 250 | Streaming dataset support |

#### Top-Level Source Files

| File | Lines | Purpose |
|------|-------|---------|
| `train.py` | 615 | Main training orchestration |
| `evaluate.py` | 300 | Model evaluation |
| `convert.py` | 200 | Model conversion utilities |
| `datasets.py` | 88 | Dataset wrapper utilities |
| `prompt_tokenizers.py` | 300 | Tokenization strategy base |
| `logging_config.py` | 150 | Custom logging configuration |

### `/tests/` - Test Suite (27,855 lines)

```
tests/
├── cli/                      # CLI tests
├── core/                     # Core module tests
├── e2e/                      # Single-GPU end-to-end tests
│   └── multigpu/             # Multi-GPU tests
├── patched/                  # Monkey patch tests
├── prompt_strategies/        # Prompt strategy tests
└── utils/                    # Utility tests
```

#### Test Categories

| Directory | Files | Purpose |
|-----------|-------|---------|
| `e2e/` | 35+ | Single-GPU training tests |
| `e2e/multigpu/` | 9 | Multi-GPU distributed tests |
| `prompt_strategies/` | 16+ | Chat template format tests |
| `patched/` | 10+ | Configuration validation tests |
| `core/` | 15+ | Core abstraction tests |

### `/examples/` - Configuration Examples (166 files)

```
examples/
├── llama-3/                  # 21 examples (most comprehensive)
├── llama-2/                  # 8 examples
├── mistral/                  # 8 examples + DPO
├── phi/                      # 6 examples
├── qwen3/                    # 4 examples
├── gemma3/                   # 5 examples
├── llava/                    # Vision-language examples
├── distributed-parallel/     # HSDP + TP examples
├── streaming/                # Streaming data examples
└── [35+ more model families]
```

#### Example Organization

- **By Model Family**: Each directory contains model-specific configs
- **By Method**: LoRA, QLoRA, FFT, DPO variants within each family
- **By Scale**: Single-GPU, multi-GPU, multi-node examples

### `/docker/` - Container Configurations

| File | Purpose |
|------|---------|
| `Dockerfile` | Base Axolotl image |
| `Dockerfile.cloud` | Cloud-optimized image |
| `Dockerfile.dev` | Development image |
| `Dockerfile.tests` | Testing image |
| `README.md` | Docker usage guide |

### `/deepspeed_configs/` - DeepSpeed Configurations

| File | Purpose |
|------|---------|
| `zero1.json` | ZeRO Stage 1 (optimizer partitioning) |
| `zero2.json` | ZeRO Stage 2 (gradient partitioning) |
| `zero3.json` | ZeRO Stage 3 (full partitioning) |
| `zero3_bf16.json` | ZeRO-3 with bf16 |
| `zero3_bf16_cpuoffload_params.json` | ZeRO-3 with CPU offloading |

### `/.github/` - GitHub Configuration

```
.github/
├── workflows/
│   ├── tests.yml             # Main test workflow
│   ├── tests-nightly.yml     # Nightly test runs
│   ├── multi-gpu-e2e.yml     # Multi-GPU tests
│   ├── docker.yml            # Docker image builds
│   └── [6 more workflows]
├── CONTRIBUTING.md           # Contribution guidelines
├── ISSUE_TEMPLATE/           # Issue templates
└── PULL_REQUEST_TEMPLATE.md  # PR template
```

## Code Organization Principles

### 1. Separation by Responsibility

- **CLI Layer**: User interface, argument parsing
- **Orchestration Layer**: Training pipeline coordination
- **Builder Layer**: Component construction
- **Component Layer**: Model/tokenizer loading
- **Data Layer**: Dataset processing
- **Infrastructure Layer**: Patches, plugins, telemetry

### 2. Plugin Architecture

Integrations are isolated in `/integrations/` with a common `BasePlugin` interface:

```python
class BasePlugin:
    def pre_model_load(self, cfg): ...
    def post_model_load(self, cfg, model): ...
    def post_trainer_create(self, cfg, trainer): ...
    # ... more hooks
```

### 3. Strategy Pattern for Extensibility

New dataset formats are added by creating new strategy classes:

```python
class MyPromptTokenizer(PromptTokenizingStrategy):
    def tokenize_prompt(self, prompt):
        # Custom tokenization logic
        pass
```

### 4. Centralized Configuration

All configuration flows through Pydantic schemas in `/utils/schemas/`:

```python
class AxolotlInputConfig(
    ModelInputConfig,
    LoraConfig,
    HyperparametersConfig,
    # ... 14 more mixins
    BaseModel
):
    pass
```

## File Naming Conventions

- **`_hijack_*.py`**: Monkey patches for specific models
- **`_attn_*.py`**: Attention mechanism implementations
- **`test_*.py`**: Test files (pytest discovery)
- **`*.yml` / `*.yaml`**: Configuration files

## Key Files for Contributors

### Understanding the Codebase

1. `src/axolotl/train.py` - Start here for training flow
2. `src/axolotl/core/builders/base.py` - Trainer construction
3. `src/axolotl/loaders/model.py` - Model loading pipeline
4. `src/axolotl/utils/schemas/config.py` - Configuration schema

### Adding New Features

1. `src/axolotl/integrations/base.py` - Plugin hooks
2. `src/axolotl/prompt_strategies/` - New dataset formats
3. `src/axolotl/monkeypatch/` - Performance optimizations

### Testing

1. `tests/e2e/` - End-to-end test examples
2. `tests/conftest.py` - Shared fixtures
3. `tests/prompt_strategies/` - Prompt strategy tests
