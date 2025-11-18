# Axolotl Codebase Architecture Summary

## Quick Overview

Axolotl is a modular LLM training framework organized into **12 major modules** with **327 Python files**, structured by functionality rather than by feature.

---

## Architecture Layers (Bottom to Top)

```
┌─────────────────────────────────────────┐
│   CLI Layer (cli/)                      │  User-facing commands
├─────────────────────────────────────────┤
│   Configuration Layer (utils/schemas/)   │  Pydantic models for validation
├─────────────────────────────────────────┤
│   Data Layer (prompt_strategies/)        │  Prompt formatting & preprocessing
├─────────────────────────────────────────┤
│   Loading Layer (loaders/)               │  Model/tokenizer/adapter loading
├─────────────────────────────────────────┤
│   Core Training Layer (core/)            │  Trainers, builders, training args
├─────────────────────────────────────────┤
│   Integration Layer (integrations/)      │  Plugin system for advanced features
├─────────────────────────────────────────┤
│   Optimization Layer (monkeypatch/)      │  Performance patches & kernels
├─────────────────────────────────────────┤
│   Telemetry Layer (telemetry/)           │  Metrics & error tracking
└─────────────────────────────────────────┘
```

---

## Core Modules at a Glance

| Module | Files | Purpose | Key Classes |
|--------|-------|---------|-------------|
| **cli/** | 27 | Command-line interface | Click CLI commands, arg parsing |
| **core/** | 40 | Training orchestration | AxolotlTrainer, TrainerBuilder, DPO/GRPO trainers |
| **loaders/** | 9 | Model/tokenizer loading | ModelLoader, tokenizer loading, adapters |
| **utils/** | 60+ | Training utilities | Callbacks, collators, samplers, schemas |
| **prompt_strategies/** | 36 | Prompt formatting | 48+ prompt strategy implementations |
| **integrations/** | 55+ | Advanced features | DPO, KD, Diffusion, Liger kernels |
| **monkeypatch/** | 55+ | Optimizations | Attention patches, model patches, kernels |
| **models/** | 4 | Custom models | Mamba implementation |
| **common/** | 4 | Shared utilities | Constants, architectures |
| **telemetry/** | 5 | Monitoring | TelemetryManager, metrics, errors |
| **kernels/** | 6 | Custom CUDA | GEGLU, SwiGLU, LoRA, quantization kernels |
| **datasets.py, train.py, etc.** | 9 | Root-level APIs | Main training entry points |

---

## Five Key Entry Points

### 1. **CLI Entry** (Most Common)
```bash
axolotl train config.yaml
axolotl preprocess config.yaml
axolotl evaluate config.yaml
axolotl inference config.yaml
```
**Location**: `cli/main.py` - Click CLI framework

### 2. **Programmatic API** (For Integration)
```python
from axolotl.train import setup_model_and_tokenizer, main
model, tokenizer, peft_cfg, processor = setup_model_and_tokenizer(cfg)
```
**Location**: `train.py` - Core training orchestration

### 3. **Model Loading**
```python
from axolotl.loaders import ModelLoader
loader = ModelLoader(cfg, tokenizer, processor)
model, peft_config = loader.load()
```
**Location**: `loaders/model.py`

### 4. **Trainer Building**
```python
from axolotl.core.builders import HFCausalTrainerBuilder
trainer = HFCausalTrainerBuilder(cfg, model, tokenizer)
```
**Location**: `core/builders/causal.py`

### 5. **Dataset Processing**
```python
from axolotl.datasets import wrap_dataset_for_tokenized_prompt
dataset = wrap_dataset_for_tokenized_prompt(tokenizer_strategy, dataset)
```
**Location**: `datasets.py`

---

## Core Abstractions

### AxolotlTrainer Composition
A trainer is built from **7 mixins**:
1. **PackingMixin** - Multi-sequence packing
2. **SchedulerMixin** - Learning rate schedules
3. **OptimizerMixin** - Optimizer selection
4. **CheckpointSaveMixin** - Checkpoint management
5. **ActivationOffloadingMixin** - CPU/disk offloading
6. **DistributedParallelMixin** - Distributed training
7. **RngLoaderMixin** - RNG state recovery

**Base**: HuggingFace Transformers `Trainer`

### ModelLoader Responsibilities
- Load model configs and weights
- Apply patches (100+ available)
- Configure device mapping (single/multi-GPU, FSDP)
- Setup quantization (GPTQ, AWQ, BnB)
- Load adapters (LoRA, QLoRA)
- Configure attention mechanisms

### Configuration System
- **Root Config**: `AxolotlInputConfig` (Pydantic model)
- **Composed From**: 15+ schema classes
- **Validation**: Built-in Pydantic validation
- **Coverage**: Model, training, LoRA, multimodal, quantization, integrations

---

## Design Patterns Used

| Pattern | Location | Purpose |
|---------|----------|---------|
| **Mixin** | core/trainers/mixins/ | Compose trainer functionality |
| **Strategy** | prompt_strategies/ | Prompt formatting variations |
| **Builder** | core/builders/ | Construct trainers |
| **Plugin** | integrations/base.py | Extensible feature system |
| **Monkey Patch** | monkeypatch/ | Non-invasive optimizations |
| **Dataclass** | utils/schemas/ | Typed configuration |
| **Callback** | utils/callbacks/ | Training event hooks |

---

## Module Dependency Flow

```
CLI (cli/main.py)
  ↓ invokes
train.py (main orchestrator)
  ├→ loaders/model.py (ModelLoader) → loads model
  ├→ loaders/tokenizer.py → loads tokenizer
  ├→ core/builders/ → builds trainer
  └→ Trainer.train()
      ├→ datasets + prompt_strategies/
      ├→ collators from utils/
      ├→ callbacks from utils/callbacks/
      └→ integrations/ (optional plugins)
```

---

## Model & Training Method Support

### 50+ Model Architectures
- Llama, Llama2, Llama3
- Mistral, Mixtral
- Qwen, Qwen2, Qwen3
- DeepSeek, DeepSeek-V2
- Mamba, Jamba
- Phi, Phi-3
- Cohere, Falcon
- MPT, Baichuan
- And 30+ more...

### 8+ Training Methods
1. **Supervised Fine-Tuning (SFT)**
2. **Direct Preference Optimization (DPO)**
3. **Knowledge Distillation (KD)**
4. **Reinforcement Learning (RL)**
5. **ORPO** (Odds Ratio Preference Optimization)
6. **KTO** (Kahneman-Tversky Optimization)
7. **GRPO** (Group Relative Policy Optimization)
8. **Quantization-Aware Training (QAT)**

### 15+ Optimization Techniques
- Flash Attention / Flash-2
- xFormers attention
- Ring Attention
- FSDP (Fully Sharded Data Parallel)
- DeepSpeed ZeRO-1/2/3
- LoRA / QLoRA
- Activation Checkpointing
- Gradient Accumulation
- Tiled MLP
- Multipack batching
- And more...

---

## Integration Points

### With HuggingFace Ecosystem
- `transformers`: Models, Trainer
- `peft`: LoRA, QLoRA, adapters
- `datasets`: Data loading
- `accelerate`: Distributed training

### With Training Frameworks
- `trl`: TRL DPO, ORPO, KTO
- `deepspeed`: ZeRO optimization

### With Performance Libraries
- `flash-attn`: Flash attention
- `xformers`: XFormers attention
- `liger-kernel`: High-performance kernels

### With Monitoring & Tracking
- `wandb`: Weights & Biases
- `mlflow`: MLflow tracking
- `comet-ml`: Comet tracking
- `tensorboard`: TensorBoard

### Model-Specific Libraries
- `mistral`: Mistral model support
- `mamba`: Mamba model implementation
- `vllm`: vLLM serving integration
- `llm-compressor`: Model compression

---

## Configuration Composition

The `AxolotlInputConfig` composes these schemas:

```
AxolotlInputConfig
├── ModelInputConfig        → base_model, quantization, device mapping
├── ModelOutputConfig       → output path, save strategy
├── LoraConfig             → LoRA rank, alpha, target modules
├── ReLoRAConfig           → ReLoRA scheduling
├── HyperparametersConfig  → lr, batch size, epochs, warmup
├── WandbConfig            → W&B experiment tracking
├── MLFlowConfig           → MLflow tracking
├── CometConfig            → Comet tracking
├── OpenTelemetryConfig    → Distributed tracing
├── LISAConfig             → LISA adapter config
├── GradioConfig           → Gradio UI config
├── RayConfig              → Ray cluster config
├── MultiModalConfig       → Image/video/audio processing
├── TRLConfig              → DPO/ORPO/KTO/GRPO params
├── FSDPConfig             → FSDP distribution
├── QuantizationConfig     → PTQ/QAT params
├── VllmConfig             → vLLM serving
├── RemappedParameters     → Legacy config remapping
└── DeprecatedParameters   → Deprecated options
```

---

## Optimization Layers

### Monkey Patching (monkeypatch/)
- **Accelerate patches**: FSDP2, parallelism config
- **Attention patches**: Flash attention, xFormers, flex attention
- **Model patches**: Llama4, Mistral3, Qwen3, etc.
- **Trainer patches**: Learning rate, TRL integration
- **Loss patches**: Chunked cross entropy
- **Gradient checkpointing**: CPU/disk offloading

### Custom Kernels (kernels/)
- GEGLU activation
- SwiGLU activation
- LoRA operations
- Quantization operations

### Integration Optimizations (integrations/)
- **Liger Kernel**: High-perf kernels for multiple models
- **LLM Compressor**: Model quantization & pruning
- **Grokfast**: Optimizer for better generalization

---

## Summary Statistics

```
Total Python Files:        327
Major Modules:             12
CLI Commands:              10+
Trainer Types:             5+
Prompt Strategies:         48+
Integrations:              10+
Model Architectures:       50+
Training Methods:          8+
Optimization Techniques:   15+
Custom Callbacks:          13
Monkey Patches:            55+
Pydantic Schema Classes:   15+
```

---

## Quick Navigation

**To understand training flow**: Read `train.py` → `core/builders/` → `core/trainers/base.py`

**To add new model support**: Add patches to `monkeypatch/models/`

**To add new training method**: Create trainer in `core/trainers/` + integration in `integrations/`

**To understand configuration**: Read `utils/schemas/config.py` and related schema files

**To add prompt format**: Create file in `prompt_strategies/` following `PromptTokenizingStrategy` base

**To understand data loading**: Read `datasets.py` → `prompt_tokenizers.py` → `prompt_strategies/base.py`

**To add callback**: Implement in `utils/callbacks/`

**To understand distributed training**: Read `utils/distributed.py` + `core/trainers/mixins/distributed_parallel.py`

---

## Full Details

See `CODEBASE_STRUCTURE.md` for complete directory tree, file descriptions, and detailed architecture documentation.
