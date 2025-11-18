# Axolotl Source Code Organization Report

## Overview
Axolotl is a comprehensive framework for training and fine-tuning large language models. The codebase is organized into 12 major modules with approximately 327 Python files, structured by functionality and responsibility.

---

## 1. DIRECTORY TREE STRUCTURE

```
/home/user/axolotl/src/axolotl/
├── __init__.py (Package definition, v0.13.0.dev)
├── train.py (Core training orchestration)
├── evaluate.py (Evaluation pipeline)
├── datasets.py (Dataset wrapper classes)
├── convert.py (Model conversion utilities)
├── logging_config.py (Logging configuration)
├── processing_strategies.py (Multimodal processing strategies)
├── prompt_tokenizers.py (Tokenization for prompts)
├── prompters.py (Prompt formatting classes)
│
├── cli/ (Command-line interface - 27 files)
│   ├── main.py (Click CLI entry point)
│   ├── args.py (CLI argument definitions)
│   ├── train.py (Training command)
│   ├── preprocess.py (Data preprocessing)
│   ├── evaluate.py (Evaluation command)
│   ├── inference.py (Inference command)
│   ├── quantize.py (Model quantization)
│   ├── merge_lora.py (LoRA merging)
│   ├── merge_sharded_fsdp_weights.py (FSDP weight merging)
│   ├── vllm_serve.py (vLLM serving)
│   ├── delinearize_llama4.py (Llama4 delinearization)
│   ├── cloud/ (Cloud provider integration)
│   │   ├── baseten/ (Baseten cloud support)
│   │   └── modal_.py (Modal cloud support)
│   └── utils/ (CLI utilities - 6 files)
│       ├── args.py
│       ├── load.py
│       ├── train.py
│       ├── fetch.py (GitHub fetching)
│       ├── sweeps.py (Hyperparameter sweeps)
│       └── diffusion.py
│
├── core/ (Core training logic - 40 files)
│   ├── builders/ (Trainer builders)
│   │   ├── base.py (TrainerBuilderBase abstract class)
│   │   ├── causal.py (HFCausalTrainerBuilder)
│   │   └── rl.py (HFRLTrainerBuilder)
│   ├── trainers/ (Trainer implementations)
│   │   ├── base.py (AxolotlTrainer - core trainer extending HF Trainer)
│   │   ├── trl.py (TRL trainer integration)
│   │   ├── mamba.py (Mamba model trainer)
│   │   ├── dpo/ (Direct Preference Optimization)
│   │   │   ├── args.py
│   │   │   └── trainer.py
│   │   ├── grpo/ (Group Relative Policy Optimization)
│   │   │   ├── args.py
│   │   │   ├── sampler.py
│   │   │   └── trainer.py
│   │   ├── mixins/ (Trainer functionality mixins - 7 files)
│   │   │   ├── activation_checkpointing.py
│   │   │   ├── checkpoints.py
│   │   │   ├── distributed_parallel.py
│   │   │   ├── optimizer.py
│   │   │   ├── packing.py
│   │   │   ├── rng_state_loader.py
│   │   │   └── scheduler.py
│   │   └── utils.py
│   ├── datasets/ (Dataset handling)
│   │   ├── chat.py (Chat dataset processing)
│   │   └── transforms/
│   │       └── chat_builder.py
│   ├── chat/ (Chat template handling)
│   │   ├── messages.py (Message data structures)
│   │   └── format/ (Chat format implementations)
│   │       ├── chatml.py
│   │       ├── llama3x.py
│   │       └── shared.py
│   ├── attention/ (Attention mechanisms)
│   │   └── flex_block_mask.py
│   └── training_args*.py (Training configuration classes)
│
├── loaders/ (Model/tokenizer loading - 9 files)
│   ├── model.py (ModelLoader class - main loading orchestrator)
│   ├── tokenizer.py (Tokenizer loading)
│   ├── processor.py (Multimodal processor loading)
│   ├── adapter.py (LoRA/adapter loading)
│   ├── patch_manager.py (Patch application management)
│   ├── utils.py (Loading utilities)
│   ├── constants.py (Multimodal model mappings)
│   └── adapters/ (Adapter implementations)
│
├── models/ (Custom model implementations - 4 files)
│   └── mamba/
│       ├── configuration_mamba.py
│       ├── modeling_mamba.py
│       └── Mamba model for sequence modeling
│
├── prompt_strategies/ (Prompt formatting strategies - 36 files)
│   ├── base.py (Strategy loader)
│   ├── alpaca_*.py (Alpaca format variants)
│   ├── llama2_chat.py (Llama2 chat format)
│   ├── chat_template.py (Generic chat template)
│   ├── completion.py (Completion format)
│   ├── pretrain.py (Pretraining format)
│   ├── user_defined.py (Custom user templates)
│   ├── context_qa.py (QA with context)
│   ├── input_output.py (Simple input-output)
│   ├── jinja_template_analyzer.py (Template analysis)
│   ├── dpo/ (DPO-specific formats - 5 files)
│   ├── kto/ (KTO-specific formats - 3 files)
│   ├── orpo/ (ORPO-specific formats - 2 files)
│   ├── bradley_terry/ (Bradley-Terry ranking - 2 files)
│   └── messages/ (Message-based processing - 2 files)
│
├── integrations/ (Plugin system for advanced features - 55+ files)
│   ├── base.py (PluginManager base class)
│   ├── config.py (Integration configuration)
│   ├── diffusion/ (Diffusion model training)
│   │   ├── args.py, plugin.py, trainer.py, callbacks.py, generation.py, utils.py
│   ├── dpo/ (Direct Preference Optimization)
│   │   └── Preference learning training
│   ├── kd/ (Knowledge Distillation - 15+ files)
│   │   ├── args.py, trainer.py, collators, kernels, utils
│   │   └── Support for teacher-student training
│   ├── liger/ (Liger kernel integration)
│   │   ├── args.py, plugin.py, models/ (multiple architectures)
│   │   └── High-performance kernels for various models
│   ├── grokfast/ (Grokfast optimizer)
│   │   ├── args.py, optimizer.py
│   ├── llm_compressor/ (Model compression)
│   │   ├── args.py, plugin.py, utils.py
│   ├── densemixer/ (Dense mixer integration)
│   ├── cut_cross_entropy/ (Cut cross entropy loss)
│   ├── lm_eval/ (LM Evaluation Harness)
│   │   ├── args.py, cli.py
│   └── spectrum/ (Spectrum integration)
│
├── monkeypatch/ (Optimizations and library patches - 55+ files)
│   ├── utils.py (Patch utilities)
│   ├── accelerate/ (Accelerate library patches)
│   │   ├── fsdp2.py, parallelism_config.py
│   ├── attention/ (Attention mechanism optimizations)
│   │   ├── flex_attn.py, xformers.py
│   ├── models/ (Model-specific patches)
│   │   ├── apertus/, llama4/, mistral3/, pixtral/, qwen3_next/, voxtral/
│   ├── gradient_checkpointing/ (CPU/disk offloading)
│   │   ├── offload_cpu.py, offload_disk.py
│   ├── loss/ (Loss function optimizations)
│   │   └── chunked.py
│   ├── ring_attn/ (Ring attention implementation)
│   │   ├── patch.py, adapters/
│   ├── tiled_mlp/ (Tiled MLP implementation)
│   ├── trainer/ (Trainer patches)
│   │   ├── lr.py (Learning rate), trl.py
│   ├── transformers/ (Transformers library patches)
│   │   ├── trainer_context_parallel.py, trainer_loss_calc.py
│   ├── llama_*.py (Llama-specific patches)
│   ├── mistral_*.py (Mistral-specific patches)
│   ├── peft/ (PEFT library patches)
│   └── [Various model-specific attention hijacks]
│
├── utils/ (Extensive utilities - 60+ files)
│   ├── config/ (Configuration utilities)
│   ├── data/ (Data processing utilities - 7 files)
│   │   ├── sft.py (Supervised fine-tuning data)
│   │   ├── rl.py (Reinforcement learning data)
│   │   ├── shared.py (Shared data utils)
│   │   ├── streaming.py
│   │   ├── lock.py
│   │   ├── utils.py
│   │   └── wrappers.py
│   ├── callbacks/ (Training callbacks - 13 files)
│   │   ├── comet_.py (Comet ML integration)
│   │   ├── mlflow_.py (MLflow integration)
│   │   ├── dynamic_checkpoint.py
│   │   ├── lisa.py
│   │   ├── perplexity.py
│   │   ├── profiler.py
│   │   ├── opentelemetry.py
│   │   ├── tokens_per_second.py
│   │   ├── qat.py (Quantization-aware training)
│   │   └── models.py
│   ├── collators/ (Data collation - 6 files)
│   │   ├── core.py (Main collator)
│   │   ├── batching.py
│   │   ├── mamba.py
│   │   └── mm_chat.py (Multimodal chat)
│   ├── chat_templates/ (Chat template utilities)
│   ├── samplers/ (Data sampling strategies)
│   │   ├── multipack.py
│   │   └── utils.py
│   ├── schemas/ (Pydantic configuration schemas - 15 files)
│   │   ├── config.py (AxolotlInputConfig)
│   │   ├── datasets.py
│   │   ├── enums.py (Enum definitions)
│   │   ├── training.py
│   │   ├── model.py
│   │   ├── quantization.py
│   │   ├── peft.py (LoRA config)
│   │   ├── fsdp.py (FSDP config)
│   │   ├── trl.py (TRL config)
│   │   ├── multimodal.py
│   │   ├── integrations.py
│   │   ├── dynamic_checkpoint.py
│   │   ├── vllm.py
│   │   ├── validation.py
│   │   └── internal/ (Internal schemas)
│   ├── optimizers/ (Custom optimizers)
│   │   └── adopt.py
│   ├── schedulers.py (Learning rate schedulers)
│   ├── lora.py (LoRA utilities)
│   ├── quantization.py (Quantization handling)
│   ├── freeze.py (Parameter freezing)
│   ├── distributed.py (Distributed training utilities)
│   ├── logging.py (Logging setup)
│   ├── trainer.py (Trainer setup utilities)
│   ├── train.py (Training utilities)
│   ├── tokenization.py
│   ├── datasets.py
│   ├── bench.py (Benchmarking)
│   ├── wandb_.py (W&B integration)
│   ├── mlflow_.py (MLflow utilities)
│   ├── comet_.py (Comet utilities)
│   ├── dict.py (Dict utilities)
│   ├── ctx_managers/ (Context managers)
│   │   └── sequence_parallel.py
│   ├── environment.py
│   ├── import_helper.py
│   ├── mistral/ (Mistral-specific utilities)
│   │   ├── mistral_tokenizer.py
│   │   └── mistral3_processor.py
│   ├── model_shard_quant.py
│   └── tee.py
│
├── common/ (Shared constants and architectures - 4 files)
│   ├── const.py (Constants)
│   ├── architectures.py (Model architectures)
│   └── datasets.py (Shared dataset definitions)
│
└── telemetry/ (Telemetry and monitoring - 5 files)
    ├── manager.py (TelemetryManager)
    ├── callbacks.py (Telemetry callbacks)
    ├── runtime_metrics.py (Runtime metrics collection)
    ├── errors.py (Error tracking)
    └── __init__.py
```

---

## 2. MAIN ENTRY POINTS

### A. CLI Entry Point
**File**: `/home/user/axolotl/src/axolotl/cli/main.py`

```
Click CLI Group: cli()
├── preprocess: Preprocess datasets
├── train: Train models with launch support
├── evaluate: Evaluate trained models
├── inference: Run inference on trained models
├── quantize: Quantize models (AWQ, GPTQ)
├── merge-lora: Merge LoRA adapters
├── merge-sharded-fsdp-weights: Merge distributed weights
├── vllm-serve: Serve models with vLLM
├── lm-eval: LM Evaluation Harness integration
└── Cloud commands (Baseten, Modal)
```

**Launch Support**: Supports `accelerate launch` and `torchrun` via `LAUNCHER_COMMAND_MAPPING`

### B. Programmatic API Entry Point
**File**: `/home/user/axolotl/src/axolotl/train.py`

Core functions:
- `setup_model_and_tokenizer()`: Load model, tokenizer, processor
- `main()`: Complete training pipeline orchestration
- Supports inference and LoRA merging via command-line options

---

## 3. CORE ABSTRACTIONS AND CLASSES

### A. Trainer Architecture
**Base Class Hierarchy**:
```
AxolotlTrainer (core/trainers/base.py)
├── Inherits from: PackingMixin, SchedulerMixin, OptimizerMixin, 
│                   RngLoaderMixin, CheckpointSaveMixin,
│                   ActivationOffloadingMixin, DistributedParallelMixin,
│                   Trainer (from HuggingFace)
```

**Specialized Trainers**:
- `DPOTrainer`: Direct Preference Optimization (core/trainers/dpo/trainer.py)
- `GRPOTrainer`: Group Relative Policy Optimization (core/trainers/grpo/trainer.py)
- `MambaTrainer`: Mamba-specific trainer (core/trainers/mamba.py)
- `TRLTrainer`: TRL framework integration (core/trainers/trl.py)

### B. Trainer Builders
**Abstract Base**: `TrainerBuilderBase` (core/builders/base.py)
- Orchestrates trainer construction
- Manages training/eval datasets, model references, PEFT configs
- Integrates callbacks, optimizers, schedulers

**Concrete Implementations**:
- `HFCausalTrainerBuilder`: For causal LM training
- `HFRLTrainerBuilder`: For reinforcement learning

### C. Model Loading Orchestrator
**Class**: `ModelLoader` (loaders/model.py)

**Responsibilities**:
- Load base model from Hugging Face or local path
- Apply monkey patches (optimizations, fixes)
- Configure device mapping (single GPU, multi-GPU, FSDP)
- Apply quantization (GPTQ, AWQ, bits-and-bytes)
- Load adapters (LoRA, QLoRA)
- Configure attention mechanisms (flash, xformers, etc.)
- Handle multimodal model loading

### D. Prompt Strategies
**Base Class**: `PromptTokenizingStrategy` (prompt_tokenizers.py)

**Strategy Types** (48+ implementations):
- Alpaca variants (instruct, chat, with system)
- Chat templates (ChatML, Llama3, custom Jinja)
- Completion format
- Pretraining format
- DPO/KTO/ORPO-specific formats
- Custom user-defined templates
- Message-based processing

### E. Data Processing
**Dataset Wrapper**: `TokenizedPromptDataset` (datasets.py)
- Wraps raw datasets with prompt tokenization
- Supports batched and single-instance processing
- Applies row filtering

**Processing Strategies**: `ProcessingStrategy` (processing_strategies.py)
- Base class for multimodal processing
- Handles image resizing, token injection
- Supports various VLM architectures

### F. Chat Message Handling
**Message Types** (core/chat/messages.py):
- Structured message definitions
- Role-based formatting (user, assistant, system)
- Chat template application

**Chat Formats** (core/chat/format/):
- ChatML: OpenAI ChatML format
- Llama3x: Llama3 and variants
- Custom formats via Jinja2 templates

### G. Configuration Management
**Main Config Class**: `AxolotlInputConfig` (utils/schemas/config.py)

**Composed From** (15+ schema classes):
- ModelInputConfig, ModelOutputConfig
- LoraConfig, ReLoRAConfig
- HyperparametersConfig
- WandbConfig, MLFlowConfig, CometConfig
- MultiModalConfig
- TRLConfig, FSDPConfig
- QuantizationConfig (PTQConfig, QATConfig)
- And more...

**Validation**: Uses Pydantic for schema validation

---

## 4. MODULE ORGANIZATION

### A. By Layer/Responsibility

**1. CLI Layer** (cli/)
- Command parsing and validation
- User interaction
- Cloud provider integration

**2. Configuration Layer** (utils/schemas/, common/)
- Pydantic models for configuration
- Enum definitions
- Constants

**3. Loading Layer** (loaders/)
- Model loading
- Tokenizer loading
- Processor loading
- Adapter loading

**4. Core Training Layer** (core/builders/, core/trainers/)
- Trainer construction
- Trainer implementation
- Training arguments

**5. Data Layer** (core/datasets/, prompt_strategies/)
- Dataset loading
- Prompt formatting
- Data processing

**6. Utilities Layer** (utils/)
- Training utilities
- Callbacks
- Collators
- Samplers
- Distributed training

**7. Optimizations Layer** (monkeypatch/, kernels/)
- Library patches
- Custom CUDA kernels
- Performance optimizations

**8. Integration Layer** (integrations/)
- Plugin system for advanced features
- DPO, KD, diffusion, etc.

**9. Telemetry Layer** (telemetry/)
- Metrics collection
- Error tracking
- Runtime monitoring

### B. By Feature/Domain

**Training Methods**:
- Supervised Fine-Tuning (SFT)
- Direct Preference Optimization (DPO)
- Knowledge Distillation (KD)
- Reinforcement Learning (RL)
- Diffusion Models
- Quantization-Aware Training (QAT)

**Model Support**:
- Llama / Llama2 / Llama3
- Mistral / Mixtral
- Qwen
- DeepSeek
- Mamba
- And 50+ other architectures

**Optimization Techniques**:
- Flash Attention / Flash Attention 2
- xFormers attention
- Ring Attention
- FSDP
- DeepSpeed ZeRO
- Lora / QLoRA
- Activation Checkpointing
- Gradient accumulation
- Mixed precision training

---

## 5. KEY FILES AND THEIR PURPOSE

### Training & Core Logic
| File | Purpose |
|------|---------|
| `train.py` | Main training orchestration, model/tokenizer setup |
| `core/trainers/base.py` | Base trainer with mixins for core training logic |
| `core/builders/causal.py` | Builds trainers for causal LM |
| `core/builders/rl.py` | Builds trainers for RL tasks |
| `evaluate.py` | Evaluation pipeline |
| `convert.py` | Model format conversion |

### Model & Tokenizer Loading
| File | Purpose |
|------|---------|
| `loaders/model.py` | ModelLoader orchestrating loading, patching, quantization |
| `loaders/tokenizer.py` | Tokenizer loading and initialization |
| `loaders/processor.py` | Multimodal processor loading |
| `loaders/adapter.py` | LoRA/adapter loading and merging |
| `loaders/patch_manager.py` | Manages patch application |

### Data Processing
| File | Purpose |
|------|---------|
| `datasets.py` | TokenizedPromptDataset wrapper |
| `prompt_tokenizers.py` | PromptTokenizingStrategy base class |
| `processing_strategies.py` | Multimodal processing strategies |
| `prompt_strategies/base.py` | Strategy loader and registry |
| `core/datasets/chat.py` | Chat dataset specific processing |

### Configuration
| File | Purpose |
|------|---------|
| `utils/schemas/config.py` | AxolotlInputConfig main configuration |
| `utils/schemas/enums.py` | Enum definitions for all options |
| `utils/schemas/training.py` | Training-specific config |
| `utils/schemas/model.py` | Model configuration schema |
| `common/architectures.py` | Model architecture definitions |

### Utilities & Helpers
| File | Purpose |
|------|---------|
| `utils/trainer.py` | Trainer setup and configuration |
| `utils/callbacks/` | 13 callback implementations |
| `utils/collators/` | Data collation strategies |
| `utils/samplers/multipack.py` | Multipack batching |
| `utils/distributed.py` | Distributed training utilities |
| `utils/logging.py` | Structured logging setup |
| `utils/quantization.py` | Quantization configuration |
| `utils/lora.py` | LoRA utility functions |
| `utils/freeze.py` | Parameter freezing utilities |

### Optimizations & Patches
| File | Purpose |
|------|---------|
| `monkeypatch/utils.py` | Patch application utilities |
| `monkeypatch/accelerate/fsdp2.py` | FSDP2 patches |
| `monkeypatch/attention/` | Attention optimization patches |
| `monkeypatch/gradient_checkpointing/` | Gradient checkpointing variants |
| `monkeypatch/models/` | Model-specific patches |
| `kernels/` | Custom CUDA kernel implementations |

### Integrations
| File | Purpose |
|------|---------|
| `integrations/base.py` | PluginManager for integration system |
| `integrations/diffusion/` | Diffusion model training |
| `integrations/kd/` | Knowledge distillation |
| `integrations/dpo/` | DPO specific handling |
| `integrations/liger/` | High-performance Liger kernels |
| `integrations/lm_eval/` | LM Evaluation Harness |

### CLI
| File | Purpose |
|------|---------|
| `cli/main.py` | Click CLI entry point and command definitions |
| `cli/train.py` | Training command implementation |
| `cli/preprocess.py` | Preprocessing command |
| `cli/evaluate.py` | Evaluation command |
| `cli/inference.py` | Inference command |

### Telemetry
| File | Purpose |
|------|---------|
| `telemetry/manager.py` | TelemetryManager for event tracking |
| `telemetry/callbacks.py` | Telemetry integration callbacks |
| `telemetry/errors.py` | Error telemetry |
| `telemetry/runtime_metrics.py` | Runtime metrics collection |

---

## 6. INTEGRATION POINTS WITH EXTERNAL LIBRARIES

### Core Framework Dependencies
- **HuggingFace Transformers**: Model loading, Trainer base class
- **Peft**: LoRA, QLoRA, adapter implementations
- **Datasets**: Data loading and processing
- **PyTorch**: Deep learning framework
- **Accelerate**: Distributed training, device mapping

### Training & RL
- **TRL (Transformers Reinforcement Learning)**: DPO, ORPO, KTO trainers
- **DeepSpeed**: ZeRO optimization
- **Torch Distributed**: Communication backend

### Optimization & Performance
- **Flash Attention**: Flash attention implementations
- **xFormers**: Alternative attention implementations
- **Liger Kernel**: High-performance kernels
- **AWQ / GPTQ**: Quantization methods
- **Bits and Bytes**: Quantization library

### Monitoring & Logging
- **Weights & Biases**: Experiment tracking
- **MLflow**: Model tracking
- **Comet**: Experiment tracking
- **Tensorboard**: Training visualization
- **OpenTelemetry**: Distributed tracing

### Model Support
- **Mamba**: Custom Mamba implementation
- **Llama**: Llama model support
- **Mistral**: Mistral model support
- **Qwen**: Qwen model support

### Utilities
- **Click**: CLI framework
- **Pydantic**: Configuration validation
- **Pillow (PIL)**: Image processing
- **Dotenv**: Environment variable loading

---

## 7. DATA FLOW ARCHITECTURE

```
CLI Entry (cli/main.py)
    ↓
Parse Config (AxolotlInputConfig)
    ↓
Load Model & Tokenizer (ModelLoader)
    ├→ Apply Monkey Patches
    ├→ Configure Quantization
    ├→ Setup Device Mapping
    └→ Load Adapters (if needed)
    ↓
Build Trainer (TrainerBuilder)
    ├→ Load Datasets
    ├→ Apply Prompt Strategy
    ├→ Setup Collators
    └→ Configure Training Args
    ↓
Execute Training (AxolotlTrainer)
    ├→ Training Loop
    ├→ Callbacks Execution
    └→ Checkpoint Saving
    ↓
Post-Training (Optional)
    ├→ Inference
    ├→ LoRA Merging
    ├→ Model Conversion
    └→ Quantization
```

---

## 8. KEY DESIGN PATTERNS

### A. Mixin Pattern
Trainers use mixins to compose functionality:
- `PackingMixin`: Multi-sequence packing
- `SchedulerMixin`: Learning rate scheduling
- `OptimizerMixin`: Optimizer configuration
- `CheckpointSaveMixin`: Checkpoint management
- `DistributedParallelMixin`: Distributed training

### B. Strategy Pattern
Prompt processing uses strategy pattern:
- `PromptTokenizingStrategy` base class
- Multiple concrete strategy implementations
- Dynamic strategy loading via `base.py`

### C. Plugin Pattern
Integrations use plugin architecture:
- `PluginManager` for registration
- Plugins can extend trainers, models, etc.
- Examples: DPO, Knowledge Distillation, Diffusion

### D. Builder Pattern
Trainer construction uses builders:
- `TrainerBuilderBase` abstract class
- Specific builders for different training types
- Manages component assembly

### E. Monkey Patching Pattern
Optimizations applied via patches:
- `PatchManager` applies patches
- Model-specific patches
- Library patches (Accelerate, Transformers)

---

## 9. CONFIGURATION HIERARCHY

```
AxolotlInputConfig (root)
├── ModelInputConfig
│   ├── Model ID/path
│   ├── Tokenizer config
│   ├── Device placement
│   └── Quantization settings
├── HyperparametersConfig
│   ├── Learning rate
│   ├── Batch size
│   ├── Epochs
│   └── Optimizers
├── LoraConfig / ReLoRAConfig
│   ├── LoRA rank, alpha
│   ├── Target modules
│   └── Dropout
├── MultiModalConfig
│   ├── Image processing
│   ├── Video processing
│   └── Audio processing
├── WandbConfig, MLFlowConfig, CometConfig
│   └── Experiment tracking
├── TRLConfig
│   ├── DPO parameters
│   ├── KTO parameters
│   └── RL-specific settings
└── [10+ more config categories]
```

---

## 10. NOTABLE ARCHITECTURAL DECISIONS

1. **Modular Plugin System**: Integrations are pluggable, allowing optional advanced features
2. **Extensive Monkey Patching**: Optimizations applied transparently without modifying upstream libs
3. **Mixin-Based Trainer**: Composable trainer functionality through mixins
4. **Pydantic Configuration**: Strong type safety and validation
5. **Strategy-Based Prompt Processing**: Flexible, extensible prompt formatting
6. **Lazy Loading**: Many components loaded on-demand
7. **Distributed-First Design**: Built with multi-GPU/multi-node support
8. **Callback-Driven Training**: Extensible training loop via callbacks

---

## Summary Statistics

- **Total Python Files**: 327
- **Major Modules**: 12
- **Trainer Types**: 5+ (Causal, RL, DPO, GRPO, Mamba)
- **Prompt Strategies**: 48+
- **Integrations**: 10+
- **Model Architectures Supported**: 50+
- **Optimization Techniques**: 15+
- **Training Methods**: 8+ (SFT, DPO, KD, RL, QAT, etc.)

