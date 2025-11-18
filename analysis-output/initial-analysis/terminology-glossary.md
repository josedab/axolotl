# Terminology Glossary

> **Analysis based on commit:** `f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71`

## Core Concepts

### Training Methods

| Term | Definition | Axolotl Usage |
|------|------------|---------------|
| **SFT** | Supervised Fine-Tuning - Training on input-output pairs | Default training method, `rl:` not set |
| **FFT** | Full Fine-Tuning - Updating all model parameters | `adapter:` not set |
| **LoRA** | Low-Rank Adaptation - Parameter-efficient fine-tuning | `adapter: lora` |
| **QLoRA** | Quantized LoRA - LoRA with 4-bit base model | `adapter: qlora` or `load_in_4bit: true` |
| **DoRA** | Weight-Decomposed Low-Rank Adaptation | `adapter: lora` with `use_dora: true` |
| **DPO** | Direct Preference Optimization - Learning from preferences | `rl: dpo` |
| **ORPO** | Odds Ratio Preference Optimization | `rl: orpo` |
| **KTO** | Kahneman-Tversky Optimization | `rl: kto` |
| **GRPO** | Group Relative Policy Optimization | `rl: grpo` |
| **QAT** | Quantization-Aware Training | `qat:` configuration block |
| **ReLoRA** | Reinitialized LoRA for continued training | `relora_steps:` configuration |

### Architecture Patterns

| Term | Definition | Location in Codebase |
|------|------------|---------------------|
| **TrainerBuilder** | Factory pattern for creating trainers | `src/axolotl/core/builders/` |
| **Mixin** | Composable class adding specific functionality | `src/axolotl/core/trainers/mixins/` |
| **PromptStrategy** | Strategy pattern for tokenizing different data formats | `src/axolotl/prompt_strategies/` |
| **PatchManager** | Centralized monkey patch orchestration | `src/axolotl/loaders/patch_manager.py` |
| **Plugin** | Hook-based extension system | `src/axolotl/integrations/base.py` |
| **ModelLoader** | Facade for complex model loading pipeline | `src/axolotl/loaders/model.py` |

### Performance Optimizations

| Term | Definition | Configuration |
|------|------------|---------------|
| **Flash Attention** | Memory-efficient attention algorithm | `flash_attention: true` |
| **Flex Attention** | PyTorch's flexible attention implementation | `flex_attention: true` |
| **Sample Packing** | Concatenating multiple samples into one sequence | `sample_packing: true` |
| **Multipack** | Axolotl's efficient sample packing implementation | `sample_packing: true` |
| **Gradient Checkpointing** | Trading compute for memory | `gradient_checkpointing: true` |
| **Chunked Cross-Entropy** | Memory-efficient loss computation | Enabled via plugin |
| **Ring Attention** | Distributed attention across GPUs | Part of sequence parallelism |

### Distributed Training

| Term | Definition | Configuration |
|------|------------|---------------|
| **FSDP** | Fully Sharded Data Parallel | `fsdp:` configuration |
| **FSDP2** | FSDP version 2 with improved API | `fsdp_version: 2` |
| **DeepSpeed** | Microsoft's distributed training library | `deepspeed:` JSON config path |
| **ZeRO** | Zero Redundancy Optimizer stages | `zero1.json`, `zero2.json`, `zero3.json` |
| **TP** | Tensor Parallelism | `tensor_parallel_size:` |
| **SP** | Sequence Parallelism | `sequence_parallel_size:` |
| **CP** | Context Parallelism | `context_parallel_size:` |
| **HSDP** | Hybrid Sharded Data Parallel | `dp_shard_size:` + `dp_replicate_size:` |

### Configuration Terms

| Term | Definition | Example |
|------|------------|---------|
| **base_model** | HuggingFace model ID or local path | `meta-llama/Llama-3.1-8B` |
| **model_type** | Model architecture class | `LlamaForCausalLM` |
| **tokenizer_type** | Tokenizer class | `LlamaTokenizer` |
| **chat_template** | Jinja2 template for formatting conversations | `llama3`, `chatml` |
| **sequence_len** | Maximum sequence length | `4096` |
| **micro_batch_size** | Batch size per GPU | `2` |
| **gradient_accumulation_steps** | Steps to accumulate before update | `4` |
| **learning_rate** | Optimizer learning rate | `2e-5` |

### Data Formats

| Term | Definition | `type:` Value |
|------|------------|---------------|
| **Alpaca** | Stanford Alpaca instruction format | `alpaca` |
| **ShareGPT** | Conversation format from ShareGPT | `sharegpt` |
| **Chat Template** | Generic chat conversation format | `chat_template` |
| **Completion** | Raw text completion | `completion` |
| **Pretrain** | Pretraining corpus format | `pretrain` |
| **Bradley-Terry** | Preference pairs format | `bradley_terry.chat_template` |

### LoRA Configuration

| Term | Definition | Parameter |
|------|------------|-----------|
| **lora_r** | LoRA rank (dimensionality) | `lora_r: 16` |
| **lora_alpha** | LoRA scaling factor | `lora_alpha: 32` |
| **lora_dropout** | Dropout probability for LoRA | `lora_dropout: 0.05` |
| **lora_target_modules** | Modules to apply LoRA | `["q_proj", "v_proj"]` |
| **lora_target_linear** | Apply LoRA to all linear layers | `lora_target_linear: true` |

### Quantization Terms

| Term | Definition | Configuration |
|------|------------|---------------|
| **4-bit** | 4-bit quantization (NF4/FP4) | `load_in_4bit: true` |
| **8-bit** | 8-bit quantization | `load_in_8bit: true` |
| **GPTQ** | GPU-optimized quantization | `gptq: true` |
| **AWQ** | Activation-aware quantization | `awq: true` |
| **GGUF** | llama.cpp quantization format | Model file extension |
| **NF4** | NormalFloat4 quantization | `bnb_4bit_quant_type: nf4` |
| **FP8** | 8-bit floating point | `torchao` integration |
| **NVFP4** | NVIDIA's FP4 format | `qat.activation_dtype: nvfp4` |

## Axolotl-Specific Terms

### Internal Classes

| Class | Purpose | Location |
|-------|---------|----------|
| `AxolotlTrainer` | Main trainer with 7 mixins | `core/trainers/base.py` |
| `AxolotlInputConfig` | Main configuration schema | `utils/schemas/config.py` |
| `ModelLoader` | Model loading orchestrator | `loaders/model.py` |
| `PatchManager` | Monkey patch coordinator | `loaders/patch_manager.py` |
| `TrainerBuilderBase` | Abstract trainer factory | `core/builders/base.py` |
| `HFCausalTrainerBuilder` | SFT trainer builder | `core/builders/causal.py` |
| `HFRLTrainerBuilder` | RL trainer builder | `core/builders/rl.py` |
| `PromptTokenizingStrategy` | Dataset tokenization strategy | `prompt_tokenizers.py` |
| `TelemetryManager` | Usage analytics singleton | `telemetry/manager.py` |
| `PluginManager` | Plugin system coordinator | `integrations/base.py` |

### Configuration Shortcuts

| Shortcut | Expands To |
|----------|------------|
| `bf16: auto` | Auto-detect bf16 support |
| `chat_template: llama3` | Use LLaMA 3 chat format |
| `optimizer: adamw_bnb_8bit` | BitsAndBytes 8-bit AdamW |
| `lr_scheduler: cosine` | Cosine annealing with warmup |

### Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `AXOLOTL_DO_NOT_TRACK` | Disable telemetry | `0` (enabled) |
| `AXOLOTL_LOG_LEVEL` | Axolotl logging level | `INFO` |
| `LOG_LEVEL` | Third-party logging level | `WARNING` |
| `HF_HOME` | HuggingFace cache directory | `~/.cache/huggingface` |
| `WANDB_PROJECT` | WandB project name | - |

### CLI Commands

| Command | Purpose | Example |
|---------|---------|---------|
| `axolotl train` | Run training | `axolotl train config.yml` |
| `axolotl preprocess` | Preprocess and cache datasets | `axolotl preprocess config.yml` |
| `axolotl evaluate` | Evaluate model | `axolotl evaluate config.yml` |
| `axolotl merge` | Merge LoRA weights | `axolotl merge config.yml` |
| `axolotl fetch` | Download examples/configs | `axolotl fetch examples` |
| `axolotl inference` | Run inference | `axolotl inference config.yml` |

## HuggingFace Ecosystem Terms

### Transformers

| Term | Definition |
|------|------------|
| `PreTrainedModel` | Base class for all models |
| `AutoModelForCausalLM` | Auto-loading causal LM |
| `AutoTokenizer` | Auto-loading tokenizer |
| `TrainingArguments` | HF Trainer configuration |
| `Trainer` | HF training loop |

### PEFT

| Term | Definition |
|------|------------|
| `PeftModel` | Model with PEFT adapters |
| `PeftConfig` | PEFT adapter configuration |
| `LoraConfig` | LoRA-specific configuration |
| `get_peft_model` | Wrap model with adapters |

### Accelerate

| Term | Definition |
|------|------------|
| `Accelerator` | Distributed training coordinator |
| `PartialState` | Distributed state info |
| `prepare_model` | Prepare model for distributed |

## Common Abbreviations

| Abbreviation | Full Form |
|--------------|-----------|
| **LLM** | Large Language Model |
| **VLM** | Vision-Language Model |
| **RLHF** | Reinforcement Learning from Human Feedback |
| **PEFT** | Parameter-Efficient Fine-Tuning |
| **HF** | HuggingFace |
| **WandB** | Weights & Biases |
| **OOM** | Out of Memory |
| **VRAM** | Video RAM (GPU memory) |
| **MRO** | Method Resolution Order |
| **EOS** | End of Sequence (token) |
| **BOS** | Beginning of Sequence (token) |
| **MLP** | Multi-Layer Perceptron |

## Model Architecture Terms

| Term | Definition |
|------|------------|
| **Attention** | Self-attention mechanism |
| **MHA** | Multi-Head Attention |
| **MQA** | Multi-Query Attention |
| **GQA** | Grouped-Query Attention |
| **RoPE** | Rotary Position Embedding |
| **SwiGLU** | Swish-Gated Linear Unit |
| **GEGLU** | GELU-Gated Linear Unit |
| **RMSNorm** | Root Mean Square Normalization |
| **MoE** | Mixture of Experts |

## Debugging Terms

| Term | Definition | When You See It |
|------|------------|-----------------|
| **Gradient overflow** | Gradients too large | Training instability |
| **Loss spike** | Sudden loss increase | Learning rate too high |
| **Tokenization mismatch** | Special tokens differ | Model/tokenizer mismatch |
| **CUDA OOM** | GPU out of memory | Reduce batch size |
| **NaN loss** | Invalid loss value | Numerical instability |
