# Part 2: Deep Dive - The Training Pipeline

> **Analysis based on commit:** [`f5f21fb`](https://github.com/axolotl-ai-cloud/axolotl/tree/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71)

## What You'll Learn

- How Axolotl processes your YAML config into a running training job
- The model loading pipeline including patch management
- Dataset preparation and tokenization
- Trainer construction and the training loop

## Introduction

In Part 1, we explored Axolotl's architecture from 30,000 feet. Now let's get our hands dirty. We'll trace a training run from the moment you type `axolotl train config.yml` to when the model is saved.

I'll point to specific files and line numbers so you can follow along in the code. Let's dive in.

## Stage 1: CLI and Configuration Loading

Everything starts in the CLI layer. When you run `axolotl train config.yml`, you're invoking a Click command:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/cli/main.py

@cli.command()
@click.argument("config", type=click.Path(exists=True))
@click.option("--accelerate/--no-accelerate", default=True)
def train(config: str, accelerate: bool, **kwargs):
    """Train a model from configuration."""
    from axolotl.cli.train import do_train
    do_train(config=config, accelerate=accelerate, **kwargs)
```

The `do_train` function loads and validates configuration:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/cli/train.py

def do_train(config: str, **kwargs):
    # Load YAML into dict
    cfg = load_config(config, **kwargs)

    # Normalize and validate
    cfg = prepare_config(cfg)

    # Convert to DictDefault for attribute access
    cfg = DictDefault(cfg)

    # Now call the main training function
    train(cfg)
```

### Configuration Processing

The `prepare_config` function does several things:

1. **Normalize fields**: Convert deprecated field names to current ones
2. **Resolve dtype**: Auto-detect bf16 support based on hardware
3. **Detect model type**: Identify if it's LLaMA, Mistral, etc.
4. **Load distributed configs**: Parse DeepSpeed JSON if specified
5. **Validate with Pydantic**: Check all fields against the schema

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/utils/config/__init__.py

def prepare_config(cfg: dict) -> dict:
    # Normalize deprecated parameters
    cfg = normalize_config(cfg)

    # Detect hardware capabilities
    cfg = resolve_dtype(cfg)

    # Identify model family
    cfg = detect_model_type(cfg)

    # Validate against Pydantic schema
    AxolotlInputConfig(**cfg)

    return cfg
```

At this point, we have a validated configuration. Let's see how it becomes a training run.

## Stage 2: Model Loading

Model loading is orchestrated by the `ModelLoader` class. But before loading the model, we need to apply patches:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/loaders/model.py

class ModelLoader:
    def load(self) -> tuple[PreTrainedModel, PeftConfig | None]:
        # Step 1: Pre-load patches
        self.patch_manager.apply_pre_model_load_patches()

        # Step 2: Load the actual model
        model = self._initialize_model()

        # Step 3: Post-load patches
        self.patch_manager.apply_post_model_load_patches(model)

        # Step 4: Apply adapters (LoRA, etc.)
        model, peft_config = load_adapter(model, self.cfg)

        return model, peft_config
```

### Pre-Load Patches

The `PatchManager` applies optimizations that must be in place before the model is loaded:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/loaders/patch_manager.py

def apply_pre_model_load_patches(self):
    # Patch HuggingFace Trainer internals
    self._apply_transformers_patches()

    # Replace attention with Flash Attention
    if self.cfg.flash_attention:
        self._apply_flash_attention_patches()

    # Configure FSDP wrapping
    if self.cfg.fsdp:
        self._apply_fsdp_patches()

    # Set up quantization hooks
    if self.cfg.load_in_4bit or self.cfg.load_in_8bit:
        self._apply_quantization_patches()

    # Enable sample packing
    if self.cfg.sample_packing:
        self._apply_multipack_patches()

    # ... 15+ more patch methods
```

For example, Flash Attention patching replaces the default attention implementation:

```python
def _apply_flash_attention_patches(self):
    # Import the patched attention class
    from axolotl.monkeypatch.llama_attn_hijack_flash import (
        replace_llama_attn_with_flash_attn
    )

    # Replace LlamaAttention with FlashAttention version
    replace_llama_attn_with_flash_attn()
```

### Model Initialization

With patches in place, we load the model:

```python
def _initialize_model(self):
    # Determine model class
    if self.cfg.model_type:
        model_cls = getattr(transformers, self.cfg.model_type)
    else:
        model_cls = AutoModelForCausalLM

    # Load with appropriate settings
    model = model_cls.from_pretrained(
        self.cfg.base_model,
        torch_dtype=self.cfg.torch_dtype,
        device_map=self.cfg.device_map,
        trust_remote_code=self.cfg.trust_remote_code,
        attn_implementation=self.cfg.attn_implementation,
        # ... more options
    )

    return model
```

### Adapter Loading

If using LoRA or QLoRA, we wrap the model with PEFT:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/loaders/adapter.py

def load_adapter(model, cfg):
    if not cfg.adapter:
        return model, None

    if cfg.adapter in ("lora", "qlora"):
        return load_lora(model, cfg)
    elif cfg.adapter == "dora":
        return load_lora(model, cfg, use_dora=True)
    # ... other adapters

def load_lora(model, cfg, use_dora=False):
    # Create LoRA config
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        use_dora=use_dora,
    )

    # Wrap model
    model = get_peft_model(model, lora_config)

    return model, lora_config
```

## Stage 3: Dataset Preparation

While the model loads, we also prepare datasets. This happens in the `prepare_datasets` function:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/utils/data/sft.py

def prepare_datasets(cfg, tokenizer):
    # Check for cached preprocessed data
    dataset_hash = generate_dataset_hash_from_config(cfg)
    cached_path = f"{cfg.output_dir}/preprocessed_{dataset_hash}"

    if os.path.exists(cached_path):
        return load_preprocessed_dataset(cached_path)

    # Load raw datasets
    datasets = []
    for ds_cfg in cfg.datasets:
        ds = load_dataset_with_config(ds_cfg)
        datasets.append(ds)

    # Combine and shuffle
    combined = concatenate_datasets(datasets)

    # Tokenize using prompt strategy
    tokenized = tokenize_dataset(combined, cfg, tokenizer)

    # Optionally pack samples
    if cfg.sample_packing:
        tokenized = process_datasets_for_packing(tokenized, cfg)

    # Split train/eval
    train_dataset, eval_dataset = split_dataset(tokenized, cfg)

    return train_dataset, eval_dataset
```

### Prompt Tokenization Strategy

The key abstraction here is `PromptTokenizingStrategy`. Each dataset format has its own strategy:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/prompt_tokenizers.py

class PromptTokenizingStrategy(abc.ABC):
    """Abstract base for tokenization strategies."""

    def __init__(self, prompter, tokenizer, train_on_inputs=False):
        self.prompter = prompter
        self.tokenizer = tokenizer
        self.train_on_inputs = train_on_inputs

    @abc.abstractmethod
    def tokenize_prompt(self, prompt):
        """Convert a prompt dict to tokenized tensors."""
        pass

    def _tokenize(self, text: str, add_eos=True):
        """Common tokenization helper."""
        result = self.tokenizer(
            text,
            truncation=True,
            max_length=self.sequence_len,
            padding=False,
        )

        # Ensure EOS token
        if add_eos and result["input_ids"][-1] != self.tokenizer.eos_token_id:
            result["input_ids"].append(self.tokenizer.eos_token_id)
            result["attention_mask"].append(1)

        return result
```

For chat templates, the strategy uses Jinja2:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/prompt_strategies/chat_templates.py

class ChatTemplatePromptTokenizingStrategy(PromptTokenizingStrategy):
    def tokenize_prompt(self, prompt):
        # Format messages using chat template
        messages = prompt["messages"]
        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        # Tokenize
        result = self._tokenize(formatted)

        # Create labels (mask input if not training on inputs)
        labels = self._create_labels(result, messages)

        return {
            "input_ids": result["input_ids"],
            "attention_mask": result["attention_mask"],
            "labels": labels,
        }
```

### Sample Packing

If `sample_packing: true`, Axolotl concatenates multiple samples into one sequence for efficiency:

```python
# Conceptual example of sample packing
# Before packing:
# Sample 1: [tokens...] (300 tokens) + padding to 2048
# Sample 2: [tokens...] (500 tokens) + padding to 2048
# Sample 3: [tokens...] (200 tokens) + padding to 2048
# Total: 6144 tokens, 1000 actual content

# After packing:
# Packed: [Sample1][Sample2][Sample3][padding] (1000 + padding to 2048)
# Total: 2048 tokens, 1000 actual content
# 3x more efficient!
```

This is implemented through custom batch samplers that group samples intelligently.

## Stage 4: Trainer Construction

With model and datasets ready, we build the trainer:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/core/builders/causal.py

class HFCausalTrainerBuilder(TrainerBuilderBase):
    def build(self, total_num_steps):
        # Create training arguments
        training_args = self._create_training_args(total_num_steps)

        # Create data collator
        data_collator = self._create_data_collator()

        # Get callbacks
        callbacks = self.get_callbacks()

        # Instantiate trainer
        trainer = AxolotlTrainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            callbacks=callbacks,
        )

        # Apply any post-construction hooks
        plugin_manager = PluginManager.get_instance()
        plugin_manager.post_trainer_create(self.cfg, trainer)

        return trainer
```

### Training Arguments

The builder converts Axolotl config to HuggingFace `TrainingArguments`:

```python
def _create_training_args(self, total_num_steps):
    return TrainingArguments(
        output_dir=self.cfg.output_dir,
        num_train_epochs=self.cfg.num_epochs,
        per_device_train_batch_size=self.cfg.micro_batch_size,
        gradient_accumulation_steps=self.cfg.gradient_accumulation_steps,
        learning_rate=self.cfg.learning_rate,
        lr_scheduler_type=self.cfg.lr_scheduler,
        warmup_ratio=self.cfg.warmup_ratio,
        bf16=self.cfg.bf16,
        tf32=self.cfg.tf32,
        logging_steps=self.cfg.logging_steps,
        save_strategy=self.cfg.save_strategy,
        # ... many more options
    )
```

### Callbacks

Axolotl adds several callbacks for extended functionality:

```python
def get_callbacks(self):
    callbacks = super().get_callbacks()

    # Gradient accumulation logging
    if self.cfg.gradient_accumulation_steps > 1:
        callbacks.append(GradientAccumulationScheduler(...))

    # Memory optimization
    if self.cfg.gc_steps:
        callbacks.append(GCCallback(gc_steps=self.cfg.gc_steps))

    # Early stopping
    if self.cfg.early_stopping_patience:
        callbacks.append(EarlyStoppingCallback(...))

    return callbacks
```

## Stage 5: Training Execution

Finally, we run training:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/train.py#L596-L598

def execute_training(cfg, trainer, resume_from_checkpoint):
    # Determine if resuming
    checkpoint = resume_from_checkpoint if resume_from_checkpoint else None

    # Run training
    trainer.train(resume_from_checkpoint=checkpoint)
```

The `AxolotlTrainer` inherits from HuggingFace `Trainer`, so `trainer.train()` runs the standard training loop with our customizations.

### Inside the Training Loop

The training loop (inherited from HF Trainer) does:

1. **Iterate batches**: Get batches from DataLoader
2. **Forward pass**: Compute loss
3. **Backward pass**: Compute gradients
4. **Optimizer step**: Update weights
5. **Logging**: Record metrics
6. **Checkpointing**: Save model periodically
7. **Evaluation**: Run eval if configured

Axolotl's mixins customize this at various points:

```python
# PackingMixin customizes batch sampling
class PackingMixin:
    def _get_train_sampler(self):
        if self.args.sample_packing:
            return MultipackBatchSampler(...)
        return super()._get_train_sampler()

# OptimizerMixin customizes optimizer creation
class OptimizerMixin:
    def create_optimizer(self):
        if self.args.optimizer == "adamw_bnb_8bit":
            return bnb.optim.AdamW8bit(...)
        return super().create_optimizer()

# CheckpointSaveMixin customizes saving
class CheckpointSaveMixin:
    def _save_checkpoint(self, model, trial, metrics=None):
        # Custom checkpoint filtering
        if self.should_skip_checkpoint():
            return
        super()._save_checkpoint(model, trial, metrics)
```

## Stage 6: Model Saving

After training completes, we save the model:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/train.py#L600-L612

def save_trained_model(cfg, trainer, model, safe_serialization):
    # Clear GPU cache
    torch.cuda.empty_cache()

    # Handle FSDP/DeepSpeed state consolidation
    if is_distributed():
        model = consolidate_model_state(model)

    # Save model
    trainer.save_model(cfg.output_dir)

    # Save tokenizer
    tokenizer.save_pretrained(cfg.output_dir)

    # If LoRA, optionally merge weights
    if cfg.adapter and cfg.merge_lora_after_training:
        merge_lora_weights(model, cfg.output_dir)

    # Plugin post-save hooks
    PLUGIN_MANAGER.post_train(cfg, model)
```

## Data Flow Diagram

Let's visualize the complete data flow:

```
YAML Config
    │
    ▼
┌─────────────────────────────────┐
│ Load & Validate (Pydantic)      │
└─────────────────────────────────┘
    │
    ├─────────────┬─────────────┐
    │             │             │
    ▼             ▼             ▼
┌─────────┐ ┌──────────┐ ┌────────────┐
│ Model   │ │ Tokenizer│ │ Datasets   │
│ Loading │ │ Loading  │ │ Loading    │
└────┬────┘ └────┬─────┘ └─────┬──────┘
     │           │             │
     ▼           │             ▼
┌─────────┐      │      ┌────────────┐
│ Patches │      │      │ Tokenize   │
│ Applied │      │      │ (Strategy) │
└────┬────┘      │      └─────┬──────┘
     │           │            │
     ▼           │            ▼
┌─────────┐      │      ┌────────────┐
│ Adapter │      │      │ Pack       │
│ (LoRA)  │      │      │ (Optional) │
└────┬────┘      │      └─────┬──────┘
     │           │            │
     └─────────┬─┴────────────┘
               │
               ▼
      ┌─────────────────┐
      │ TrainerBuilder  │
      │ - Args          │
      │ - Collator      │
      │ - Callbacks     │
      └────────┬────────┘
               │
               ▼
      ┌─────────────────┐
      │ AxolotlTrainer  │
      │ .train()        │
      └────────┬────────┘
               │
               ▼
      ┌─────────────────┐
      │ Save Model      │
      │ - Merge LoRA    │
      │ - Push to Hub   │
      └─────────────────┘
```

## Key Takeaways

1. **Configuration is validated early** using Pydantic schemas. Errors surface before expensive operations.

2. **Patches are applied in phases** - pre-load (before model init), post-load (after model ready). This ensures optimizations are in place when needed.

3. **Dataset processing is strategy-based**. Each format has its own tokenization strategy, making it easy to add new formats.

4. **Trainer construction uses builder pattern**. Different training methods (SFT, DPO) have different builders.

5. **Mixins customize the training loop** at specific points without modifying the core loop.

6. **Plugin hooks enable extensions** at multiple points in the pipeline.

## Common Debugging Points

When training fails, check these in order:

1. **Configuration validation** (`utils/config/__init__.py`) - Did config pass validation?
2. **Model loading** (`loaders/model.py`) - Is the model loading correctly?
3. **Patch application** (`loaders/patch_manager.py`) - Are patches compatible with your model?
4. **Dataset tokenization** (`prompt_strategies/`) - Are samples tokenized correctly?
5. **Trainer construction** (`core/builders/`) - Are training args valid?

## Next Steps

In Part 3, we'll examine the design patterns in detail, with code examples showing how to extend Axolotl with custom functionality.

---

*Continue to [Part 3: Patterns and Practices in Axolotl](./03-patterns-practices.md)*
