# Part 3: Patterns and Practices in Axolotl

> **Analysis based on commit:** [`f5f21fb`](https://github.com/axolotl-ai-cloud/axolotl/tree/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71)

## What You'll Learn

- The specific design patterns Axolotl employs and why
- How to read and understand pattern implementations in the code
- Error handling and resilience patterns
- Testing approaches and quality practices

## Introduction

Design patterns get a bad rap sometimes. People see "AbstractFactoryBuilderStrategy" and roll their eyes. But in a codebase as flexible as Axolotl—supporting 50+ models, 8+ training methods, and distributed training—patterns aren't academic exercises. They're survival mechanisms.

In this post, we'll examine the patterns that make Axolotl maintainable and how they're implemented in practice.

## Pattern 1: Strategy Pattern for Prompt Tokenization

**Problem**: Different datasets have different formats (Alpaca, ShareGPT, chat templates, etc.). How do we handle 48+ formats without massive if/else chains?

**Solution**: Strategy pattern. Each format is a class implementing a common interface.

### The Interface

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/prompt_tokenizers.py

class PromptTokenizingStrategy(abc.ABC):
    """Abstract base for all tokenization strategies."""

    def __init__(self, prompter, tokenizer, train_on_inputs=False,
                 sequence_len=2048):
        self.prompter = prompter
        self.tokenizer = tokenizer
        self.train_on_inputs = train_on_inputs
        self.sequence_len = sequence_len

    @abc.abstractmethod
    def tokenize_prompt(self, prompt) -> dict:
        """Convert prompt to input_ids, attention_mask, labels."""
        pass

    def _tokenize(self, text: str, add_eos_token=True):
        """Shared tokenization helper."""
        result = self.tokenizer(
            text,
            truncation=True,
            max_length=self.sequence_len,
            padding=False,
        )

        if add_eos_token:
            if result["input_ids"][-1] != self.tokenizer.eos_token_id:
                result["input_ids"].append(self.tokenizer.eos_token_id)
                result["attention_mask"].append(1)

        return result
```

### Concrete Implementations

**Alpaca Format:**

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/prompt_strategies/alpaca.py

class AlpacaChatPromptTokenizer(PromptTokenizingStrategy):
    def tokenize_prompt(self, prompt):
        # Extract fields
        instruction = prompt["instruction"]
        input_text = prompt.get("input", "")
        output = prompt["output"]

        # Format as Alpaca template
        if input_text:
            full_prompt = (
                f"### Instruction:\n{instruction}\n\n"
                f"### Input:\n{input_text}\n\n"
                f"### Response:\n{output}"
            )
        else:
            full_prompt = (
                f"### Instruction:\n{instruction}\n\n"
                f"### Response:\n{output}"
            )

        # Tokenize
        result = self._tokenize(full_prompt)

        # Create labels (optionally mask input)
        labels = result["input_ids"].copy()
        if not self.train_on_inputs:
            # Mask everything before "### Response:\n"
            response_start = self._find_response_start(result["input_ids"])
            labels[:response_start] = [-100] * response_start

        return {
            "input_ids": result["input_ids"],
            "attention_mask": result["attention_mask"],
            "labels": labels,
        }
```

**Chat Template Format:**

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/prompt_strategies/chat_templates.py

class ChatTemplatePromptTokenizingStrategy(PromptTokenizingStrategy):
    def tokenize_prompt(self, prompt):
        messages = prompt["messages"]

        # Apply Jinja2 chat template
        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        result = self._tokenize(formatted)

        # Mask non-assistant turns
        labels = self._create_turn_labels(result["input_ids"], messages)

        return {
            "input_ids": result["input_ids"],
            "attention_mask": result["attention_mask"],
            "labels": labels,
        }
```

### Strategy Selection

```python
# Simplified from utils/data/sft.py
def get_tokenization_strategy(dataset_config, tokenizer):
    ds_type = dataset_config.get("type", "alpaca")

    if ds_type == "alpaca":
        return AlpacaChatPromptTokenizer(tokenizer=tokenizer)
    elif ds_type == "chat_template":
        return ChatTemplatePromptTokenizingStrategy(tokenizer=tokenizer)
    elif ds_type == "sharegpt":
        return ShareGPTPromptTokenizer(tokenizer=tokenizer)
    # ... 45+ more types
```

### Why This Pattern Works

1. **Easy to add formats**: New format = new class implementing one method
2. **Easy to test**: Each strategy can be tested in isolation
3. **Clear contracts**: The abstract class defines what must be implemented
4. **Shared code**: Common logic in base class methods

## Pattern 2: Builder Pattern for Trainer Construction

**Problem**: Creating a trainer requires many steps: training args, callbacks, optimizer, scheduler. Different training methods need different configurations.

**Solution**: Builder pattern. Each training method has a builder that knows how to assemble its trainer.

### The Abstract Builder

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/core/builders/base.py

class TrainerBuilderBase(abc.ABC):
    """Template method pattern for trainer construction."""

    def __init__(self, cfg, model, tokenizer, processor=None):
        self.cfg = cfg
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor

        # Dependencies can be injected
        self._train_dataset = None
        self._eval_dataset = None
        self._peft_config = None

    @property
    def train_dataset(self):
        return self._train_dataset

    @train_dataset.setter
    def train_dataset(self, dataset):
        self._train_dataset = dataset

    @abstractmethod
    def build(self, total_num_steps) -> Trainer:
        """Each builder implements specific construction logic."""
        pass

    def get_callbacks(self) -> list[TrainerCallback]:
        """Hook for callback customization."""
        callbacks = []

        # Plugin extension point
        plugin_manager = PluginManager.get_instance()
        callbacks.extend(
            plugin_manager.add_callbacks_pre_trainer(self.cfg, self.model)
        )

        # Standard callbacks
        if self.cfg.gc_steps:
            callbacks.append(GCCallback(gc_steps=self.cfg.gc_steps))

        if self.cfg.use_wandb:
            callbacks.append(
                SaveAxolotlConfigtoWandBCallback(self.cfg.axolotl_config_path)
            )

        return callbacks

    def _create_training_args(self, total_num_steps):
        """Common training args creation."""
        return TrainingArguments(
            output_dir=self.cfg.output_dir,
            num_train_epochs=self.cfg.num_epochs,
            learning_rate=self.cfg.learning_rate,
            # ... many more
        )
```

### Concrete Builders

**SFT Builder:**

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/core/builders/causal.py

class HFCausalTrainerBuilder(TrainerBuilderBase):
    """Builder for supervised fine-tuning."""

    def build(self, total_num_steps):
        training_args = self._create_training_args(total_num_steps)
        callbacks = self.get_callbacks()
        data_collator = self._create_data_collator()

        trainer = AxolotlTrainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            callbacks=callbacks,
        )

        return trainer

    def _create_data_collator(self):
        # SFT-specific collator
        if self.cfg.sample_packing:
            return DataCollatorForSeq2Seq(...)
        return default_data_collator
```

**RL Builder:**

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/core/builders/rl.py

class HFRLTrainerBuilder(TrainerBuilderBase):
    """Builder for RL training methods (DPO, ORPO, etc.)."""

    def __init__(self, cfg, model, tokenizer, processor=None):
        super().__init__(cfg, model, tokenizer, processor)
        self._model_ref = None  # Reference model for DPO

    def build(self, total_num_steps):
        training_args = self._create_rl_training_args(total_num_steps)
        callbacks = self.get_callbacks()

        # Different trainers for different RL methods
        if self.cfg.rl == "dpo":
            trainer = AxolotlDPOTrainer(
                model=self.model,
                ref_model=self._model_ref,
                args=training_args,
                train_dataset=self.train_dataset,
                tokenizer=self.tokenizer,
                callbacks=callbacks,
            )
        elif self.cfg.rl == "orpo":
            trainer = AxolotlORPOTrainer(...)
        elif self.cfg.rl == "kto":
            trainer = AxolotlKTOTrainer(...)

        return trainer
```

### Builder Usage

```python
# From train.py
def setup_trainer(cfg, model, tokenizer, train_dataset, eval_dataset):
    # Select builder based on config
    if cfg.rl:
        builder = HFRLTrainerBuilder(cfg, model, tokenizer)
    else:
        builder = HFCausalTrainerBuilder(cfg, model, tokenizer)

    # Inject dependencies
    builder.train_dataset = train_dataset
    builder.eval_dataset = eval_dataset

    # Build trainer
    total_steps = calculate_total_steps(cfg, train_dataset)
    trainer = builder.build(total_steps)

    return trainer
```

## Pattern 3: Mixin Composition for Trainer Features

**Problem**: The trainer needs many features: sample packing, custom optimizers, checkpointing, distributed training. How do we organize this without a god class?

**Solution**: Mixin composition. Each feature is a mixin class that can be mixed into the trainer.

### The Composition

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/core/trainers/base.py

class AxolotlTrainer(
    PackingMixin,              # Sample packing
    SchedulerMixin,            # LR scheduling
    OptimizerMixin,            # Optimizer creation
    RngLoaderMixin,            # Reproducibility
    CheckpointSaveMixin,       # Checkpointing
    ActivationOffloadingMixin, # Memory optimization
    DistributedParallelMixin,  # Distributed training
    Trainer,                   # HF Trainer base
):
    """Trainer composed from specialized mixins."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._stored_metrics = defaultdict(lambda: defaultdict(list))
```

### Example Mixin: PackingMixin

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/core/trainers/mixins/packing.py

class PackingMixin:
    """Mixin for sample packing functionality."""

    def _get_train_sampler(self):
        """Override to use multipack sampler."""
        if self.args.sample_packing:
            return MultipackBatchSampler(
                self.train_dataset,
                batch_size=self.args.per_device_train_batch_size,
                drop_last=True,
            )
        return super()._get_train_sampler()

    def _create_multipack_sampler(self, dataset, batch_size):
        """Create efficient packing sampler."""
        lengths = [len(sample["input_ids"]) for sample in dataset]
        return MultipackDistributedBatchSampler(
            lengths,
            batch_size=batch_size,
            num_replicas=self.args.world_size,
            rank=self.args.process_index,
        )
```

### Example Mixin: OptimizerMixin

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/core/trainers/mixins/optimizer.py

class OptimizerMixin:
    """Mixin for custom optimizer creation."""

    def create_optimizer(self):
        """Override to support custom optimizers."""
        opt_name = self.args.optim

        if opt_name == "adamw_bnb_8bit":
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(
                self.model.parameters(),
                lr=self.args.learning_rate,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
            )
        elif opt_name == "lion_8bit":
            import bitsandbytes as bnb
            return bnb.optim.Lion8bit(
                self.model.parameters(),
                lr=self.args.learning_rate,
            )
        elif opt_name == "galore_adamw":
            return GaLoreAdamW(...)

        # Fall back to HF Trainer's optimizer
        return super().create_optimizer()
```

### Why Mixins Work Here

1. **Separation of concerns**: Each mixin handles one feature
2. **Composable**: Mix and match features as needed
3. **Overridable**: Each mixin overrides specific Trainer methods
4. **Testable**: Test each mixin independently

### The Trade-off

Complex Method Resolution Order (MRO). With 7 mixins, `super()` calls can be confusing:

```python
# MRO for AxolotlTrainer
AxolotlTrainer.__mro__ == (
    AxolotlTrainer,
    PackingMixin,
    SchedulerMixin,
    OptimizerMixin,
    RngLoaderMixin,
    CheckpointSaveMixin,
    ActivationOffloadingMixin,
    DistributedParallelMixin,
    Trainer,
    # ... HF Trainer's parents
)
```

When `OptimizerMixin.create_optimizer()` calls `super().create_optimizer()`, it goes to `RngLoaderMixin`, then `CheckpointSaveMixin`, etc., until it reaches `Trainer`.

## Pattern 4: Plugin System with Hooks

**Problem**: Third-party integrations (TRL, diffusion training) need to hook into the training pipeline without modifying core code.

**Solution**: Plugin system with defined hooks.

### The Plugin Interface

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/integrations/base.py

class BasePlugin:
    """Abstract plugin with lifecycle hooks."""

    def register(self, cfg: dict):
        """Called when plugin is registered with config."""
        pass

    def load_datasets(self, cfg, preprocess=False):
        """Custom dataset loading."""
        return None

    def pre_model_load(self, cfg):
        """Before model initialization."""
        pass

    def post_model_load(self, cfg, model):
        """After model is loaded."""
        pass

    def pre_trainer_build(self, cfg):
        """Before trainer construction."""
        pass

    def post_trainer_create(self, cfg, trainer):
        """After trainer is built."""
        pass

    def create_optimizer(self, cfg, trainer):
        """Custom optimizer creation."""
        return None

    def create_lr_scheduler(self, cfg, trainer, optimizer, num_steps):
        """Custom LR scheduler creation."""
        return None

    def add_callbacks_pre_trainer(self, cfg, model):
        """Add callbacks before trainer."""
        return []

    def add_callbacks_post_trainer(self, cfg, trainer):
        """Add callbacks after trainer."""
        return []

    def post_train(self, cfg, model):
        """After training completes."""
        pass
```

### Plugin Manager

```python
class PluginManager:
    """Singleton managing all registered plugins."""

    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = PluginManager()
        return cls._instance

    def __init__(self):
        self.plugins: list[BasePlugin] = []

    def register(self, plugin: BasePlugin, cfg: dict):
        plugin.register(cfg)
        self.plugins.append(plugin)

    def post_model_load(self, cfg, model):
        for plugin in self.plugins:
            plugin.post_model_load(cfg, model)

    def add_callbacks_pre_trainer(self, cfg, model):
        callbacks = []
        for plugin in self.plugins:
            callbacks.extend(plugin.add_callbacks_pre_trainer(cfg, model))
        return callbacks
```

### Example Plugin: CutCrossEntropyPlugin

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/integrations/cut_cross_entropy/__init__.py

class CutCrossEntropyPlugin(BasePlugin):
    """Plugin for memory-efficient cross-entropy loss."""

    def post_model_load(self, cfg, model):
        # Replace standard cross-entropy with chunked version
        from cut_cross_entropy import apply_cce

        apply_cce(model)
        LOG.info("Applied Cut Cross Entropy for memory efficiency")
```

### Plugin Usage in Config

```yaml
# config.yml
plugins:
  - axolotl.integrations.cut_cross_entropy.CutCrossEntropyPlugin
  - axolotl.integrations.liger.LigerPlugin
```

## Pattern 5: Decorator for Error Telemetry

**Problem**: We want to capture errors for telemetry without cluttering business logic with try/except.

**Solution**: Decorator pattern.

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/telemetry/errors.py

def send_errors(func):
    """Decorator that captures and reports errors."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            # Send error telemetry
            telemetry_manager = TelemetryManager.get_instance()
            telemetry_manager.send_error(
                error_type=type(e).__name__,
                error_message=str(e),
                stack_trace=traceback.format_exc(),
            )
            # Re-raise for normal handling
            raise

    return wrapper
```

### Usage

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/train.py#L562

@send_errors
def train(cfg: DictDefault, dataset_meta: TrainDatasetMeta):
    """Main training function - errors are automatically captured."""
    # ... training logic
```

## Error Handling Patterns

### Graceful Degradation

When a feature isn't available, Axolotl degrades gracefully:

```python
# Try to import Flash Attention, fall back to default
try:
    from flash_attn import flash_attn_func
    HAS_FLASH_ATTN = True
except ImportError:
    HAS_FLASH_ATTN = False
    LOG.warning("Flash Attention not available, using default attention")

def get_attention_implementation(cfg):
    if cfg.flash_attention and HAS_FLASH_ATTN:
        return "flash_attention_2"
    elif cfg.flex_attention:
        return "flex_attention"
    else:
        return "eager"
```

### Signal Handling

Graceful shutdown on Ctrl+C:

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/src/axolotl/train.py

def setup_signal_handler(cfg, model, safe_serialization):
    """Set up handler for graceful interrupt."""

    def signal_handler(sig, frame):
        LOG.info("Received interrupt signal, saving checkpoint...")

        # Save current state
        model.save_pretrained(
            f"{cfg.output_dir}/interrupted",
            safe_serialization=safe_serialization,
        )

        LOG.info(f"Checkpoint saved to {cfg.output_dir}/interrupted")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
```

## Testing Patterns

### Fixture-Based Testing

```python
# https://github.com/axolotl-ai-cloud/axolotl/blob/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71/tests/conftest.py

@pytest.fixture(scope="session")
def llama_tokenizer():
    """Session-scoped tokenizer fixture (downloaded once)."""
    return AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")

@pytest.fixture
def basic_config(tmp_path):
    """Function-scoped config fixture with temp output dir."""
    return {
        "base_model": "HuggingFaceTB/SmolLM2-135M",
        "output_dir": str(tmp_path / "output"),
        "micro_batch_size": 1,
        "num_epochs": 1,
    }
```

### E2E Testing with Small Models

```python
# tests/e2e/test_lora.py

def test_lora_training(basic_config, llama_tokenizer, tmp_path):
    """End-to-end test for LoRA training."""
    # Configure for LoRA
    basic_config["adapter"] = "lora"
    basic_config["lora_r"] = 8
    basic_config["lora_alpha"] = 16

    # Create small dataset
    dataset = create_test_dataset(tmp_path, num_samples=10)
    basic_config["datasets"] = [{"path": str(dataset)}]

    # Run training
    model, tokenizer, trainer = train(basic_config)

    # Verify LoRA weights were created
    assert hasattr(model, "peft_config")
    assert "lora" in str(type(model)).lower()
```

## Key Takeaways

1. **Strategy pattern** handles format diversity - 48+ dataset formats as separate classes

2. **Builder pattern** encapsulates complex construction - Different training methods, same interface

3. **Mixin composition** separates cross-cutting concerns - Each feature isolated, composable

4. **Plugin hooks** enable extensibility - Third parties can extend without modifying core

5. **Decorator pattern** separates concerns - Telemetry without cluttering business logic

6. **Graceful degradation** improves reliability - Features unavailable? Fall back gracefully

## Next Steps

In Part 4, we'll look at how to extend Axolotl with custom functionality - adding new dataset formats, training methods, and integrations.

---

*Continue to [Part 4: Extending and Integrating Axolotl](./04-extending-integrating.md)*
