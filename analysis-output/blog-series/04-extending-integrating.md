# Part 4: Extending and Integrating Axolotl

> **Analysis based on commit:** [`f5f21fb`](https://github.com/axolotl-ai-cloud/axolotl/tree/f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71)

## What You'll Learn

- How to add custom dataset formats (prompt strategies)
- Creating plugins to extend Axolotl functionality
- Integrating with monitoring and experiment tracking
- Best practices for contributions

## Introduction

Axolotl's architecture is designed for extensibility. In Part 3, we saw the patterns that enable this. Now let's get practical: how do you actually extend Axolotl?

We'll cover three main extension points:
1. Adding new dataset formats via prompt strategies
2. Creating plugins for deeper integration
3. Integrating with external systems

## Adding a Custom Dataset Format

The most common extension is supporting a new dataset format. Let's walk through creating a prompt strategy for a hypothetical "instruction-response-reasoning" format.

### Step 1: Understand the Interface

All prompt strategies inherit from `PromptTokenizingStrategy`:

```python
# Key method to implement
class PromptTokenizingStrategy(abc.ABC):
    @abc.abstractmethod
    def tokenize_prompt(self, prompt) -> dict:
        """
        Args:
            prompt: Dict with dataset fields

        Returns:
            Dict with 'input_ids', 'attention_mask', 'labels'
        """
        pass
```

### Step 2: Create Your Strategy

```python
# src/axolotl/prompt_strategies/reasoning.py

from axolotl.prompt_tokenizers import PromptTokenizingStrategy

class ReasoningPromptTokenizer(PromptTokenizingStrategy):
    """
    Strategy for instruction-response-reasoning format.

    Expected prompt format:
    {
        "instruction": "What is 2+2?",
        "reasoning": "2+2 requires adding two twos together...",
        "response": "4"
    }
    """

    def tokenize_prompt(self, prompt):
        instruction = prompt["instruction"]
        reasoning = prompt.get("reasoning", "")
        response = prompt["response"]

        # Format the prompt
        if reasoning:
            full_text = (
                f"### Instruction:\n{instruction}\n\n"
                f"### Reasoning:\n{reasoning}\n\n"
                f"### Response:\n{response}"
            )
        else:
            full_text = (
                f"### Instruction:\n{instruction}\n\n"
                f"### Response:\n{response}"
            )

        # Tokenize
        result = self._tokenize(full_text, add_eos_token=True)

        # Create labels
        input_ids = result["input_ids"]
        labels = input_ids.copy()

        # Mask input if not training on inputs
        if not self.train_on_inputs:
            # Find where response starts
            response_marker = self.tokenizer.encode(
                "### Response:\n",
                add_special_tokens=False
            )
            response_start = self._find_subsequence(input_ids, response_marker)

            if response_start:
                labels[:response_start] = [-100] * response_start

        return {
            "input_ids": input_ids,
            "attention_mask": result["attention_mask"],
            "labels": labels,
        }

    def _find_subsequence(self, sequence, subsequence):
        """Find starting index of subsequence in sequence."""
        n = len(subsequence)
        for i in range(len(sequence) - n + 1):
            if sequence[i:i+n] == subsequence:
                return i + n
        return None
```

### Step 3: Register Your Strategy

Add your strategy to the loader:

```python
# In src/axolotl/utils/data/sft.py or similar

def get_tokenization_strategy(dataset_config, tokenizer):
    ds_type = dataset_config.get("type")

    # ... existing types ...

    elif ds_type == "reasoning":
        from axolotl.prompt_strategies.reasoning import ReasoningPromptTokenizer
        return ReasoningPromptTokenizer(
            prompter=None,
            tokenizer=tokenizer,
            train_on_inputs=dataset_config.get("train_on_inputs", False),
        )
```

### Step 4: Use in Configuration

```yaml
# config.yml
datasets:
  - path: my_reasoning_dataset
    type: reasoning
    train_on_inputs: false
```

### Testing Your Strategy

```python
# tests/prompt_strategies/test_reasoning.py

def test_reasoning_tokenization(llama_tokenizer):
    strategy = ReasoningPromptTokenizer(
        prompter=None,
        tokenizer=llama_tokenizer,
        train_on_inputs=False,
    )

    prompt = {
        "instruction": "What is 2+2?",
        "reasoning": "Adding two plus two...",
        "response": "4",
    }

    result = strategy.tokenize_prompt(prompt)

    # Verify structure
    assert "input_ids" in result
    assert "attention_mask" in result
    assert "labels" in result

    # Verify lengths match
    assert len(result["input_ids"]) == len(result["labels"])

    # Verify input is masked
    assert -100 in result["labels"]
```

## Creating a Plugin

Plugins are more powerful than prompt strategies—they can hook into multiple points in the training pipeline.

### Example: Custom Metric Logging Plugin

Let's create a plugin that logs custom metrics during training.

```python
# src/axolotl/integrations/custom_metrics/__init__.py

import logging
from axolotl.integrations.base import BasePlugin
from transformers import TrainerCallback

LOG = logging.getLogger(__name__)


class CustomMetricsCallback(TrainerCallback):
    """Callback to log custom metrics during training."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.step_count = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            # Add custom metrics
            logs["custom/step_efficiency"] = (
                state.global_step / max(state.epoch, 0.001)
            )

            if "loss" in logs:
                # Track loss trend
                logs["custom/loss_delta"] = (
                    logs["loss"] - getattr(self, "prev_loss", logs["loss"])
                )
                self.prev_loss = logs["loss"]


class CustomMetricsPlugin(BasePlugin):
    """Plugin that adds custom metrics to training logs."""

    def register(self, cfg: dict):
        LOG.info("CustomMetricsPlugin registered")
        self.cfg = cfg

    def add_callbacks_pre_trainer(self, cfg, model):
        """Add our custom callback before trainer starts."""
        return [CustomMetricsCallback(cfg)]

    def post_train(self, cfg, model):
        """Called after training completes."""
        LOG.info("Training complete, final metrics logged")
```

### Using the Plugin

```yaml
# config.yml
plugins:
  - axolotl.integrations.custom_metrics.CustomMetricsPlugin
```

### Plugin Hooks Reference

Here's when each hook is called:

| Hook | Timing | Use Case |
|------|--------|----------|
| `register(cfg)` | Plugin registration | Validate config, store settings |
| `load_datasets(cfg)` | Dataset loading | Custom data loading |
| `pre_model_load(cfg)` | Before model init | Apply patches, set up environment |
| `post_model_load(cfg, model)` | After model loaded | Modify model, add hooks |
| `pre_trainer_build(cfg)` | Before trainer built | Modify training args |
| `post_trainer_create(cfg, trainer)` | After trainer built | Modify trainer, add callbacks |
| `create_optimizer(cfg, trainer)` | Optimizer creation | Custom optimizer |
| `create_lr_scheduler(cfg, ...)` | Scheduler creation | Custom LR schedule |
| `add_callbacks_pre_trainer(cfg, model)` | Before trainer | Add callbacks |
| `add_callbacks_post_trainer(cfg, trainer)` | After trainer | Add callbacks with trainer access |
| `post_train(cfg, model)` | After training | Cleanup, final logging |

### Advanced Plugin: Model Modification

```python
class ModelModificationPlugin(BasePlugin):
    """Plugin that modifies model after loading."""

    def post_model_load(self, cfg, model):
        # Freeze certain layers
        if cfg.get("freeze_embeddings", False):
            for param in model.get_input_embeddings().parameters():
                param.requires_grad = False
            LOG.info("Froze input embeddings")

        # Add custom forward hooks
        if cfg.get("log_activations", False):
            self._add_activation_hooks(model)

    def _add_activation_hooks(self, model):
        def hook(module, input, output):
            # Log activation statistics
            if hasattr(output, "mean"):
                LOG.debug(f"{module.__class__.__name__}: mean={output.mean():.4f}")

        for name, module in model.named_modules():
            if "attention" in name.lower():
                module.register_forward_hook(hook)
```

## Integrating with External Systems

### WandB Integration

Axolotl has built-in WandB support, but you can extend it:

```yaml
# config.yml
use_wandb: true
wandb_project: my_project
wandb_run_id: custom_run_id
wandb_entity: my_team
wandb_name: experiment_v1
```

Custom WandB logging via plugin:

```python
class WandBExtensionPlugin(BasePlugin):
    def post_trainer_create(self, cfg, trainer):
        import wandb

        # Log model architecture
        wandb.config.update({
            "model_params": sum(p.numel() for p in trainer.model.parameters()),
            "trainable_params": sum(
                p.numel() for p in trainer.model.parameters() if p.requires_grad
            ),
        })

        # Log config as artifact
        artifact = wandb.Artifact("config", type="config")
        artifact.add_file(cfg.axolotl_config_path)
        wandb.log_artifact(artifact)
```

### Custom Checkpoint Saving

```python
class CheckpointPlugin(BasePlugin):
    """Plugin for custom checkpoint handling."""

    def post_trainer_create(self, cfg, trainer):
        # Override save behavior
        original_save = trainer.save_model

        def custom_save(output_dir=None, **kwargs):
            # Call original
            original_save(output_dir, **kwargs)

            # Additional saves
            if cfg.get("save_optimizer_state", False):
                self._save_optimizer(trainer, output_dir)

            if cfg.get("upload_to_s3", False):
                self._upload_to_s3(output_dir, cfg.s3_bucket)

        trainer.save_model = custom_save

    def _upload_to_s3(self, local_path, bucket):
        import boto3
        s3 = boto3.client("s3")
        # Upload logic...
```

## Common Integration Patterns

### Pattern 1: Early Stopping with Custom Logic

```python
class CustomEarlyStoppingCallback(TrainerCallback):
    def __init__(self, patience=3, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.wait = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        current_loss = metrics.get("eval_loss", float("inf"))

        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.wait = 0
        else:
            self.wait += 1

        if self.wait >= self.patience:
            control.should_training_stop = True
            LOG.info(f"Early stopping triggered after {self.wait} evals")
```

### Pattern 2: Dynamic Learning Rate

```python
class DynamicLRPlugin(BasePlugin):
    def create_lr_scheduler(self, cfg, trainer, optimizer, num_steps):
        if cfg.get("use_dynamic_lr", False):
            from torch.optim.lr_scheduler import ReduceLROnPlateau

            return ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=2,
                verbose=True,
            )
        return None  # Use default scheduler
```

### Pattern 3: Gradient Monitoring

```python
class GradientMonitorCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 100 == 0:
            model = kwargs.get("model")
            if model:
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.data.norm(2).item() ** 2
                total_norm = total_norm ** 0.5

                LOG.info(f"Step {state.global_step}: grad_norm={total_norm:.4f}")
```

## Best Practices for Extensions

### 1. Keep Extensions Isolated

```python
# Good: Self-contained plugin
class MyPlugin(BasePlugin):
    def __init__(self):
        self.state = {}  # Internal state

    def post_model_load(self, cfg, model):
        self.state["model_type"] = type(model).__name__
```

### 2. Handle Missing Dependencies Gracefully

```python
class OptionalFeaturePlugin(BasePlugin):
    def register(self, cfg):
        try:
            import optional_library
            self.library = optional_library
            self.enabled = True
        except ImportError:
            LOG.warning("optional_library not installed, feature disabled")
            self.enabled = False

    def post_model_load(self, cfg, model):
        if not self.enabled:
            return
        # Use self.library...
```

### 3. Provide Clear Logging

```python
class VerbosePlugin(BasePlugin):
    def register(self, cfg):
        LOG.info(f"VerbosePlugin registered with config keys: {list(cfg.keys())}")

    def post_model_load(self, cfg, model):
        param_count = sum(p.numel() for p in model.parameters())
        LOG.info(f"Model loaded: {param_count:,} parameters")

    def post_train(self, cfg, model):
        LOG.info("Training complete")
```

### 4. Test Your Extensions

```python
# tests/integrations/test_my_plugin.py

def test_plugin_registration():
    plugin = MyPlugin()
    cfg = {"key": "value"}

    plugin.register(cfg)

    assert plugin.enabled

def test_plugin_callbacks():
    plugin = MyPlugin()
    callbacks = plugin.add_callbacks_pre_trainer({}, None)

    assert len(callbacks) > 0
    assert isinstance(callbacks[0], MyCallback)
```

## Contribution Workflow

### 1. Fork and Clone

```bash
git clone https://github.com/YOUR_USERNAME/axolotl.git
cd axolotl
```

### 2. Set Up Development Environment

```bash
pip install -e ".[dev]"
pre-commit install
```

### 3. Create Feature Branch

```bash
git checkout -b feature/my-new-strategy
```

### 4. Make Changes

Follow the patterns shown above.

### 5. Run Tests

```bash
# Unit tests
pytest tests/prompt_strategies/test_my_strategy.py

# Linting
ruff check src/

# Type checking
mypy src/axolotl/
```

### 6. Submit PR

Include:
- Description of the change
- Example configuration
- Test coverage
- Documentation updates

## Key Takeaways

1. **Prompt strategies** are the simplest extension point - implement `tokenize_prompt()`

2. **Plugins** provide hooks into the entire pipeline - use for deeper integration

3. **Callbacks** are great for monitoring and metrics - add via plugins

4. **Test your extensions** - Use small models and datasets

5. **Follow patterns** - Look at existing implementations for guidance

6. **Log clearly** - Help users debug configuration issues

## Next Steps

In Part 5, we'll dive into Axolotl's performance optimizations - Flash Attention, sample packing, distributed training, and more.

---

*Continue to [Part 5: Performance Optimization Deep Dive](./05-performance-analysis.md)*
