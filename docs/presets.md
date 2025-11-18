# Configuration Presets

Axolotl's preset system simplifies configuration by providing pre-configured templates for common training scenarios. Instead of specifying 50+ configuration fields, you can use a preset and only override what you need.

## Quick Start

```yaml
# Minimal QLoRA config - 8 lines instead of 50+
preset: qlora-default

base_model: meta-llama/Llama-3.1-8B
datasets:
  - path: tatsu-lab/alpaca
    type: alpaca
output_dir: ./outputs/llama-qlora
```

## Available Presets

| Preset | Description | Use Case |
|--------|-------------|----------|
| `qlora-default` | QLoRA with 4-bit quantization | Memory-efficient fine-tuning |
| `lora-default` | LoRA without quantization | Standard fine-tuning |
| `full-finetune` | Full fine-tuning (no adapters) | Maximum quality training |
| `dpo` | Direct Preference Optimization | Preference learning |
| `orpo` | Odds Ratio Preference Optimization | Alternative preference learning |
| `multimodal` | Vision-Language model fine-tuning | Multimodal training |
| `sft-chat` | Supervised fine-tuning for chat | Chat model training |

### Viewing Preset Details

```bash
# List all available presets
axolotl presets list

# Show details of a specific preset
axolotl presets show qlora-default
```

## Using Presets

### Basic Usage

Specify a preset with the `preset` field:

```yaml
preset: qlora-default

base_model: meta-llama/Llama-3.1-8B
datasets:
  - path: my-dataset
    type: alpaca
output_dir: ./outputs
```

### Overriding Preset Values

Any value you specify will override the preset:

```yaml
preset: qlora-default

base_model: meta-llama/Llama-3.1-8B
lora_r: 64  # Override default of 16
learning_rate: 0.0001  # Override default of 0.0002
output_dir: ./outputs
```

### Extending Presets

Use `extends` for custom inheritance:

```yaml
extends: qlora-default

base_model: mistralai/Mistral-7B-v0.1
lora_r: 32
num_epochs: 5
output_dir: ./outputs
```

### No Preset (Full Control)

For complete control, use `preset: none`:

```yaml
preset: none

base_model: custom-model/path
model_type: CustomModelClass
adapter: lora
# ... all fields specified explicitly
```

## Creating Configs from Presets

Generate a configuration file template:

```bash
# Print to stdout
axolotl presets create qlora-default

# Save to file
axolotl presets create qlora-default -o my-config.yml
```

## Validating Configs

Validate your configuration with helpful explanations:

```bash
# Basic validation
axolotl presets validate config.yml

# With detailed explanations
axolotl presets validate config.yml --explain
```

## Auto-Detection

When using presets, Axolotl automatically detects:

- **Model type** - From base_model (e.g., LlamaForCausalLM)
- **Tokenizer type** - Based on model family
- **Chat template** - If not specified
- **Optimal settings** - Flash attention, bf16, etc.

You don't need to specify these fields unless you want to override the defaults:

```yaml
preset: qlora-default

# These are auto-detected:
# model_type: LlamaForCausalLM
# tokenizer_type: LlamaTokenizer
# flash_attention: true (if supported)
# bf16: true (if supported)

base_model: meta-llama/Llama-3.1-8B
datasets:
  - path: my-dataset
output_dir: ./outputs
```

## Smart Defaults

The preset system applies intelligent defaults based on:

- **Model size** - Batch size, gradient accumulation
- **Hardware** - Attention implementation, precision
- **Training method** - Learning rate, optimizer

### Example: Learning Rate Defaults

- QLoRA: 0.0002
- LoRA: 0.0003
- Full fine-tune: 2e-5

### Example: Batch Size Suggestions

The system suggests batch sizes based on available VRAM and model size to maximize training efficiency.

## Custom Presets

### User Preset Locations

Custom presets can be placed in:

- `~/.axolotl/presets/` - User-wide presets
- `./.axolotl/presets/` - Project-specific presets

### Creating Custom Presets

Create a YAML file in your preset directory:

```yaml
# ~/.axolotl/presets/my-custom.yml
name: my-custom
description: My custom configuration

extends: qlora-default

lora_r: 64
lora_alpha: 128
learning_rate: 5e-5
num_epochs: 5
```

Then use it:

```yaml
preset: my-custom

base_model: my-model
datasets:
  - path: my-data
output_dir: ./outputs
```

## Example Configurations

### DPO Training

```yaml
preset: dpo

base_model: mistralai/Mistral-7B-v0.1
datasets:
  - path: my_preference_data
    type: chat_template.default
    field_chosen: chosen
    field_rejected: rejected
output_dir: ./outputs/mistral-dpo

# Custom overrides
lora_r: 64
rl_beta: 0.05
```

### Multi-GPU Full Fine-tune

```yaml
preset: full-finetune

base_model: meta-llama/Llama-3.1-70B
datasets:
  - path: my_dataset
output_dir: ./outputs/llama-70b

# Multi-GPU config
fsdp: [full_shard, auto_wrap]
fsdp_config:
  fsdp_transformer_layer_cls_to_wrap: LlamaDecoderLayer
```

### Multimodal Training

```yaml
preset: multimodal

base_model: llava-hf/llava-1.5-7b-hf
processor_type: AutoProcessor
datasets:
  - path: my-image-data
    type: custom
output_dir: ./outputs/llava-finetune
```

## Backward Compatibility

Existing configurations continue to work exactly as before. The preset system is purely additive:

```yaml
# This still works - no preset required
base_model: meta-llama/Llama-3.1-8B
model_type: LlamaForCausalLM
tokenizer_type: LlamaTokenizer
load_in_4bit: true
adapter: qlora
lora_r: 16
# ... all explicit fields
```

## Migration Guide

### Before (50+ lines)

```yaml
base_model: meta-llama/Llama-3.1-8B
model_type: LlamaForCausalLM
tokenizer_type: LlamaTokenizer
load_in_4bit: true
adapter: qlora
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_modules: [q_proj, k_proj, v_proj, o_proj]
bf16: true
gradient_checkpointing: true
flash_attention: true
optimizer: adamw_bnb_8bit
lr_scheduler: cosine
learning_rate: 0.0002
warmup_ratio: 0.1
num_epochs: 3
micro_batch_size: 2
gradient_accumulation_steps: 4
datasets:
  - path: tatsu-lab/alpaca
    type: alpaca
output_dir: ./outputs
```

### After (8 lines)

```yaml
preset: qlora-default

base_model: meta-llama/Llama-3.1-8B
datasets:
  - path: tatsu-lab/alpaca
    type: alpaca
output_dir: ./outputs
num_epochs: 3
```

## Troubleshooting

### Preset Not Found

```bash
$ axolotl presets show my-preset
Error: Preset 'my-preset' not found.
```

Check available presets with `axolotl presets list` or verify your custom preset file location.

### Override Not Working

Ensure your override is at the top level of the config, not nested:

```yaml
# Correct
preset: qlora-default
lora_r: 64

# Incorrect - nested in preset
preset:
  name: qlora-default
  lora_r: 64  # This won't work
```

### Validation Errors

Use `--explain` to see what values come from the preset:

```bash
axolotl presets validate config.yml --explain
```
