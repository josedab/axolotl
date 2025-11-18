# RFC-0006: Configuration Simplification and Presets

**Status:** Draft
**Author:** Codebase Analysis
**Created:** 2025-11-18
**Commit:** f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71

## Summary

Introduce a hierarchical configuration system with presets and smart defaults, reducing the typical config from 50+ fields to 10-15 while maintaining full customization capability.

## Motivation

Axolotl's configuration has 150+ fields, overwhelming new users:

```yaml
# Current: Many fields required for simple LoRA training
base_model: meta-llama/Llama-3.1-8B
model_type: LlamaForCausalLM
tokenizer_type: LlamaTokenizer
load_in_8bit: false
load_in_4bit: true
adapter: qlora
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_linear: true
# ... 40+ more lines for a basic QLoRA config
```

### Problems

1. **High barrier to entry:** New users copy-paste examples without understanding
2. **Redundant fields:** Many fields have obvious defaults (e.g., `model_type` from `base_model`)
3. **No composition:** Can't inherit from templates
4. **Error-prone:** Easy to misconfigure related fields

## Detailed Design

### Proposed Configuration Format

```yaml
# New: Minimal config for same result
preset: qlora-default

base_model: meta-llama/Llama-3.1-8B
datasets:
  - path: my_dataset
    type: alpaca
output_dir: ./outputs
```

### Preset System

#### Built-in Presets

```yaml
# presets/qlora-default.yml
name: qlora-default
description: Standard QLoRA configuration for fine-tuning

adapter: qlora
load_in_4bit: true
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_linear: true

bf16: auto
gradient_checkpointing: true
flash_attention: true
sample_packing: true

optimizer: adamw_bnb_8bit
lr_scheduler: cosine
learning_rate: 0.0002
warmup_ratio: 0.1
num_epochs: 3
micro_batch_size: 2
gradient_accumulation_steps: 4
```

```yaml
# presets/full-finetune.yml
name: full-finetune
description: Full fine-tuning (no adapters)

adapter: null
bf16: auto
gradient_checkpointing: true
flash_attention: true

optimizer: adamw_torch_fused
lr_scheduler: cosine
learning_rate: 2e-5
num_epochs: 3
```

```yaml
# presets/dpo.yml
name: dpo
description: Direct Preference Optimization
extends: qlora-default

rl: dpo
rl_beta: 0.1
```

#### Preset Inheritance

```yaml
# User config can extend presets
extends: qlora-default

base_model: meta-llama/Llama-3.1-8B

# Override specific values
lora_r: 32  # Higher rank
learning_rate: 0.0001  # Lower LR
```

### Auto-Detection System

```python
# Auto-detect fields from base_model
def auto_configure(cfg):
    model_id = cfg.base_model

    # Auto-detect model_type
    if not cfg.model_type:
        cfg.model_type = detect_model_type(model_id)

    # Auto-detect tokenizer_type
    if not cfg.tokenizer_type:
        cfg.tokenizer_type = detect_tokenizer_type(model_id)

    # Auto-detect chat_template
    if not cfg.chat_template:
        cfg.chat_template = detect_chat_template(model_id)

    # Auto-select attention implementation
    if not cfg.attention_backend:
        cfg.attention_backend = detect_best_attention()

    return cfg
```

### Configuration Loading Flow

```
User Config
    │
    ▼
┌─────────────────────────┐
│ Load Preset (if any)    │
│ presets/qlora-default   │
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│ Apply User Overrides    │
│ User's custom values    │
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│ Auto-Detection          │
│ model_type, tokenizer   │
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│ Apply Smart Defaults    │
│ bf16, batch size, etc   │
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│ Validation              │
│ Pydantic schema check   │
└─────────────────────────┘
```

### Smart Defaults

```python
def apply_smart_defaults(cfg):
    # Batch size based on model size and available VRAM
    if not cfg.micro_batch_size:
        model_size = estimate_model_size(cfg.base_model)
        available_vram = get_available_vram()
        cfg.micro_batch_size = suggest_batch_size(model_size, available_vram)

    # Gradient accumulation to achieve effective batch
    if not cfg.gradient_accumulation_steps:
        target_effective_batch = 32
        cfg.gradient_accumulation_steps = (
            target_effective_batch // cfg.micro_batch_size
        )

    # Learning rate based on training method
    if not cfg.learning_rate:
        if cfg.adapter == "qlora":
            cfg.learning_rate = 0.0002
        elif cfg.adapter == "lora":
            cfg.learning_rate = 0.0003
        else:
            cfg.learning_rate = 2e-5

    return cfg
```

### Example Configurations

#### Simple QLoRA

```yaml
# 8 lines instead of 50+
preset: qlora-default

base_model: meta-llama/Llama-3.1-8B
datasets:
  - path: tatsu-lab/alpaca
    type: alpaca
output_dir: ./outputs/llama-qlora
num_epochs: 3
```

#### Custom DPO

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
learning_rate: 5e-5
```

#### Full Fine-tune with Multi-GPU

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

#### Explicit (No Preset)

```yaml
# Full control, no preset
preset: none

base_model: custom-model/path
model_type: CustomModelClass
tokenizer_type: CustomTokenizer

adapter: lora
lora_r: 8
lora_alpha: 16
lora_dropout: 0.1

# ... full explicit config
```

### CLI Enhancements

```bash
# List available presets
axolotl presets list

# Show preset details
axolotl presets show qlora-default

# Create config from preset
axolotl presets create qlora-default > config.yml

# Validate config with explanations
axolotl validate config.yml --explain
```

### Preset CLI Output

```bash
$ axolotl presets list

Available Presets:
  qlora-default     Standard QLoRA configuration
  lora-default      Standard LoRA configuration
  full-finetune     Full fine-tuning (no adapters)
  dpo               Direct Preference Optimization
  orpo              Odds Ratio Preference Optimization
  multimodal        Vision-Language model fine-tuning

Use 'axolotl presets show <name>' for details.
```

```bash
$ axolotl presets show qlora-default

Preset: qlora-default
Description: Standard QLoRA configuration for fine-tuning

Configuration:
  adapter: qlora
  load_in_4bit: true
  lora_r: 16
  lora_alpha: 32
  ...

Usage:
  preset: qlora-default
  base_model: your-model-here
  datasets:
    - path: your-dataset
  output_dir: ./outputs
```

## Implementation Plan

### Phase 1: Preset Infrastructure (Week 1-2)
- Create preset loader
- Implement inheritance system
- Build preset library (5 presets)
- Add CLI commands

### Phase 2: Auto-Detection (Week 3)
- Model type detection
- Tokenizer detection
- Chat template detection
- Hardware detection

### Phase 3: Smart Defaults (Week 4)
- Batch size suggestion
- Learning rate defaults
- Optimizer selection
- Memory optimization defaults

### Phase 4: Migration & Documentation (Week 5-6)
- Migration guide
- Update all examples
- Document presets
- Deprecation warnings

## Backwards Compatibility

### Full Compatibility

Existing configs continue to work exactly as before:

```yaml
# This still works
base_model: meta-llama/Llama-3.1-8B
model_type: LlamaForCausalLM
tokenizer_type: LlamaTokenizer
# ... all 50 fields
```

### Gradual Migration

1. **Now:** Both formats work
2. **v1.0:** Deprecation warnings for redundant fields
3. **v2.0:** Remove ability to specify auto-detected fields

### Migration Examples

```yaml
# Before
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

# After
preset: qlora-default

base_model: meta-llama/Llama-3.1-8B
datasets:
  - path: tatsu-lab/alpaca
    type: alpaca
output_dir: ./outputs
```

## Alternatives Considered

### 1. Keep Current System

No changes to configuration.

**Cons:** High barrier to entry, config errors

### 2. Wizard-Based Configuration

Interactive CLI to generate configs.

**Pros:** User-friendly
**Cons:** Doesn't help with config sharing/reproduction

### 3. Python API Only

Remove YAML, use Python config.

**Cons:** Higher barrier, less portable

### Decision

Presets with inheritance chosen for:
- Backward compatible
- Reduces cognitive load
- Configs still shareable
- Full customization available

## Open Questions

1. **Where to store custom presets?**
   - `~/.axolotl/presets/` for user presets?

2. **How to version presets?**
   - Presets may change between versions

3. **Should presets be in main repo or separate?**
   - Community preset repository?

## Success Criteria

- [ ] Average config size reduced 50%
- [ ] New user can train first model in 5 minutes
- [ ] 100% backward compatibility
- [ ] 5+ built-in presets
- [ ] Documentation updated

## Effort Estimation

**Total:** 4-6 weeks

| Task | Weeks |
|------|-------|
| Preset infrastructure | 1.5 |
| Auto-detection | 1 |
| Smart defaults | 1 |
| CLI enhancements | 0.5 |
| Documentation | 1 |
| Testing | 1 |

## Rollback Strategy

Since existing configs work unchanged, rollback is simply:

1. Remove preset loading code
2. Remove auto-detection
3. Return to current behavior

Users with preset-based configs would need to expand them.
