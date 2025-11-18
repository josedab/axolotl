# RFC-0003: Configuration Schema Documentation Generator

**Status:** Draft
**Author:** Codebase Analysis
**Created:** 2025-11-18
**Commit:** f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71

## Summary

Create an automated documentation generator that produces comprehensive configuration reference docs from the Pydantic schema definitions, ensuring documentation stays in sync with code.

## Motivation

Axolotl's configuration has 150+ fields across 17 Pydantic mixin classes. The current documentation process is manual, leading to:

1. **Outdated docs:** New fields added without documentation
2. **Inconsistent descriptions:** Field descriptions vary in quality
3. **Missing examples:** Many fields lack usage examples
4. **No validation info:** Min/max values, defaults not documented

### Current Pain Points

From the analysis:

```python
# Some fields well documented
lora_r: int = Field(..., ge=1, description="LoRA rank")

# Others sparse
micro_batch_size: int  # No description, no constraints
```

Users frequently ask "what does X config option do?" in Discord.

## Detailed Design

### Architecture

```
Pydantic Schemas  →  Doc Generator  →  Markdown/HTML
     ↓                    ↓
Type Info           Field Metadata
Validators          Descriptions
Defaults            Examples
```

### Implementation

#### Doc Generator Script

```python
# scripts/generate_config_docs.py

from pydantic import BaseModel
from pydantic.fields import FieldInfo
from axolotl.utils.schemas.config import AxolotlInputConfig
import inspect

def generate_docs():
    """Generate markdown documentation from Pydantic schema."""
    config_class = AxolotlInputConfig

    # Get all fields
    fields = config_class.model_fields

    # Group by mixin class
    groups = group_fields_by_mixin(config_class)

    # Generate markdown
    markdown = "# Configuration Reference\n\n"

    for group_name, group_fields in groups.items():
        markdown += f"## {group_name}\n\n"
        markdown += generate_field_table(group_fields)
        markdown += "\n"

    return markdown


def generate_field_table(fields: dict[str, FieldInfo]) -> str:
    """Generate markdown table for fields."""
    table = "| Field | Type | Default | Description |\n"
    table += "|-------|------|---------|-------------|\n"

    for name, field in fields.items():
        field_type = get_type_string(field.annotation)
        default = field.default if field.default is not None else "Required"
        description = field.description or "No description"

        table += f"| `{name}` | `{field_type}` | `{default}` | {description} |\n"

    return table


def group_fields_by_mixin(config_class) -> dict:
    """Group fields by their source mixin class."""
    groups = {}

    for base in config_class.__mro__:
        if hasattr(base, "model_fields"):
            group_name = base.__name__
            if group_name not in groups:
                groups[group_name] = {}

            for name, field in base.model_fields.items():
                if name not in groups.get("seen", set()):
                    groups[group_name][name] = field
                    groups.setdefault("seen", set()).add(name)

    del groups["seen"]
    return groups
```

### Output Format

#### Markdown (Primary)

```markdown
# Configuration Reference

## ModelInputConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `base_model` | `str` | Required | HuggingFace model ID or local path |
| `model_type` | `str` | `None` | Model architecture class name |
| `tokenizer_type` | `str` | `None` | Tokenizer class name |

### Examples

```yaml
base_model: meta-llama/Llama-3.1-8B
model_type: LlamaForCausalLM
```

## LoraConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `adapter` | `str` | `None` | Adapter type: lora, qlora, dora |
| `lora_r` | `int` | `8` | LoRA rank (1-64 typical) |
| `lora_alpha` | `float` | `16` | LoRA scaling factor |
```

#### HTML (Generated from Markdown)

Use existing Quarto documentation pipeline.

### Schema Enhancements

Add more metadata to Pydantic fields:

```python
# Enhanced field definitions
from pydantic import Field

class LoraConfig(BaseModel):
    lora_r: int = Field(
        default=8,
        ge=1,
        le=256,
        description="LoRA rank - higher values = more parameters",
        json_schema_extra={
            "examples": [8, 16, 32],
            "category": "LoRA",
            "see_also": ["lora_alpha", "lora_dropout"],
        }
    )

    lora_alpha: float = Field(
        default=16,
        gt=0,
        description="LoRA scaling factor, typically 2x lora_r",
        json_schema_extra={
            "examples": [16, 32],
            "formula": "effective_lr = lr * (lora_alpha / lora_r)",
        }
    )
```

### CI Integration

```yaml
# .github/workflows/docs.yml

jobs:
  generate-docs:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Generate config docs
        run: python scripts/generate_config_docs.py > docs/config-reference.md

      - name: Check for changes
        run: |
          git diff --exit-code docs/config-reference.md || \
            echo "::warning::Config docs are out of date"
```

## Example Usage

### Generating Docs

```bash
# Generate markdown
python scripts/generate_config_docs.py > docs/config-reference.md

# Generate JSON schema
python scripts/generate_config_docs.py --format json > docs/schema.json
```

### Viewing Generated Docs

```markdown
## HyperparametersConfig

| Field | Type | Default | Constraints | Description |
|-------|------|---------|-------------|-------------|
| `learning_rate` | `float` | `3e-4` | `> 0` | Optimizer learning rate |
| `num_epochs` | `int` | `1` | `≥ 1` | Number of training epochs |
| `micro_batch_size` | `int` | `1` | `≥ 1` | Batch size per GPU |
| `gradient_accumulation_steps` | `int` | `1` | `≥ 1` | Steps between updates |

### Related Configuration

- `optimizer`: Optimizer type (adamw, adamw_8bit, etc.)
- `lr_scheduler`: Learning rate schedule (cosine, linear)
- `warmup_ratio`: Warmup proportion of training
```

## Implementation Plan

### Phase 1: Basic Generator (Week 1)
- Create doc generation script
- Extract fields, types, defaults, descriptions
- Generate markdown tables
- Add to documentation build

### Phase 2: Enhanced Metadata (Week 2)
- Add examples to all fields
- Add cross-references (see_also)
- Add constraints display
- Group fields by category

### Phase 3: CI Integration
- Add workflow to check docs are current
- Auto-generate on schema changes
- Publish to docs site

## Backwards Compatibility

No breaking changes. This adds documentation tooling.

## Alternatives Considered

### 1. Manual Documentation

Continue current approach.

**Cons:** Always out of date, inconsistent

### 2. Sphinx autodoc

Use Sphinx's Pydantic plugin.

**Pros:** Standard tool
**Cons:** Less control over format, different from existing docs

### 3. MkDocs with pydantic-autodoc

**Pros:** Popular, good output
**Cons:** Would require migrating from Quarto

### Decision

Custom generator chosen for:
- Full control over output format
- Integrates with existing Quarto setup
- Can add Axolotl-specific features

## Open Questions

1. **Should we generate JSON Schema for IDE autocompletion?**
   - Yes, would help with YAML validation

2. **How to handle deprecated fields?**
   - Mark with `deprecated=True` in field, show in docs

3. **Should examples be runnable?**
   - Could add validation step in CI

## Success Criteria

- [ ] All 150+ fields documented
- [ ] Examples for common use cases
- [ ] Auto-generated on schema changes
- [ ] Published to docs.axolotl.ai

## Effort Estimation

**Total:** 1-2 weeks

| Task | Days |
|------|------|
| Basic generator | 2 |
| Metadata enhancements | 3 |
| CI integration | 1 |
| Documentation | 1 |
| Testing | 2 |

## Rollback Strategy

Documentation generation is additive. Can simply stop running the generator and maintain docs manually.
