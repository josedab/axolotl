# RFC-0005: Abstract Optimization Backend System

**Status:** Draft
**Author:** Codebase Analysis
**Created:** 2025-11-18
**Commit:** f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71

## Summary

Introduce a plugin-based system for attention implementations and other optimizations, replacing the current model-specific monkey patching approach with a more maintainable abstraction layer.

## Motivation

Currently, Axolotl uses model-specific monkey patches for optimizations:

```python
# Current: Separate patch files for each model
axolotl/monkeypatch/
├── llama_attn_hijack_flash.py      # LLaMA Flash Attention
├── llama_attn_hijack_xformers.py   # LLaMA xFormers
├── mistral_attn_hijack_flash.py    # Mistral Flash Attention
├── falcon_hijack.py                # Falcon
├── btlm_hijack.py                  # BTLM
├── stablelm_hijack.py              # StableLM
└── ... (10+ more files)
```

### Problems

1. **Code duplication:** Each model needs its own patch file, but logic is similar
2. **Maintenance burden:** HF Transformers updates break patches
3. **Hard to add models:** New model = new patch file(s)
4. **Hard to add optimizations:** New attention = update all patch files
5. **Complex patch ordering:** PatchManager must know dependencies

### Goal

Enable this instead:

```yaml
# config.yml
attention_backend: flash_attention_2
```

And have it work for all supported models through a unified abstraction.

## Detailed Design

### Architecture Overview

```
┌─────────────────────────────────────────┐
│           Configuration                  │
│    attention_backend: flash_attention_2 │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│       Backend Registry                   │
│  ┌─────────────────────────────────┐    │
│  │ FlashAttention2Backend          │    │
│  │ XFormersBackend                 │    │
│  │ FlexAttentionBackend            │    │
│  │ EagerAttentionBackend           │    │
│  └─────────────────────────────────┘    │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│       Model Adapter Layer                │
│  ┌─────────────────────────────────┐    │
│  │ LlamaAdapter                    │    │
│  │ MistralAdapter                  │    │
│  │ FalconAdapter                   │    │
│  │ GenericTransformerAdapter       │    │
│  └─────────────────────────────────┘    │
└─────────────────────────────────────────┘
```

### Backend Interface

```python
# src/axolotl/backends/base.py

from abc import ABC, abstractmethod
from typing import Optional
import torch

class AttentionBackend(ABC):
    """Abstract base class for attention implementations."""

    name: str
    requires_cuda: bool = True
    supports_gqa: bool = True  # Grouped Query Attention
    supports_sliding_window: bool = False

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend can be used in current environment."""
        pass

    @abstractmethod
    def attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        causal: bool = True,
        dropout_p: float = 0.0,
        scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Compute attention output."""
        pass

    def supports_model(self, model_type: str) -> bool:
        """Check if backend supports this model type."""
        return True  # Default: support all

    def get_memory_efficient_attention(self):
        """Return memory-efficient variant if available."""
        return self.attention
```

### Backend Implementations

```python
# src/axolotl/backends/flash_attention.py

class FlashAttention2Backend(AttentionBackend):
    name = "flash_attention_2"
    supports_sliding_window = True

    def is_available(self) -> bool:
        try:
            import flash_attn
            return True
        except ImportError:
            return False

    def attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        causal: bool = True,
        dropout_p: float = 0.0,
        scale: Optional[float] = None,
    ) -> torch.Tensor:
        from flash_attn import flash_attn_func

        # Flash Attention expects (batch, seqlen, nheads, headdim)
        return flash_attn_func(
            query, key, value,
            dropout_p=dropout_p,
            causal=causal,
            softmax_scale=scale,
        )
```

```python
# src/axolotl/backends/flex_attention.py

class FlexAttentionBackend(AttentionBackend):
    name = "flex_attention"
    requires_cuda = True

    def is_available(self) -> bool:
        import torch
        return hasattr(torch.nn.functional, "scaled_dot_product_attention")

    def attention(self, query, key, value, **kwargs):
        import torch.nn.functional as F

        return F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=kwargs.get("attention_mask"),
            dropout_p=kwargs.get("dropout_p", 0.0),
            is_causal=kwargs.get("causal", True),
            scale=kwargs.get("scale"),
        )
```

### Backend Registry

```python
# src/axolotl/backends/registry.py

class BackendRegistry:
    """Registry of available attention backends."""

    _backends: dict[str, type[AttentionBackend]] = {}

    @classmethod
    def register(cls, backend_class: type[AttentionBackend]):
        cls._backends[backend_class.name] = backend_class
        return backend_class

    @classmethod
    def get(cls, name: str) -> AttentionBackend:
        if name not in cls._backends:
            raise ValueError(f"Unknown backend: {name}")
        return cls._backends[name]()

    @classmethod
    def get_best_available(cls, model_type: str) -> AttentionBackend:
        """Get best available backend for a model type."""
        priority = [
            "flash_attention_2",
            "flex_attention",
            "xformers",
            "eager",
        ]

        for name in priority:
            if name in cls._backends:
                backend = cls._backends[name]()
                if backend.is_available() and backend.supports_model(model_type):
                    return backend

        return cls._backends["eager"]()

# Register backends
@BackendRegistry.register
class FlashAttention2Backend(AttentionBackend):
    ...

@BackendRegistry.register
class FlexAttentionBackend(AttentionBackend):
    ...
```

### Model Adapter Layer

```python
# src/axolotl/backends/adapters/base.py

class ModelAdapter(ABC):
    """Adapts a model to use pluggable attention backend."""

    model_types: list[str]  # Model types this adapter handles

    @abstractmethod
    def patch_attention(self, model, backend: AttentionBackend):
        """Patch model to use the given attention backend."""
        pass

    @abstractmethod
    def unpatch_attention(self, model):
        """Remove patches from model."""
        pass
```

```python
# src/axolotl/backends/adapters/llama.py

class LlamaAdapter(ModelAdapter):
    model_types = ["llama", "llama2", "llama3", "codellama"]

    def patch_attention(self, model, backend: AttentionBackend):
        """Patch LLaMA model to use given backend."""
        from transformers.models.llama.modeling_llama import LlamaAttention

        # Create patched forward method
        def new_forward(self, hidden_states, attention_mask=None, **kwargs):
            # Project to Q, K, V
            query = self.q_proj(hidden_states)
            key = self.k_proj(hidden_states)
            value = self.v_proj(hidden_states)

            # Reshape for attention
            query = self._reshape_for_attention(query)
            key = self._reshape_for_attention(key)
            value = self._reshape_for_attention(value)

            # Apply RoPE
            query, key = self.rotary_emb(query, key, **kwargs)

            # Use backend for attention
            attn_output = backend.attention(
                query, key, value,
                attention_mask=attention_mask,
                causal=True,
                dropout_p=self.attention_dropout if self.training else 0.0,
            )

            # Output projection
            return self.o_proj(attn_output)

        # Store original and patch
        LlamaAttention._original_forward = LlamaAttention.forward
        LlamaAttention.forward = new_forward

    def unpatch_attention(self, model):
        from transformers.models.llama.modeling_llama import LlamaAttention

        if hasattr(LlamaAttention, "_original_forward"):
            LlamaAttention.forward = LlamaAttention._original_forward
            del LlamaAttention._original_forward
```

### Integration with PatchManager

```python
# Updated patch_manager.py

class PatchManager:
    def __init__(self, cfg, model_config, inference=False):
        self.cfg = cfg
        self.backend = self._get_attention_backend()
        self.adapter = self._get_model_adapter()

    def _get_attention_backend(self):
        if self.cfg.attention_backend:
            return BackendRegistry.get(self.cfg.attention_backend)
        return BackendRegistry.get_best_available(self.cfg.model_type)

    def _get_model_adapter(self):
        return AdapterRegistry.get_for_model(self.cfg.model_type)

    def apply_attention_patches(self, model):
        """New unified method for attention patching."""
        if self.adapter and self.backend:
            self.adapter.patch_attention(model, self.backend)
            LOG.info(f"Using {self.backend.name} for attention")
```

## Example Usage

### Configuration

```yaml
# config.yml
base_model: meta-llama/Llama-3.1-8B

# Explicit backend selection
attention_backend: flash_attention_2

# Or auto-select best available
attention_backend: auto
```

### Adding a New Backend

```python
# my_custom_backend.py

from axolotl.backends.base import AttentionBackend
from axolotl.backends.registry import BackendRegistry

@BackendRegistry.register
class MyCustomBackend(AttentionBackend):
    name = "my_custom"

    def is_available(self):
        try:
            import my_custom_lib
            return True
        except ImportError:
            return False

    def attention(self, query, key, value, **kwargs):
        import my_custom_lib
        return my_custom_lib.attention(query, key, value)
```

### Adding Model Support

```python
# my_model_adapter.py

from axolotl.backends.adapters.base import ModelAdapter, AdapterRegistry

@AdapterRegistry.register
class MyModelAdapter(ModelAdapter):
    model_types = ["my_model"]

    def patch_attention(self, model, backend):
        # Model-specific patching logic
        ...
```

## Implementation Plan

### Phase 1: Core Infrastructure (Week 1)
- Define backend abstract base
- Implement backend registry
- Create adapter interface
- Migrate Flash Attention to new system

### Phase 2: Migrate Existing Backends (Week 2)
- Migrate xFormers
- Migrate Flex Attention
- Create eager (baseline) backend
- Update PatchManager to use new system

### Phase 3: Migrate Model Adapters (Week 3)
- Create LLaMA adapter
- Create Mistral adapter
- Create generic transformer adapter
- Deprecate old patch files

### Phase 4: Documentation & Cleanup
- Document backend interface
- Write migration guide
- Remove deprecated code
- Performance benchmarks

## Backwards Compatibility

### Config Changes

```yaml
# Old config (still works)
flash_attention: true

# New config (preferred)
attention_backend: flash_attention_2
```

### Deprecation Path

1. **Phase 1:** Old config options work, emit deprecation warning
2. **Phase 2:** Old config options still work, stronger warning
3. **Phase 3:** Remove old config options

## Alternatives Considered

### 1. Keep Current Approach

Continue with model-specific patches.

**Cons:** Maintenance burden grows with each model/optimization

### 2. Upstream to HuggingFace

Contribute patches to Transformers.

**Pros:** Reduced maintenance
**Cons:** Slower iteration, may not accept all optimizations

### 3. Wrapper Models

Create wrapper classes for each model.

**Cons:** Doesn't work well with PEFT, complex

### Decision

Backend abstraction chosen because:
- Clear separation of concerns
- Easy to add new backends
- Easy to support new models
- Reduces code duplication
- More testable

## Open Questions

1. **How to handle model-specific optimizations?**
   - Some optimizations only work for specific models

2. **Performance overhead of abstraction?**
   - Need benchmarks to ensure negligible

3. **How to handle deprecated backends?**
   - Registry versioning?

## Success Criteria

- [ ] New backend added in <100 lines
- [ ] New model supported in <200 lines
- [ ] No performance regression (within 1%)
- [ ] All existing configs continue working
- [ ] Reduced total lines of code in monkeypatch/

## Effort Estimation

**Total:** 2-3 weeks

| Task | Days |
|------|------|
| Core infrastructure | 3 |
| Migrate backends | 4 |
| Migrate adapters | 5 |
| Testing | 2 |
| Documentation | 1 |

## Rollback Strategy

Keep old patch files during transition. If issues arise:

```python
# In PatchManager
if cfg.use_legacy_patches:
    self._apply_legacy_patches()
else:
    self._apply_backend_patches()
```
