"""
Generic transformer adapter for attention backend integration.

This adapter provides a fallback for models that don't have a specific adapter.
"""

import logging
from typing import Optional

from transformers import PreTrainedModel

from axolotl.backends.adapters.base import AdapterRegistry, ModelAdapter
from axolotl.backends.base import AttentionBackend

LOG = logging.getLogger(__name__)


@AdapterRegistry.register
class GenericTransformerAdapter(ModelAdapter):
    """
    Generic adapter for transformer models.

    This adapter provides basic support for models that don't have a
    specific adapter. It uses transformers' built-in attention implementation
    selection rather than patching.

    This is a fallback adapter with low priority.
    """

    model_types = [
        "generic",
        "transformer",
    ]
    priority = 0  # Lowest priority - used as fallback

    def patch_attention(
        self,
        model: PreTrainedModel,
        backend: AttentionBackend,
    ) -> None:
        """
        Apply generic attention patching.

        For the generic adapter, we rely on transformers' built-in
        attn_implementation parameter rather than direct patching.

        Args:
            model: The model to patch.
            backend: The attention backend to use.
        """
        # Store backend info on model config for reference
        if hasattr(model, "config"):
            model.config._attention_backend = backend.name

            # Map backend name to transformers attn_implementation
            attn_impl_map = {
                "flash_attention_2": "flash_attention_2",
                "flex_attention": "flex_attention",
                "xformers": "sdpa",  # xformers uses SDPA
                "eager": "eager",
            }

            impl = attn_impl_map.get(backend.name, "eager")
            model.config._attn_implementation = impl

        LOG.info(
            f"GenericTransformerAdapter: Set attention implementation to {backend.name}. "
            "Note: This adapter relies on transformers' built-in implementation selection."
        )

    def unpatch_attention(self, model: PreTrainedModel) -> None:
        """
        Remove generic attention configuration.

        Args:
            model: The model to unpatch.
        """
        if hasattr(model, "config"):
            if hasattr(model.config, "_attention_backend"):
                del model.config._attention_backend
            if hasattr(model.config, "_attn_implementation"):
                del model.config._attn_implementation

        LOG.info("GenericTransformerAdapter: Removed attention configuration")

    def supports_backend(self, backend: AttentionBackend) -> bool:
        """
        Check if this adapter supports the given backend.

        The generic adapter supports all backends but may not fully
        utilize their capabilities.
        """
        return True

    def get_attention_modules(self, model: PreTrainedModel) -> list:
        """
        Get all attention modules from a generic transformer model.

        Args:
            model: The model to get attention modules from.

        Returns:
            List of (name, module) tuples for attention modules.
        """
        attention_modules = []
        attention_keywords = ["attention", "attn", "self_attn", "cross_attn"]

        for name, module in model.named_modules():
            name_lower = name.lower()
            if any(keyword in name_lower for keyword in attention_keywords):
                # Filter out container modules
                if hasattr(module, "forward") and not hasattr(module, "children"):
                    attention_modules.append((name, module))
                elif not list(module.children()):
                    attention_modules.append((name, module))

        return attention_modules
