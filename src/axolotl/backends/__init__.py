"""
Abstract Optimization Backend System for Axolotl.

This module provides a plugin-based system for attention implementations and other
optimizations, replacing model-specific monkey patching with a more maintainable
abstraction layer.

Example usage:
    from axolotl.backends import BackendRegistry, AttentionBackend

    # Get a specific backend
    backend = BackendRegistry.get("flash_attention_2")

    # Get the best available backend for a model
    backend = BackendRegistry.get_best_available("llama")

    # Register a custom backend
    @BackendRegistry.register
    class MyCustomBackend(AttentionBackend):
        name = "my_custom"
        ...
"""

from axolotl.backends.base import AttentionBackend
from axolotl.backends.registry import BackendRegistry

# Import and register all built-in backends
from axolotl.backends.flash_attention import FlashAttention2Backend
from axolotl.backends.flex_attention import FlexAttentionBackend
from axolotl.backends.xformers_backend import XFormersBackend
from axolotl.backends.eager import EagerAttentionBackend

__all__ = [
    "AttentionBackend",
    "BackendRegistry",
    "FlashAttention2Backend",
    "FlexAttentionBackend",
    "XFormersBackend",
    "EagerAttentionBackend",
]
