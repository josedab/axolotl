"""
Model adapters for the attention backend system.

Adapters provide model-specific logic for integrating attention backends
with different model architectures.
"""

from axolotl.backends.adapters.base import AdapterRegistry, ModelAdapter

# Import and register all built-in adapters
from axolotl.backends.adapters.llama import LlamaAdapter
from axolotl.backends.adapters.mistral import MistralAdapter
from axolotl.backends.adapters.generic import GenericTransformerAdapter

__all__ = [
    "ModelAdapter",
    "AdapterRegistry",
    "LlamaAdapter",
    "MistralAdapter",
    "GenericTransformerAdapter",
]
