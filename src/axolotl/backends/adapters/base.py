"""
Base classes for model adapters.
"""

import logging
from abc import ABC, abstractmethod
from typing import Optional

from transformers import PreTrainedModel

from axolotl.backends.base import AttentionBackend

LOG = logging.getLogger(__name__)


class AdapterError(Exception):
    """Base exception for adapter-related errors."""

    pass


class AdapterNotFoundError(AdapterError):
    """Raised when no adapter is found for a model type."""

    pass


class ModelAdapter(ABC):
    """
    Abstract base class for model adapters.

    Model adapters provide the logic to integrate attention backends with
    specific model architectures. They handle the model-specific details
    of patching attention implementations.

    Attributes:
        model_types: List of model types this adapter handles.
        priority: Priority for adapter selection (higher = preferred).

    Example:
        @AdapterRegistry.register
        class MyModelAdapter(ModelAdapter):
            model_types = ["my_model"]

            def patch_attention(self, model, backend):
                # Apply backend to model's attention layers
                ...

            def unpatch_attention(self, model):
                # Remove patches
                ...
    """

    model_types: list[str] = []
    priority: int = 0

    @abstractmethod
    def patch_attention(
        self,
        model: PreTrainedModel,
        backend: AttentionBackend,
    ) -> None:
        """
        Patch model to use the given attention backend.

        Args:
            model: The model to patch.
            backend: The attention backend to use.
        """
        pass

    @abstractmethod
    def unpatch_attention(self, model: PreTrainedModel) -> None:
        """
        Remove attention patches from model.

        Args:
            model: The model to unpatch.
        """
        pass

    def supports_backend(self, backend: AttentionBackend) -> bool:
        """
        Check if this adapter supports the given backend.

        Args:
            backend: The attention backend to check.

        Returns:
            True if the adapter supports the backend, False otherwise.
        """
        return True  # Default: support all backends

    def get_attention_modules(self, model: PreTrainedModel) -> list:
        """
        Get all attention modules from the model.

        This is a helper method that can be overridden for model-specific
        attention module discovery.

        Args:
            model: The model to get attention modules from.

        Returns:
            List of attention modules.
        """
        attention_modules = []
        for name, module in model.named_modules():
            if "attention" in name.lower() or "attn" in name.lower():
                attention_modules.append((name, module))
        return attention_modules

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model_types={self.model_types!r})"


class AdapterRegistry:
    """
    Registry of model adapters.

    This class manages the registration and retrieval of model adapters.
    Adapters can be registered using the @AdapterRegistry.register decorator.

    Example:
        @AdapterRegistry.register
        class MyAdapter(ModelAdapter):
            model_types = ["my_model"]
            ...

        # Get adapter for a model type
        adapter = AdapterRegistry.get_for_model("my_model")
    """

    _adapters: list[type[ModelAdapter]] = []
    _model_type_cache: dict[str, type[ModelAdapter]] = {}

    @classmethod
    def register(cls, adapter_class: type[ModelAdapter]) -> type[ModelAdapter]:
        """
        Register an adapter class with the registry.

        This method can be used as a decorator.

        Args:
            adapter_class: The adapter class to register.

        Returns:
            The registered adapter class (for use as decorator).
        """
        cls._adapters.append(adapter_class)
        # Invalidate cache when new adapter is registered
        cls._model_type_cache.clear()
        LOG.debug(f"Registered adapter: {adapter_class.__name__} for {adapter_class.model_types}")
        return adapter_class

    @classmethod
    def get_for_model(cls, model_type: str) -> Optional[ModelAdapter]:
        """
        Get an adapter instance for the given model type.

        Args:
            model_type: The type of model (e.g., "llama", "mistral").

        Returns:
            An adapter instance for the model type, or None if no adapter is found.
        """
        model_type_lower = model_type.lower()

        # Check cache first
        if model_type_lower in cls._model_type_cache:
            return cls._model_type_cache[model_type_lower]()

        # Find matching adapter with highest priority
        best_adapter = None
        best_priority = -1

        for adapter_class in cls._adapters:
            for supported_type in adapter_class.model_types:
                if supported_type.lower() == model_type_lower or model_type_lower.startswith(supported_type.lower()):
                    if adapter_class.priority > best_priority:
                        best_adapter = adapter_class
                        best_priority = adapter_class.priority

        if best_adapter is not None:
            cls._model_type_cache[model_type_lower] = best_adapter
            return best_adapter()

        # Fall back to generic adapter if registered
        for adapter_class in cls._adapters:
            if "generic" in adapter_class.__name__.lower():
                cls._model_type_cache[model_type_lower] = adapter_class
                return adapter_class()

        return None

    @classmethod
    def list_registered(cls) -> list[str]:
        """
        List all registered adapter classes.

        Returns:
            List of adapter class names.
        """
        return [adapter.__name__ for adapter in cls._adapters]

    @classmethod
    def list_supported_models(cls) -> list[str]:
        """
        List all model types supported by registered adapters.

        Returns:
            List of supported model types.
        """
        model_types = set()
        for adapter in cls._adapters:
            model_types.update(adapter.model_types)
        return sorted(model_types)

    @classmethod
    def clear(cls) -> None:
        """
        Clear all registered adapters.

        This is primarily useful for testing.
        """
        cls._adapters.clear()
        cls._model_type_cache.clear()
