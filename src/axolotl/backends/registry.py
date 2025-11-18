"""
Backend registry for managing attention implementations.
"""

import logging
from typing import Optional

from axolotl.backends.base import (
    AttentionBackend,
    BackendNotAvailableError,
    BackendNotFoundError,
)

LOG = logging.getLogger(__name__)


class BackendRegistry:
    """
    Registry of available attention backends.

    This class manages the registration and retrieval of attention backends.
    Backends can be registered using the @BackendRegistry.register decorator.

    Example:
        @BackendRegistry.register
        class MyBackend(AttentionBackend):
            name = "my_backend"
            ...

        # Get a specific backend
        backend = BackendRegistry.get("my_backend")

        # Get the best available backend
        backend = BackendRegistry.get_best_available("llama")
    """

    _backends: dict[str, type[AttentionBackend]] = {}

    # Priority order for automatic backend selection
    _priority: list[str] = [
        "flash_attention_2",
        "flex_attention",
        "xformers",
        "eager",
    ]

    @classmethod
    def register(cls, backend_class: type[AttentionBackend]) -> type[AttentionBackend]:
        """
        Register a backend class with the registry.

        This method can be used as a decorator.

        Args:
            backend_class: The backend class to register.

        Returns:
            The registered backend class (for use as decorator).

        Example:
            @BackendRegistry.register
            class MyBackend(AttentionBackend):
                name = "my_backend"
                ...
        """
        if not hasattr(backend_class, "name"):
            raise ValueError(f"Backend class {backend_class.__name__} must have a 'name' attribute")

        name = backend_class.name
        if name in cls._backends:
            LOG.warning(f"Overwriting existing backend: {name}")

        cls._backends[name] = backend_class
        LOG.debug(f"Registered backend: {name}")
        return backend_class

    @classmethod
    def get(cls, name: str) -> AttentionBackend:
        """
        Get a backend instance by name.

        Args:
            name: The name of the backend to retrieve.

        Returns:
            An instance of the requested backend.

        Raises:
            BackendNotFoundError: If the backend is not registered.
            BackendNotAvailableError: If the backend is not available in the current environment.
        """
        if name not in cls._backends:
            available = ", ".join(cls._backends.keys())
            raise BackendNotFoundError(
                f"Unknown backend: {name}. Available backends: {available}"
            )

        backend = cls._backends[name]()
        if not backend.is_available():
            raise BackendNotAvailableError(
                f"Backend '{name}' is not available in the current environment. "
                f"Check that required dependencies are installed and CUDA is available if needed."
            )

        return backend

    @classmethod
    def get_if_available(cls, name: str) -> Optional[AttentionBackend]:
        """
        Get a backend instance by name if it's available.

        Args:
            name: The name of the backend to retrieve.

        Returns:
            An instance of the requested backend, or None if not available.
        """
        if name not in cls._backends:
            return None

        backend = cls._backends[name]()
        if not backend.is_available():
            return None

        return backend

    @classmethod
    def get_best_available(cls, model_type: str = "") -> AttentionBackend:
        """
        Get the best available backend for a model type.

        Backends are checked in priority order and the first available one
        that supports the model type is returned.

        Args:
            model_type: The type of model (e.g., "llama", "mistral").

        Returns:
            The best available backend instance.

        Raises:
            BackendNotAvailableError: If no backends are available.
        """
        for name in cls._priority:
            if name in cls._backends:
                backend = cls._backends[name]()
                if backend.is_available() and backend.supports_model(model_type):
                    LOG.info(f"Selected backend '{name}' for model type '{model_type}'")
                    return backend

        # Fallback to eager if nothing else is available
        if "eager" in cls._backends:
            backend = cls._backends["eager"]()
            if backend.is_available():
                LOG.warning(f"Falling back to eager attention for model type '{model_type}'")
                return backend

        raise BackendNotAvailableError(
            f"No attention backends available for model type '{model_type}'"
        )

    @classmethod
    def list_available(cls) -> list[str]:
        """
        List all available backends in the current environment.

        Returns:
            A list of names of available backends.
        """
        available = []
        for name, backend_class in cls._backends.items():
            backend = backend_class()
            if backend.is_available():
                available.append(name)
        return available

    @classmethod
    def list_registered(cls) -> list[str]:
        """
        List all registered backends (whether available or not).

        Returns:
            A list of names of all registered backends.
        """
        return list(cls._backends.keys())

    @classmethod
    def is_registered(cls, name: str) -> bool:
        """
        Check if a backend is registered.

        Args:
            name: The name of the backend to check.

        Returns:
            True if the backend is registered, False otherwise.
        """
        return name in cls._backends

    @classmethod
    def is_available(cls, name: str) -> bool:
        """
        Check if a backend is registered and available.

        Args:
            name: The name of the backend to check.

        Returns:
            True if the backend is registered and available, False otherwise.
        """
        if name not in cls._backends:
            return False
        return cls._backends[name]().is_available()

    @classmethod
    def set_priority(cls, priority: list[str]) -> None:
        """
        Set the priority order for automatic backend selection.

        Args:
            priority: A list of backend names in priority order.
        """
        cls._priority = priority

    @classmethod
    def clear(cls) -> None:
        """
        Clear all registered backends.

        This is primarily useful for testing.
        """
        cls._backends.clear()
