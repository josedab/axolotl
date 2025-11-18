"""
Base classes and exceptions for the attention backend system.
"""

from abc import ABC, abstractmethod
from typing import Optional

import torch


class BackendError(Exception):
    """Base exception for backend-related errors."""

    pass


class BackendNotAvailableError(BackendError):
    """Raised when a requested backend is not available."""

    pass


class BackendNotFoundError(BackendError):
    """Raised when a requested backend is not registered."""

    pass


class AttentionBackend(ABC):
    """
    Abstract base class for attention implementations.

    This class defines the interface that all attention backends must implement.
    Backends can be registered with the BackendRegistry and selected via configuration.

    Attributes:
        name: Unique identifier for this backend.
        requires_cuda: Whether this backend requires CUDA.
        supports_gqa: Whether this backend supports Grouped Query Attention.
        supports_sliding_window: Whether this backend supports sliding window attention.
        supports_cross_attention: Whether this backend supports cross attention.
        min_compute_capability: Minimum CUDA compute capability required (e.g., 8.0 for A100).

    Example:
        @BackendRegistry.register
        class MyBackend(AttentionBackend):
            name = "my_backend"
            requires_cuda = True

            def is_available(self) -> bool:
                try:
                    import my_library
                    return True
                except ImportError:
                    return False

            def attention(self, query, key, value, **kwargs):
                import my_library
                return my_library.attention(query, key, value)
    """

    name: str
    requires_cuda: bool = True
    supports_gqa: bool = True
    supports_sliding_window: bool = False
    supports_cross_attention: bool = True
    min_compute_capability: Optional[float] = None

    @abstractmethod
    def is_available(self) -> bool:
        """
        Check if this backend can be used in the current environment.

        Returns:
            True if the backend is available, False otherwise.
        """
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
        **kwargs,
    ) -> torch.Tensor:
        """
        Compute attention output.

        Args:
            query: Query tensor of shape (batch, seq_len, num_heads, head_dim)
                   or (batch, num_heads, seq_len, head_dim).
            key: Key tensor with same shape format as query.
            value: Value tensor with same shape format as query.
            attention_mask: Optional attention mask.
            causal: Whether to apply causal masking.
            dropout_p: Dropout probability.
            scale: Optional scaling factor for attention scores.
            **kwargs: Additional backend-specific arguments.

        Returns:
            Attention output tensor.
        """
        pass

    def supports_model(self, model_type: str) -> bool:
        """
        Check if this backend supports the given model type.

        Args:
            model_type: The type of model (e.g., "llama", "mistral").

        Returns:
            True if the backend supports the model type, False otherwise.
        """
        return True  # Default: support all models

    def get_memory_efficient_attention(self):
        """
        Return memory-efficient variant if available.

        Some backends have separate implementations optimized for memory efficiency.
        Override this method to return a different attention function if available.

        Returns:
            The memory-efficient attention function, or self.attention if not available.
        """
        return self.attention

    def get_cuda_compute_capability(self) -> Optional[float]:
        """
        Get the CUDA compute capability of the current device.

        Returns:
            The compute capability as a float (e.g., 8.0), or None if CUDA is not available.
        """
        if not torch.cuda.is_available():
            return None
        device = torch.cuda.current_device()
        capability = torch.cuda.get_device_capability(device)
        return float(f"{capability[0]}.{capability[1]}")

    def check_cuda_requirements(self) -> bool:
        """
        Check if CUDA requirements are met.

        Returns:
            True if CUDA requirements are met or not required, False otherwise.
        """
        if not self.requires_cuda:
            return True

        if not torch.cuda.is_available():
            return False

        if self.min_compute_capability is not None:
            capability = self.get_cuda_compute_capability()
            if capability is None or capability < self.min_compute_capability:
                return False

        return True

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
