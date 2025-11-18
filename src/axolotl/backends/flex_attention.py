"""
Flex Attention backend implementation using PyTorch's scaled_dot_product_attention.
"""

import logging
from typing import Optional

import torch

from axolotl.backends.base import AttentionBackend
from axolotl.backends.registry import BackendRegistry

LOG = logging.getLogger(__name__)


@BackendRegistry.register
class FlexAttentionBackend(AttentionBackend):
    """
    Flex Attention backend using PyTorch's native scaled_dot_product_attention.

    This backend leverages PyTorch's built-in SDPA which automatically selects
    the best available implementation (Flash Attention, Memory Efficient Attention,
    or Math implementation) based on the input and hardware.

    This is also compatible with torch.compile for additional optimizations.
    """

    name = "flex_attention"
    requires_cuda = False  # Can work on CPU too, but optimal on CUDA
    supports_gqa = True
    supports_sliding_window = False  # Native SDPA doesn't support sliding window
    supports_cross_attention = True
    min_compute_capability = None

    def is_available(self) -> bool:
        """Check if Flex Attention (SDPA) is available."""
        try:
            return hasattr(torch.nn.functional, "scaled_dot_product_attention")
        except Exception:  # pylint: disable=broad-exception-caught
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
        **kwargs,
    ) -> torch.Tensor:
        """
        Compute attention using PyTorch's scaled_dot_product_attention.

        Expects tensors in shape (batch, num_heads, seq_len, head_dim).

        Args:
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            attention_mask: Optional attention mask.
            causal: Whether to apply causal masking.
            dropout_p: Dropout probability.
            scale: Optional scaling factor for attention scores.
            **kwargs: Additional arguments (e.g., enable_gqa for grouped query attention).

        Returns:
            Attention output tensor.
        """
        import torch.nn.functional as F  # pylint: disable=import-outside-toplevel

        # Get optional arguments
        enable_gqa = kwargs.get("enable_gqa", False)

        # Prepare attention mask
        attn_mask = attention_mask

        # Handle causal attention
        # When is_causal=True, attn_mask should be None
        is_causal = causal and attn_mask is None

        # Call scaled_dot_product_attention
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=dropout_p if self.training else 0.0 if hasattr(self, "training") else dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

        return output

    @property
    def training(self) -> bool:
        """
        Check if in training mode.

        This is a placeholder - actual training mode should be determined
        by the model's training state.
        """
        return False

    def supports_model(self, model_type: str) -> bool:
        """Check if Flex Attention supports the given model type."""
        # SDPA supports most models
        return True

    def get_compile_options(self, compile_kwargs: Optional[dict] = None) -> dict:
        """
        Get torch.compile options for Flex Attention.

        Args:
            compile_kwargs: Optional dictionary of compile options.

        Returns:
            Dictionary of compile options with defaults applied.
        """
        defaults = {
            "fullgraph": False,
            "mode": "default",
        }
        if compile_kwargs:
            defaults.update(compile_kwargs)
        return defaults
