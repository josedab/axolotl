"""
xFormers backend implementation.
"""

import logging
from typing import Optional

import torch

from axolotl.backends.base import AttentionBackend
from axolotl.backends.registry import BackendRegistry

LOG = logging.getLogger(__name__)


@BackendRegistry.register
class XFormersBackend(AttentionBackend):
    """
    xFormers backend for memory-efficient attention.

    This backend uses xFormers' memory_efficient_attention which provides
    optimized attention computation with lower memory usage.
    """

    name = "xformers"
    requires_cuda = True
    supports_gqa = True
    supports_sliding_window = False
    supports_cross_attention = True
    min_compute_capability = 7.0  # Volta and newer

    def is_available(self) -> bool:
        """Check if xFormers is available."""
        if not self.check_cuda_requirements():
            return False

        try:
            import xformers  # pylint: disable=import-outside-toplevel,unused-import
            import xformers.ops  # pylint: disable=import-outside-toplevel,unused-import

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
        **kwargs,
    ) -> torch.Tensor:
        """
        Compute attention using xFormers memory_efficient_attention.

        xFormers expects tensors in shape (batch, seq_len, num_heads, head_dim).

        Args:
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            attention_mask: Optional attention mask (as bias tensor).
            causal: Whether to apply causal masking.
            dropout_p: Dropout probability.
            scale: Optional scaling factor for attention scores.
            **kwargs: Additional arguments.

        Returns:
            Attention output tensor.
        """
        import xformers.ops as xops  # pylint: disable=import-outside-toplevel

        # Get attention bias
        attn_bias = None
        if attention_mask is not None:
            attn_bias = attention_mask
        elif causal:
            attn_bias = xops.LowerTriangularMask()

        # xFormers uses different dropout handling
        if dropout_p > 0:
            LOG.debug("xFormers attention does not support dropout during inference")

        output = xops.memory_efficient_attention(
            query,
            key,
            value,
            attn_bias=attn_bias,
            p=dropout_p,
            scale=scale,
        )

        return output

    def get_memory_efficient_attention(self):
        """
        Get the memory efficient attention function.

        Returns:
            The xFormers memory_efficient_attention function.
        """
        try:
            import xformers.ops as xops  # pylint: disable=import-outside-toplevel

            return xops.memory_efficient_attention
        except ImportError:
            return self.attention

    def supports_model(self, model_type: str) -> bool:
        """Check if xFormers supports the given model type."""
        # xFormers supports most models
        return True
