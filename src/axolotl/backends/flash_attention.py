"""
Flash Attention 2 backend implementation.
"""

import logging
from typing import Optional

import torch

from axolotl.backends.base import AttentionBackend
from axolotl.backends.registry import BackendRegistry

LOG = logging.getLogger(__name__)


@BackendRegistry.register
class FlashAttention2Backend(AttentionBackend):
    """
    Flash Attention 2 backend.

    This backend uses the Flash Attention library for efficient attention computation
    on CUDA devices. It supports features like:
    - Fused attention computation
    - Memory-efficient implementation
    - Sliding window attention
    - Variable sequence length support
    """

    name = "flash_attention_2"
    requires_cuda = True
    supports_gqa = True
    supports_sliding_window = True
    supports_cross_attention = True
    min_compute_capability = 8.0  # Ampere and newer

    def is_available(self) -> bool:
        """Check if Flash Attention 2 is available."""
        if not self.check_cuda_requirements():
            return False

        try:
            import flash_attn  # pylint: disable=import-outside-toplevel,unused-import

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
        Compute attention using Flash Attention 2.

        Flash Attention expects tensors in shape (batch, seqlen, nheads, headdim).

        Args:
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            attention_mask: Optional attention mask (not directly supported, use cu_seqlens).
            causal: Whether to apply causal masking.
            dropout_p: Dropout probability.
            scale: Optional scaling factor for attention scores.
            **kwargs: Additional arguments (e.g., cu_seqlens_q, cu_seqlens_k for variable length).

        Returns:
            Attention output tensor.
        """
        from flash_attn import (  # pylint: disable=import-outside-toplevel
            flash_attn_func,
            flash_attn_varlen_func,
        )

        # Check for variable length arguments
        cu_seqlens_q = kwargs.get("cu_seqlens_q")
        cu_seqlens_k = kwargs.get("cu_seqlens_k")
        max_seqlen_q = kwargs.get("max_seqlen_q")
        max_seqlen_k = kwargs.get("max_seqlen_k")

        # Get optional arguments
        window_size = kwargs.get("window_size", (-1, -1))
        alibi_slopes = kwargs.get("alibi_slopes")
        return_softmax = kwargs.get("return_softmax", False)

        if cu_seqlens_q is not None and cu_seqlens_k is not None:
            # Variable length mode for packed sequences
            output = flash_attn_varlen_func(
                query,
                key,
                value,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                dropout_p=dropout_p,
                causal=causal,
                softmax_scale=scale,
                window_size=window_size,
                alibi_slopes=alibi_slopes,
                return_attn_probs=return_softmax,
            )
        else:
            # Standard mode
            output = flash_attn_func(
                query,
                key,
                value,
                dropout_p=dropout_p,
                causal=causal,
                softmax_scale=scale,
                window_size=window_size,
                alibi_slopes=alibi_slopes,
                return_attn_probs=return_softmax,
            )

        if return_softmax:
            return output[0]  # Return only attention output, not softmax
        return output

    def get_cross_entropy(self):
        """
        Get Flash Attention's optimized cross entropy loss function.

        Returns:
            The flash attention cross entropy loss function, or None if not available.
        """
        try:
            from flash_attn.ops.triton.cross_entropy import (  # pylint: disable=import-outside-toplevel
                cross_entropy_loss,
            )

            return cross_entropy_loss
        except ImportError:
            return None

    def get_rms_norm(self):
        """
        Get Flash Attention's optimized RMS norm function.

        Returns:
            The flash attention RMS norm class, or None if not available.
        """
        try:
            from flash_attn.ops.triton.layer_norm import (  # pylint: disable=import-outside-toplevel
                RMSNorm,
            )

            return RMSNorm
        except ImportError:
            return None

    def supports_model(self, model_type: str) -> bool:
        """Check if Flash Attention 2 supports the given model type."""
        # Flash Attention 2 supports most modern transformer models
        # Some models may have specific requirements
        unsupported = []  # Add any unsupported models here
        return model_type.lower() not in unsupported
