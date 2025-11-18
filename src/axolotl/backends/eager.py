"""
Eager attention backend implementation (baseline PyTorch implementation).
"""

import logging
import math
from typing import Optional

import torch
import torch.nn.functional as F

from axolotl.backends.base import AttentionBackend
from axolotl.backends.registry import BackendRegistry

LOG = logging.getLogger(__name__)


@BackendRegistry.register
class EagerAttentionBackend(AttentionBackend):
    """
    Eager attention backend using standard PyTorch operations.

    This is the baseline implementation that works on any device without
    special dependencies. It's useful as a fallback when other backends
    are not available.

    Note: This implementation is not as memory-efficient as Flash Attention
    or xFormers, but it's always available.
    """

    name = "eager"
    requires_cuda = False
    supports_gqa = True
    supports_sliding_window = True
    supports_cross_attention = True
    min_compute_capability = None

    def is_available(self) -> bool:
        """Eager attention is always available."""
        return True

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
        Compute attention using standard PyTorch operations.

        Expects tensors in shape (batch, num_heads, seq_len, head_dim).

        Args:
            query: Query tensor.
            key: Key tensor.
            value: Value tensor.
            attention_mask: Optional attention mask.
            causal: Whether to apply causal masking.
            dropout_p: Dropout probability.
            scale: Optional scaling factor for attention scores.
            **kwargs: Additional arguments (e.g., sliding_window).

        Returns:
            Attention output tensor.
        """
        batch_size, num_heads, seq_len_q, head_dim = query.shape
        _, _, seq_len_k, _ = key.shape

        # Calculate scale
        if scale is None:
            scale = 1.0 / math.sqrt(head_dim)

        # Compute attention scores
        attn_weights = torch.matmul(query, key.transpose(-2, -1)) * scale

        # Apply causal mask
        if causal:
            causal_mask = torch.triu(
                torch.ones(seq_len_q, seq_len_k, dtype=torch.bool, device=query.device),
                diagonal=1,
            )
            attn_weights = attn_weights.masked_fill(causal_mask, float("-inf"))

        # Apply sliding window mask if specified
        sliding_window = kwargs.get("sliding_window")
        if sliding_window is not None:
            window_mask = self._create_sliding_window_mask(
                seq_len_q, seq_len_k, sliding_window, query.device
            )
            attn_weights = attn_weights.masked_fill(window_mask, float("-inf"))

        # Apply attention mask if provided
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # Softmax and dropout
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)

        if dropout_p > 0:
            attn_weights = F.dropout(attn_weights, p=dropout_p, training=True)

        # Compute output
        output = torch.matmul(attn_weights, value)

        return output

    def _create_sliding_window_mask(
        self,
        seq_len_q: int,
        seq_len_k: int,
        window_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Create a sliding window attention mask.

        Args:
            seq_len_q: Query sequence length.
            seq_len_k: Key sequence length.
            window_size: Size of the attention window.
            device: Device to create the mask on.

        Returns:
            Boolean mask tensor where True indicates positions to mask out.
        """
        # Create position indices
        q_idx = torch.arange(seq_len_q, device=device).unsqueeze(1)
        k_idx = torch.arange(seq_len_k, device=device).unsqueeze(0)

        # Mask out positions outside the window
        mask = (q_idx - k_idx).abs() > window_size

        return mask

    def supports_model(self, model_type: str) -> bool:
        """Eager attention supports all models."""
        return True
