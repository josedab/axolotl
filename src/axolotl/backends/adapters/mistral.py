"""
Mistral model adapter for attention backend integration.
"""

import logging
from typing import Callable, Optional

from transformers import PreTrainedModel

from axolotl.backends.adapters.base import AdapterRegistry, ModelAdapter
from axolotl.backends.base import AttentionBackend

LOG = logging.getLogger(__name__)


@AdapterRegistry.register
class MistralAdapter(ModelAdapter):
    """
    Adapter for Mistral family models.

    This adapter handles patching attention for Mistral and Mixtral models,
    including support for sliding window attention.
    """

    model_types = [
        "mistral",
        "mixtral",
    ]
    priority = 10

    _original_forward: Optional[Callable] = None

    def patch_attention(
        self,
        model: PreTrainedModel,
        backend: AttentionBackend,
    ) -> None:
        """
        Patch Mistral model to use the given attention backend.

        Args:
            model: The Mistral model to patch.
            backend: The attention backend to use.
        """
        try:
            from transformers.models.mistral.modeling_mistral import (
                MistralAttention,
            )
        except ImportError:
            LOG.warning("Could not import MistralAttention, skipping patch")
            return

        # Store original forward method
        if not hasattr(MistralAttention, "_backend_original_forward"):
            MistralAttention._backend_original_forward = MistralAttention.forward

        # Create patched forward method
        def patched_forward(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=None,
            position_embeddings=None,
            **kwargs,
        ):
            """Patched forward using the backend for attention computation."""
            import torch

            bsz, q_len, _ = hidden_states.size()

            # Project to Q, K, V
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

            # Reshape for attention
            query_states = query_states.view(
                bsz, q_len, self.num_heads, self.head_dim
            ).transpose(1, 2)
            key_states = key_states.view(
                bsz, q_len, self.num_key_value_heads, self.head_dim
            ).transpose(1, 2)
            value_states = value_states.view(
                bsz, q_len, self.num_key_value_heads, self.head_dim
            ).transpose(1, 2)

            # Apply rotary position embeddings
            if position_embeddings is not None:
                cos, sin = position_embeddings
            else:
                cos, sin = self.rotary_emb(value_states, position_ids)

            query_states, key_states = self._apply_rotary_pos_emb(
                query_states, key_states, cos, sin
            )

            # Handle KV cache
            if past_key_value is not None:
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = past_key_value.update(
                    key_states, value_states, self.layer_idx, cache_kwargs
                )

            # Repeat KV for GQA
            key_states = self._repeat_kv(key_states, self.num_key_value_groups)
            value_states = self._repeat_kv(value_states, self.num_key_value_groups)

            # Determine dropout
            dropout_p = self.attention_dropout if self.training else 0.0

            # Get sliding window size if configured
            sliding_window = getattr(self.config, "sliding_window", None)

            # Use backend for attention computation
            if backend.name in ["flash_attention_2"]:
                # Flash Attention expects (batch, seqlen, nheads, headdim)
                query_states = query_states.transpose(1, 2)
                key_states = key_states.transpose(1, 2)
                value_states = value_states.transpose(1, 2)

                # Handle sliding window
                window_size = (-1, -1)
                if sliding_window is not None and backend.supports_sliding_window:
                    window_size = (sliding_window, sliding_window)

                attn_output = backend.attention(
                    query_states,
                    key_states,
                    value_states,
                    attention_mask=None,
                    causal=True,
                    dropout_p=dropout_p,
                    window_size=window_size,
                )

                attn_output = attn_output.reshape(bsz, q_len, -1)
            else:
                # Other backends
                kwargs_extra = {}
                if sliding_window is not None:
                    kwargs_extra["sliding_window"] = sliding_window

                attn_output = backend.attention(
                    query_states,
                    key_states,
                    value_states,
                    attention_mask=attention_mask,
                    causal=True,
                    dropout_p=dropout_p,
                    **kwargs_extra,
                )

                attn_output = attn_output.transpose(1, 2).contiguous()
                attn_output = attn_output.reshape(bsz, q_len, -1)

            # Output projection
            attn_output = self.o_proj(attn_output)

            if output_attentions:
                LOG.warning("output_attentions not supported with backend attention")
                return attn_output, None, past_key_value

            return attn_output, None, past_key_value

        # Add helper methods if not present
        if not hasattr(MistralAttention, "_apply_rotary_pos_emb"):
            def _apply_rotary_pos_emb(self, q, k, cos, sin):
                """Apply rotary position embeddings."""
                from transformers.models.mistral.modeling_mistral import (
                    apply_rotary_pos_emb,
                )
                return apply_rotary_pos_emb(q, k, cos, sin)

            MistralAttention._apply_rotary_pos_emb = _apply_rotary_pos_emb

        if not hasattr(MistralAttention, "_repeat_kv"):
            def _repeat_kv(self, hidden_states, n_rep):
                """Repeat KV heads for grouped query attention."""
                if n_rep == 1:
                    return hidden_states
                batch, num_kv_heads, slen, head_dim = hidden_states.shape
                hidden_states = hidden_states[:, :, None, :, :].expand(
                    batch, num_kv_heads, n_rep, slen, head_dim
                )
                return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)

            MistralAttention._repeat_kv = _repeat_kv

        # Apply patch
        MistralAttention.forward = patched_forward
        MistralAttention._backend_instance = backend

        LOG.info(f"Patched MistralAttention to use {backend.name}")

    def unpatch_attention(self, model: PreTrainedModel) -> None:
        """
        Remove attention patches from Mistral model.

        Args:
            model: The Mistral model to unpatch.
        """
        try:
            from transformers.models.mistral.modeling_mistral import (
                MistralAttention,
            )
        except ImportError:
            return

        if hasattr(MistralAttention, "_backend_original_forward"):
            MistralAttention.forward = MistralAttention._backend_original_forward
            del MistralAttention._backend_original_forward

        if hasattr(MistralAttention, "_backend_instance"):
            del MistralAttention._backend_instance

        LOG.info("Unpatched MistralAttention")

    def supports_backend(self, backend: AttentionBackend) -> bool:
        """
        Check if this adapter supports the given backend.

        Mistral requires sliding window support for full compatibility.
        """
        # Sliding window is optional but preferred
        return True
