"""
Unit tests for the attention backend system.
"""

import unittest

import torch

from axolotl.backends import (
    AttentionBackend,
    BackendRegistry,
    EagerAttentionBackend,
    FlashAttention2Backend,
    FlexAttentionBackend,
    XFormersBackend,
)
from axolotl.backends.base import (
    BackendNotAvailableError,
    BackendNotFoundError,
)


class TestAttentionBackendBase(unittest.TestCase):
    """Test cases for the AttentionBackend base class."""

    def test_eager_backend_always_available(self):
        """Test that eager backend is always available."""
        backend = EagerAttentionBackend()
        self.assertTrue(backend.is_available())
        self.assertEqual(backend.name, "eager")

    def test_eager_backend_properties(self):
        """Test eager backend properties."""
        backend = EagerAttentionBackend()
        self.assertFalse(backend.requires_cuda)
        self.assertTrue(backend.supports_gqa)
        self.assertTrue(backend.supports_sliding_window)
        self.assertTrue(backend.supports_cross_attention)

    def test_backend_repr(self):
        """Test backend string representation."""
        backend = EagerAttentionBackend()
        repr_str = repr(backend)
        self.assertIn("EagerAttentionBackend", repr_str)
        self.assertIn("eager", repr_str)

    def test_eager_attention_computation(self):
        """Test eager attention forward pass."""
        backend = EagerAttentionBackend()

        batch_size = 2
        num_heads = 4
        seq_len = 8
        head_dim = 16

        query = torch.randn(batch_size, num_heads, seq_len, head_dim)
        key = torch.randn(batch_size, num_heads, seq_len, head_dim)
        value = torch.randn(batch_size, num_heads, seq_len, head_dim)

        output = backend.attention(query, key, value, causal=True)

        self.assertEqual(output.shape, (batch_size, num_heads, seq_len, head_dim))

    def test_eager_attention_with_mask(self):
        """Test eager attention with attention mask."""
        backend = EagerAttentionBackend()

        batch_size = 2
        num_heads = 4
        seq_len = 8
        head_dim = 16

        query = torch.randn(batch_size, num_heads, seq_len, head_dim)
        key = torch.randn(batch_size, num_heads, seq_len, head_dim)
        value = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Create an attention mask
        attention_mask = torch.zeros(batch_size, 1, seq_len, seq_len)
        attention_mask[:, :, :, seq_len // 2 :] = float("-inf")

        output = backend.attention(
            query, key, value, attention_mask=attention_mask, causal=False
        )

        self.assertEqual(output.shape, (batch_size, num_heads, seq_len, head_dim))

    def test_eager_attention_with_sliding_window(self):
        """Test eager attention with sliding window."""
        backend = EagerAttentionBackend()

        batch_size = 2
        num_heads = 4
        seq_len = 16
        head_dim = 16

        query = torch.randn(batch_size, num_heads, seq_len, head_dim)
        key = torch.randn(batch_size, num_heads, seq_len, head_dim)
        value = torch.randn(batch_size, num_heads, seq_len, head_dim)

        output = backend.attention(
            query, key, value, causal=True, sliding_window=4
        )

        self.assertEqual(output.shape, (batch_size, num_heads, seq_len, head_dim))

    def test_supports_model_default(self):
        """Test that supports_model returns True by default."""
        backend = EagerAttentionBackend()
        self.assertTrue(backend.supports_model("llama"))
        self.assertTrue(backend.supports_model("mistral"))
        self.assertTrue(backend.supports_model("unknown_model"))


class TestBackendRegistry(unittest.TestCase):
    """Test cases for the BackendRegistry."""

    def test_registry_has_default_backends(self):
        """Test that default backends are registered."""
        registered = BackendRegistry.list_registered()
        self.assertIn("eager", registered)
        self.assertIn("flash_attention_2", registered)
        self.assertIn("flex_attention", registered)
        self.assertIn("xformers", registered)

    def test_get_eager_backend(self):
        """Test getting the eager backend."""
        backend = BackendRegistry.get("eager")
        self.assertIsInstance(backend, EagerAttentionBackend)

    def test_get_unknown_backend_raises_error(self):
        """Test that getting an unknown backend raises an error."""
        with self.assertRaises(BackendNotFoundError):
            BackendRegistry.get("unknown_backend")

    def test_is_registered(self):
        """Test is_registered method."""
        self.assertTrue(BackendRegistry.is_registered("eager"))
        self.assertFalse(BackendRegistry.is_registered("unknown"))

    def test_is_available(self):
        """Test is_available method."""
        # Eager should always be available
        self.assertTrue(BackendRegistry.is_available("eager"))
        # Unknown should not be available
        self.assertFalse(BackendRegistry.is_available("unknown"))

    def test_list_available(self):
        """Test list_available method."""
        available = BackendRegistry.list_available()
        # Eager should always be available
        self.assertIn("eager", available)
        # All available backends should also be registered
        registered = BackendRegistry.list_registered()
        for name in available:
            self.assertIn(name, registered)

    def test_get_if_available(self):
        """Test get_if_available method."""
        # Should return backend if available
        backend = BackendRegistry.get_if_available("eager")
        self.assertIsNotNone(backend)
        self.assertIsInstance(backend, EagerAttentionBackend)

        # Should return None for unknown backend
        backend = BackendRegistry.get_if_available("unknown")
        self.assertIsNone(backend)

    def test_get_best_available(self):
        """Test get_best_available method."""
        # Should return some backend (at least eager)
        backend = BackendRegistry.get_best_available("llama")
        self.assertIsNotNone(backend)
        self.assertIsInstance(backend, AttentionBackend)


class TestFlexAttentionBackend(unittest.TestCase):
    """Test cases for the FlexAttentionBackend."""

    def test_flex_attention_properties(self):
        """Test FlexAttention backend properties."""
        backend = FlexAttentionBackend()
        self.assertEqual(backend.name, "flex_attention")
        self.assertFalse(backend.requires_cuda)  # Can work on CPU
        self.assertTrue(backend.supports_gqa)

    def test_flex_attention_availability(self):
        """Test FlexAttention availability check."""
        backend = FlexAttentionBackend()
        # Should check if scaled_dot_product_attention exists
        is_available = backend.is_available()
        has_sdpa = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        self.assertEqual(is_available, has_sdpa)

    def test_flex_attention_get_compile_options(self):
        """Test get_compile_options method."""
        backend = FlexAttentionBackend()
        options = backend.get_compile_options()
        self.assertIsInstance(options, dict)
        self.assertIn("fullgraph", options)
        self.assertIn("mode", options)

        # Test with custom options
        custom_options = backend.get_compile_options({"mode": "reduce-overhead"})
        self.assertEqual(custom_options["mode"], "reduce-overhead")


class TestFlashAttention2Backend(unittest.TestCase):
    """Test cases for the FlashAttention2Backend."""

    def test_flash_attention_properties(self):
        """Test FlashAttention2 backend properties."""
        backend = FlashAttention2Backend()
        self.assertEqual(backend.name, "flash_attention_2")
        self.assertTrue(backend.requires_cuda)
        self.assertTrue(backend.supports_gqa)
        self.assertTrue(backend.supports_sliding_window)
        self.assertEqual(backend.min_compute_capability, 8.0)


class TestXFormersBackend(unittest.TestCase):
    """Test cases for the XFormersBackend."""

    def test_xformers_properties(self):
        """Test xFormers backend properties."""
        backend = XFormersBackend()
        self.assertEqual(backend.name, "xformers")
        self.assertTrue(backend.requires_cuda)
        self.assertTrue(backend.supports_gqa)
        self.assertFalse(backend.supports_sliding_window)
        self.assertEqual(backend.min_compute_capability, 7.0)


class TestBackendExceptions(unittest.TestCase):
    """Test cases for backend exceptions."""

    def test_backend_not_found_error(self):
        """Test BackendNotFoundError."""
        error = BackendNotFoundError("Test error")
        self.assertIsInstance(error, Exception)
        self.assertEqual(str(error), "Test error")

    def test_backend_not_available_error(self):
        """Test BackendNotAvailableError."""
        error = BackendNotAvailableError("Test error")
        self.assertIsInstance(error, Exception)
        self.assertEqual(str(error), "Test error")


if __name__ == "__main__":
    unittest.main()
