"""
Unit tests for the model adapter system.
"""

import unittest

from axolotl.backends.adapters import (
    AdapterRegistry,
    GenericTransformerAdapter,
    LlamaAdapter,
    MistralAdapter,
    ModelAdapter,
)
from axolotl.backends import EagerAttentionBackend


class TestModelAdapterBase(unittest.TestCase):
    """Test cases for the ModelAdapter base class."""

    def test_llama_adapter_model_types(self):
        """Test LlamaAdapter model types."""
        adapter = LlamaAdapter()
        self.assertIn("llama", adapter.model_types)
        self.assertIn("llama2", adapter.model_types)
        self.assertIn("llama3", adapter.model_types)
        self.assertIn("codellama", adapter.model_types)

    def test_mistral_adapter_model_types(self):
        """Test MistralAdapter model types."""
        adapter = MistralAdapter()
        self.assertIn("mistral", adapter.model_types)
        self.assertIn("mixtral", adapter.model_types)

    def test_generic_adapter_model_types(self):
        """Test GenericTransformerAdapter model types."""
        adapter = GenericTransformerAdapter()
        self.assertIn("generic", adapter.model_types)
        self.assertIn("transformer", adapter.model_types)

    def test_adapter_repr(self):
        """Test adapter string representation."""
        adapter = LlamaAdapter()
        repr_str = repr(adapter)
        self.assertIn("LlamaAdapter", repr_str)

    def test_adapter_supports_backend_default(self):
        """Test that adapters support backends by default."""
        adapter = LlamaAdapter()
        backend = EagerAttentionBackend()
        self.assertTrue(adapter.supports_backend(backend))


class TestAdapterRegistry(unittest.TestCase):
    """Test cases for the AdapterRegistry."""

    def test_registry_has_default_adapters(self):
        """Test that default adapters are registered."""
        registered = AdapterRegistry.list_registered()
        self.assertIn("LlamaAdapter", registered)
        self.assertIn("MistralAdapter", registered)
        self.assertIn("GenericTransformerAdapter", registered)

    def test_get_adapter_for_llama(self):
        """Test getting adapter for LLaMA model."""
        adapter = AdapterRegistry.get_for_model("llama")
        self.assertIsNotNone(adapter)
        self.assertIsInstance(adapter, LlamaAdapter)

    def test_get_adapter_for_llama_variants(self):
        """Test getting adapter for LLaMA variants."""
        for model_type in ["llama2", "llama3", "codellama"]:
            adapter = AdapterRegistry.get_for_model(model_type)
            self.assertIsNotNone(adapter, f"No adapter for {model_type}")
            self.assertIsInstance(adapter, LlamaAdapter)

    def test_get_adapter_for_mistral(self):
        """Test getting adapter for Mistral model."""
        adapter = AdapterRegistry.get_for_model("mistral")
        self.assertIsNotNone(adapter)
        self.assertIsInstance(adapter, MistralAdapter)

    def test_get_adapter_for_mixtral(self):
        """Test getting adapter for Mixtral model."""
        adapter = AdapterRegistry.get_for_model("mixtral")
        self.assertIsNotNone(adapter)
        self.assertIsInstance(adapter, MistralAdapter)

    def test_get_adapter_for_unknown_model(self):
        """Test getting adapter for unknown model falls back to generic."""
        adapter = AdapterRegistry.get_for_model("unknown_model")
        # Should fall back to generic adapter
        self.assertIsNotNone(adapter)
        self.assertIsInstance(adapter, GenericTransformerAdapter)

    def test_list_supported_models(self):
        """Test list_supported_models method."""
        models = AdapterRegistry.list_supported_models()
        self.assertIn("llama", models)
        self.assertIn("mistral", models)
        self.assertIn("generic", models)

    def test_adapter_priority(self):
        """Test that specific adapters have higher priority than generic."""
        llama_adapter = LlamaAdapter()
        generic_adapter = GenericTransformerAdapter()
        self.assertGreater(llama_adapter.priority, generic_adapter.priority)


class TestLlamaAdapter(unittest.TestCase):
    """Test cases for the LlamaAdapter."""

    def test_llama_adapter_initialization(self):
        """Test LlamaAdapter initialization."""
        adapter = LlamaAdapter()
        self.assertEqual(adapter.priority, 10)

    def test_llama_adapter_supports_all_backends(self):
        """Test that LlamaAdapter supports all backends."""
        adapter = LlamaAdapter()
        backend = EagerAttentionBackend()
        self.assertTrue(adapter.supports_backend(backend))


class TestMistralAdapter(unittest.TestCase):
    """Test cases for the MistralAdapter."""

    def test_mistral_adapter_initialization(self):
        """Test MistralAdapter initialization."""
        adapter = MistralAdapter()
        self.assertEqual(adapter.priority, 10)

    def test_mistral_adapter_supports_all_backends(self):
        """Test that MistralAdapter supports all backends."""
        adapter = MistralAdapter()
        backend = EagerAttentionBackend()
        self.assertTrue(adapter.supports_backend(backend))


class TestGenericTransformerAdapter(unittest.TestCase):
    """Test cases for the GenericTransformerAdapter."""

    def test_generic_adapter_initialization(self):
        """Test GenericTransformerAdapter initialization."""
        adapter = GenericTransformerAdapter()
        self.assertEqual(adapter.priority, 0)  # Lowest priority

    def test_generic_adapter_supports_all_backends(self):
        """Test that GenericTransformerAdapter supports all backends."""
        adapter = GenericTransformerAdapter()
        backend = EagerAttentionBackend()
        self.assertTrue(adapter.supports_backend(backend))


if __name__ == "__main__":
    unittest.main()
