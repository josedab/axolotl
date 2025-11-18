"""
Unit tests for PatchManager integration with the backend system.
"""

import unittest
from unittest.mock import MagicMock, patch

from axolotl.utils.dict import DictDefault
from axolotl.loaders.patch_manager import (
    PatchManager,
    _get_attention_backend,
    _get_model_adapter,
)


class TestGetAttentionBackend(unittest.TestCase):
    """Test cases for _get_attention_backend function."""

    def test_returns_none_for_legacy_patches(self):
        """Test that legacy patches return None."""
        cfg = DictDefault({"use_legacy_attention_patches": True})
        backend = _get_attention_backend(cfg)
        self.assertIsNone(backend)

    def test_get_eager_backend_by_name(self):
        """Test getting eager backend by name."""
        cfg = DictDefault({"attention_backend": "eager"})
        backend = _get_attention_backend(cfg)
        self.assertIsNotNone(backend)
        self.assertEqual(backend.name, "eager")

    def test_auto_backend_selection(self):
        """Test automatic backend selection."""
        cfg = DictDefault({
            "attention_backend": "auto",
            "model_config_type": "llama",
        })
        backend = _get_attention_backend(cfg)
        self.assertIsNotNone(backend)

    def test_invalid_backend_returns_none(self):
        """Test that invalid backend name returns None with warning."""
        cfg = DictDefault({"attention_backend": "invalid_backend"})
        backend = _get_attention_backend(cfg)
        self.assertIsNone(backend)

    def test_legacy_flash_attention_flag(self):
        """Test legacy flash_attention flag mapping."""
        cfg = DictDefault({"flash_attention": True})
        backend = _get_attention_backend(cfg)
        # May return None if flash_attn not installed
        if backend is not None:
            self.assertEqual(backend.name, "flash_attention_2")

    def test_legacy_eager_attention_flag(self):
        """Test legacy eager_attention flag mapping."""
        cfg = DictDefault({"eager_attention": True})
        backend = _get_attention_backend(cfg)
        self.assertIsNotNone(backend)
        self.assertEqual(backend.name, "eager")

    def test_no_config_returns_none(self):
        """Test that empty config returns None."""
        cfg = DictDefault({})
        backend = _get_attention_backend(cfg)
        self.assertIsNone(backend)


class TestGetModelAdapter(unittest.TestCase):
    """Test cases for _get_model_adapter function."""

    def test_get_llama_adapter(self):
        """Test getting adapter for LLaMA model."""
        cfg = DictDefault({"model_config_type": "llama"})
        adapter = _get_model_adapter(cfg)
        self.assertIsNotNone(adapter)
        self.assertEqual(adapter.__class__.__name__, "LlamaAdapter")

    def test_get_mistral_adapter(self):
        """Test getting adapter for Mistral model."""
        cfg = DictDefault({"model_config_type": "mistral"})
        adapter = _get_model_adapter(cfg)
        self.assertIsNotNone(adapter)
        self.assertEqual(adapter.__class__.__name__, "MistralAdapter")

    def test_get_generic_adapter_for_unknown(self):
        """Test getting generic adapter for unknown model."""
        cfg = DictDefault({"model_config_type": "unknown"})
        adapter = _get_model_adapter(cfg)
        self.assertIsNotNone(adapter)
        self.assertEqual(adapter.__class__.__name__, "GenericTransformerAdapter")

    def test_empty_model_type_returns_none(self):
        """Test that empty model_config_type returns None."""
        cfg = DictDefault({})
        adapter = _get_model_adapter(cfg)
        self.assertIsNone(adapter)


class TestPatchManagerBackendIntegration(unittest.TestCase):
    """Test cases for PatchManager backend integration."""

    def setUp(self):
        """Set up test fixtures."""
        self.model_config = MagicMock()
        self.model_config.model_type = "llama"

    def test_patch_manager_attention_backend_property(self):
        """Test PatchManager attention_backend property."""
        cfg = DictDefault({
            "attention_backend": "eager",
            "model_config_type": "llama",
        })
        patch_manager = PatchManager(cfg, self.model_config)
        backend = patch_manager.attention_backend
        self.assertIsNotNone(backend)
        self.assertEqual(backend.name, "eager")

    def test_patch_manager_model_adapter_property(self):
        """Test PatchManager model_adapter property."""
        cfg = DictDefault({
            "model_config_type": "llama",
        })
        patch_manager = PatchManager(cfg, self.model_config)
        adapter = patch_manager.model_adapter
        self.assertIsNotNone(adapter)
        self.assertEqual(adapter.__class__.__name__, "LlamaAdapter")

    def test_apply_backend_patches_with_no_backend(self):
        """Test apply_backend_patches when no backend is configured."""
        cfg = DictDefault({})
        patch_manager = PatchManager(cfg, self.model_config)
        model = MagicMock()

        # Should not raise an error
        patch_manager.apply_backend_patches(model)

    def test_apply_backend_patches_with_no_adapter(self):
        """Test apply_backend_patches when no adapter is found."""
        cfg = DictDefault({
            "attention_backend": "eager",
        })
        patch_manager = PatchManager(cfg, self.model_config)
        model = MagicMock()

        # Should not raise an error
        patch_manager.apply_backend_patches(model)


class TestBackwardCompatibility(unittest.TestCase):
    """Test cases for backward compatibility with legacy configs."""

    def setUp(self):
        """Set up test fixtures."""
        self.model_config = MagicMock()
        self.model_config.model_type = "llama"

    def test_new_attention_backend_takes_precedence(self):
        """Test that attention_backend takes precedence over legacy flags."""
        cfg = DictDefault({
            "attention_backend": "eager",
            "flash_attention": True,  # Legacy flag should be ignored
            "model_config_type": "llama",
        })
        patch_manager = PatchManager(cfg, self.model_config)
        backend = patch_manager.attention_backend
        self.assertIsNotNone(backend)
        self.assertEqual(backend.name, "eager")

    def test_use_legacy_patches_flag(self):
        """Test use_legacy_attention_patches flag."""
        cfg = DictDefault({
            "use_legacy_attention_patches": True,
            "attention_backend": "eager",  # Should be ignored
            "model_config_type": "llama",
        })
        patch_manager = PatchManager(cfg, self.model_config)
        backend = patch_manager.attention_backend
        self.assertIsNone(backend)


if __name__ == "__main__":
    unittest.main()
