"""Tests for the preset system"""

import tempfile
from pathlib import Path

import pytest
import yaml

from axolotl.presets.loader import (
    PresetLoader,
    apply_preset_to_config,
    get_preset_info,
    list_presets,
    load_preset,
)
from axolotl.presets.registry import PresetRegistry, get_preset_registry


class TestPresetRegistry:
    """Tests for PresetRegistry"""

    def test_singleton_instance(self):
        """Test that registry is a singleton"""
        registry1 = get_preset_registry()
        registry2 = get_preset_registry()
        assert registry1 is registry2

    def test_discover_builtin_presets(self):
        """Test that built-in presets are discovered"""
        registry = PresetRegistry()
        registry.discover_presets()

        presets = registry.list_presets()
        preset_names = [p["name"] for p in presets]

        # Check that built-in presets are found
        assert "qlora-default" in preset_names
        assert "lora-default" in preset_names
        assert "full-finetune" in preset_names
        assert "dpo" in preset_names

    def test_get_preset(self):
        """Test getting a specific preset"""
        registry = PresetRegistry()
        registry.discover_presets()

        preset = registry.get_preset("qlora-default")
        assert preset is not None
        assert preset.get("adapter") == "qlora"
        assert preset.get("load_in_4bit") is True

    def test_preset_not_found(self):
        """Test getting a non-existent preset"""
        registry = PresetRegistry()
        registry.discover_presets()

        preset = registry.get_preset("nonexistent-preset")
        assert preset is None

    def test_preset_exists(self):
        """Test checking if preset exists"""
        registry = PresetRegistry()
        registry.discover_presets()

        assert registry.preset_exists("qlora-default")
        assert not registry.preset_exists("nonexistent")

    def test_register_preset_programmatically(self):
        """Test registering a preset programmatically"""
        registry = PresetRegistry()
        registry.discover_presets()

        custom_preset = {
            "name": "custom-test",
            "description": "Test preset",
            "learning_rate": 0.001,
        }
        registry.register_preset("custom-test", custom_preset)

        assert registry.preset_exists("custom-test")
        preset = registry.get_preset("custom-test")
        assert preset["learning_rate"] == 0.001

    def test_user_presets_override(self):
        """Test that user presets can override built-in ones"""
        registry = PresetRegistry()

        # Create a temporary user preset directory
        with tempfile.TemporaryDirectory() as tmpdir:
            # Temporarily modify USER_PRESET_DIRS
            from axolotl.presets import registry as reg_module

            original_dirs = reg_module.USER_PRESET_DIRS
            reg_module.USER_PRESET_DIRS = [Path(tmpdir)]

            try:
                # Create a user preset that overrides qlora-default
                user_preset = {
                    "name": "qlora-default",
                    "description": "User override",
                    "lora_r": 64,  # Override default
                }
                with open(Path(tmpdir) / "qlora-default.yml", "w") as f:
                    yaml.dump(user_preset, f)

                registry.clear()
                registry.discover_presets()

                preset = registry.get_preset("qlora-default")
                assert preset["lora_r"] == 64
            finally:
                reg_module.USER_PRESET_DIRS = original_dirs


class TestPresetLoader:
    """Tests for PresetLoader"""

    def test_load_simple_preset(self):
        """Test loading a simple preset"""
        config = load_preset("qlora-default")

        assert config["adapter"] == "qlora"
        assert config["load_in_4bit"] is True
        assert config["lora_r"] == 16
        assert config["lora_alpha"] == 32

    def test_load_preset_with_inheritance(self):
        """Test loading a preset that extends another"""
        config = load_preset("dpo")

        # Should have values from parent (qlora-default)
        assert config["adapter"] == "qlora"
        assert config["load_in_4bit"] is True
        assert config["lora_r"] == 16

        # Should have values from DPO preset
        assert config["rl"] == "dpo"
        assert config["rl_beta"] == 0.1

    def test_load_none_preset(self):
        """Test loading 'none' preset returns empty config"""
        config = load_preset("none")
        assert config == {}

    def test_load_nonexistent_preset(self):
        """Test loading non-existent preset raises error"""
        with pytest.raises(ValueError) as exc_info:
            load_preset("nonexistent-preset")
        assert "not found" in str(exc_info.value)

    def test_merge_with_user_config(self):
        """Test merging user config with preset"""
        loader = PresetLoader()

        preset_config = {
            "adapter": "qlora",
            "lora_r": 16,
            "learning_rate": 0.0002,
        }

        user_config = {
            "lora_r": 32,  # Override
            "base_model": "my-model",  # New field
        }

        merged = loader.merge_with_user_config(user_config, preset_config)

        # User values override
        assert merged["lora_r"] == 32
        # Preset values preserved
        assert merged["adapter"] == "qlora"
        assert merged["learning_rate"] == 0.0002
        # New user values added
        assert merged["base_model"] == "my-model"

    def test_deep_merge_dicts(self):
        """Test deep merging of nested dicts"""
        loader = PresetLoader()

        base = {"nested": {"a": 1, "b": 2}}
        override = {"nested": {"b": 3, "c": 4}}

        result = loader._deep_merge(base, override)

        assert result["nested"]["a"] == 1
        assert result["nested"]["b"] == 3
        assert result["nested"]["c"] == 4


class TestApplyPresetToConfig:
    """Tests for apply_preset_to_config function"""

    def test_apply_preset_field(self):
        """Test applying preset via 'preset' field"""
        user_config = {
            "preset": "qlora-default",
            "base_model": "meta-llama/Llama-3.1-8B",
            "output_dir": "./outputs",
        }

        result = apply_preset_to_config(user_config)

        # Preset values applied
        assert result["adapter"] == "qlora"
        assert result["load_in_4bit"] is True
        # User values preserved
        assert result["base_model"] == "meta-llama/Llama-3.1-8B"
        assert result["output_dir"] == "./outputs"

    def test_apply_extends_field(self):
        """Test applying preset via 'extends' field"""
        user_config = {
            "extends": "qlora-default",
            "base_model": "my-model",
            "lora_r": 64,  # Override
        }

        result = apply_preset_to_config(user_config)

        assert result["adapter"] == "qlora"
        assert result["lora_r"] == 64  # User override

    def test_user_overrides_preset(self):
        """Test that user values override preset values"""
        user_config = {
            "preset": "qlora-default",
            "lora_r": 128,
            "learning_rate": 0.001,
        }

        result = apply_preset_to_config(user_config)

        assert result["lora_r"] == 128
        assert result["learning_rate"] == 0.001
        # Other preset values preserved
        assert result["lora_alpha"] == 32

    def test_no_preset(self):
        """Test config without preset"""
        user_config = {
            "base_model": "my-model",
            "adapter": "lora",
        }

        result = apply_preset_to_config(user_config)

        assert result["base_model"] == "my-model"
        assert result["adapter"] == "lora"


class TestGetPresetInfo:
    """Tests for get_preset_info function"""

    def test_get_preset_info(self):
        """Test getting preset info"""
        info = get_preset_info("qlora-default")

        assert info.name == "qlora-default"
        assert "QLoRA" in info.description
        assert info.source == "builtin"
        assert info.extends is None

    def test_get_preset_info_with_extends(self):
        """Test getting preset info for preset with inheritance"""
        info = get_preset_info("dpo")

        assert info.name == "dpo"
        assert info.extends == "qlora-default"
        # Config should have resolved values
        assert info.config["adapter"] == "qlora"
        assert info.config["rl"] == "dpo"

    def test_get_preset_info_to_yaml(self):
        """Test converting preset info to YAML"""
        info = get_preset_info("qlora-default")
        yaml_str = info.to_yaml()

        # Should be valid YAML
        parsed = yaml.safe_load(yaml_str)
        assert parsed["adapter"] == "qlora"


class TestListPresets:
    """Tests for list_presets function"""

    def test_list_presets(self):
        """Test listing all presets"""
        presets = list_presets()

        assert len(presets) >= 5  # At least the built-in presets
        names = [p["name"] for p in presets]
        assert "qlora-default" in names
        assert "dpo" in names

    def test_list_presets_sorted(self):
        """Test that presets are sorted by name"""
        presets = list_presets()
        names = [p["name"] for p in presets]
        assert names == sorted(names)


class TestCircularInheritance:
    """Tests for circular inheritance detection"""

    def test_circular_inheritance_detection(self):
        """Test that circular inheritance is detected"""
        registry = PresetRegistry()
        registry.discover_presets()

        # Register presets with circular inheritance
        registry.register_preset("preset-a", {
            "name": "preset-a",
            "extends": "preset-b",
        })
        registry.register_preset("preset-b", {
            "name": "preset-b",
            "extends": "preset-a",
        })

        loader = PresetLoader(registry)

        with pytest.raises(ValueError) as exc_info:
            loader.load("preset-a")
        assert "Circular" in str(exc_info.value) or "exceeded" in str(exc_info.value)
