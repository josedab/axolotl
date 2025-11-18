"""
Preset Loader - Loads and merges preset configurations
"""

import copy
import logging
from pathlib import Path
from typing import Any, Optional

import yaml

from axolotl.presets.registry import PresetRegistry, get_preset_registry

LOG = logging.getLogger("axolotl.presets.loader")

# Maximum depth for preset inheritance to prevent infinite loops
MAX_INHERITANCE_DEPTH = 10


class PresetLoader:
    """Loads preset configurations with inheritance support"""

    def __init__(self, registry: Optional[PresetRegistry] = None):
        self.registry = registry or get_preset_registry()

    def load(self, preset_name: str) -> dict[str, Any]:
        """
        Load a preset by name, resolving inheritance.

        Args:
            preset_name: Name of the preset to load

        Returns:
            Merged configuration dict with inheritance resolved

        Raises:
            ValueError: If preset not found or circular inheritance detected
        """
        if preset_name == "none":
            return {}

        return self._load_with_inheritance(preset_name, depth=0, seen=set())

    def _load_with_inheritance(
        self, preset_name: str, depth: int, seen: set[str]
    ) -> dict[str, Any]:
        """Recursively load preset with inheritance"""
        if depth > MAX_INHERITANCE_DEPTH:
            raise ValueError(
                f"Maximum preset inheritance depth ({MAX_INHERITANCE_DEPTH}) exceeded. "
                f"Check for circular inheritance."
            )

        if preset_name in seen:
            raise ValueError(
                f"Circular preset inheritance detected: {preset_name} already in chain {seen}"
            )

        preset_data = self.registry.get_preset(preset_name)
        if preset_data is None:
            available = [p["name"] for p in self.registry.list_presets()]
            raise ValueError(
                f"Preset '{preset_name}' not found. "
                f"Available presets: {', '.join(available) if available else 'none'}"
            )

        seen = seen | {preset_name}
        result = {}

        # Handle inheritance (extends)
        extends = preset_data.get("extends")
        if extends:
            parent_config = self._load_with_inheritance(extends, depth + 1, seen)
            result = copy.deepcopy(parent_config)

        # Merge current preset on top of parent
        for key, value in preset_data.items():
            # Skip metadata fields
            if key.startswith("_") or key in ("name", "description", "extends"):
                continue
            result[key] = copy.deepcopy(value)

        return result

    def merge_with_user_config(
        self, user_config: dict[str, Any], preset_config: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Merge user configuration on top of preset configuration.

        User values override preset values.

        Args:
            user_config: User's configuration
            preset_config: Loaded preset configuration

        Returns:
            Merged configuration
        """
        result = copy.deepcopy(preset_config)

        for key, value in user_config.items():
            if key in ("preset", "extends"):
                continue

            if isinstance(value, dict) and key in result and isinstance(result[key], dict):
                # Deep merge for dicts
                result[key] = self._deep_merge(result[key], value)
            else:
                # Override for other types
                result[key] = copy.deepcopy(value)

        return result

    def _deep_merge(self, base: dict, override: dict) -> dict:
        """Deep merge two dictionaries"""
        result = copy.deepcopy(base)
        for key, value in override.items():
            if (
                key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)
            ):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = copy.deepcopy(value)
        return result


class PresetInfo:
    """Information about a preset"""

    def __init__(
        self,
        name: str,
        description: str,
        source: str,
        extends: Optional[str],
        config: dict[str, Any],
    ):
        self.name = name
        self.description = description
        self.source = source
        self.extends = extends
        self.config = config

    def to_yaml(self) -> str:
        """Convert preset config to YAML string"""
        return yaml.dump(self.config, default_flow_style=False, sort_keys=False)


# Module-level convenience functions

_loader: Optional[PresetLoader] = None


def get_preset_loader() -> PresetLoader:
    """Get the global preset loader instance"""
    global _loader
    if _loader is None:
        _loader = PresetLoader()
    return _loader


def load_preset(preset_name: str) -> dict[str, Any]:
    """Load a preset by name"""
    return get_preset_loader().load(preset_name)


def list_presets() -> list[dict[str, Any]]:
    """List all available presets"""
    return get_preset_registry().list_presets()


def get_preset_info(preset_name: str) -> PresetInfo:
    """Get detailed information about a preset"""
    registry = get_preset_registry()
    preset_data = registry.get_preset(preset_name)

    if preset_data is None:
        available = [p["name"] for p in registry.list_presets()]
        raise ValueError(
            f"Preset '{preset_name}' not found. "
            f"Available presets: {', '.join(available) if available else 'none'}"
        )

    loader = get_preset_loader()
    resolved_config = loader.load(preset_name)

    return PresetInfo(
        name=preset_name,
        description=preset_data.get("description", "No description"),
        source=preset_data.get("_source", "unknown"),
        extends=preset_data.get("extends"),
        config=resolved_config,
    )


def apply_preset_to_config(config: dict[str, Any]) -> dict[str, Any]:
    """
    Apply preset and extends to a configuration.

    Handles both 'preset' and 'extends' fields:
    - preset: Load a built-in preset as base
    - extends: Extend from another preset (in user config)

    Args:
        config: User configuration dict

    Returns:
        Configuration with preset applied
    """
    loader = get_preset_loader()

    # Handle 'preset' field
    preset_name = config.get("preset")
    extends_name = config.get("extends")

    base_config = {}

    # Load from extends first (if specified)
    if extends_name and extends_name != "none":
        base_config = loader.load(extends_name)

    # Then load from preset (preset takes precedence over extends if both specified)
    if preset_name and preset_name != "none":
        preset_config = loader.load(preset_name)
        # Merge preset on top of extends
        base_config = loader.merge_with_user_config(preset_config, base_config)

    # Merge user config on top
    if base_config:
        result = loader.merge_with_user_config(config, base_config)
    else:
        result = copy.deepcopy(config)

    return result
