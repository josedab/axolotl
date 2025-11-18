"""
Axolotl Preset System

Provides configuration presets and inheritance for simplified configuration.
"""

from axolotl.presets.loader import (
    PresetLoader,
    get_preset_loader,
    list_presets,
    load_preset,
    get_preset_info,
)
from axolotl.presets.registry import PresetRegistry, get_preset_registry

__all__ = [
    "PresetLoader",
    "PresetRegistry",
    "get_preset_loader",
    "get_preset_registry",
    "list_presets",
    "load_preset",
    "get_preset_info",
]
