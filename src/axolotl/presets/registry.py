"""
Preset Registry - Manages discovery and registration of presets
"""

import logging
from pathlib import Path
from typing import Any, Optional

import yaml

LOG = logging.getLogger("axolotl.presets.registry")

# Default preset directory within the package
DEFAULT_PRESET_DIR = Path(__file__).parent / "configs"

# User preset directories
USER_PRESET_DIRS = [
    Path.home() / ".axolotl" / "presets",
    Path.cwd() / ".axolotl" / "presets",
]


class PresetRegistry:
    """Registry for discovering and managing presets"""

    _instance: Optional["PresetRegistry"] = None

    def __init__(self):
        self._presets: dict[str, dict[str, Any]] = {}
        self._preset_paths: dict[str, Path] = {}
        self._loaded = False

    @classmethod
    def get_instance(cls) -> "PresetRegistry":
        """Get singleton instance"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def discover_presets(self, force: bool = False) -> None:
        """Discover all available presets from default and user directories"""
        if self._loaded and not force:
            return

        self._presets = {}
        self._preset_paths = {}

        # Load from default directory first
        if DEFAULT_PRESET_DIR.exists():
            self._load_presets_from_dir(DEFAULT_PRESET_DIR, source="builtin")

        # Load from user directories (can override defaults)
        for user_dir in USER_PRESET_DIRS:
            if user_dir.exists():
                self._load_presets_from_dir(user_dir, source="user")

        self._loaded = True
        LOG.debug(f"Discovered {len(self._presets)} presets")

    def _load_presets_from_dir(self, directory: Path, source: str) -> None:
        """Load all preset files from a directory"""
        for preset_file in directory.glob("*.yml"):
            try:
                with open(preset_file, "r", encoding="utf-8") as f:
                    preset_data = yaml.safe_load(f)

                if not preset_data:
                    continue

                # Get preset name from file or 'name' field
                preset_name = preset_data.get("name", preset_file.stem)
                preset_data["_source"] = source
                preset_data["_path"] = str(preset_file)

                self._presets[preset_name] = preset_data
                self._preset_paths[preset_name] = preset_file
                LOG.debug(f"Loaded preset '{preset_name}' from {preset_file}")

            except Exception as e:
                LOG.warning(f"Failed to load preset from {preset_file}: {e}")

        # Also check for .yaml extension
        for preset_file in directory.glob("*.yaml"):
            try:
                with open(preset_file, "r", encoding="utf-8") as f:
                    preset_data = yaml.safe_load(f)

                if not preset_data:
                    continue

                preset_name = preset_data.get("name", preset_file.stem)
                preset_data["_source"] = source
                preset_data["_path"] = str(preset_file)

                self._presets[preset_name] = preset_data
                self._preset_paths[preset_name] = preset_file

            except Exception as e:
                LOG.warning(f"Failed to load preset from {preset_file}: {e}")

    def get_preset(self, name: str) -> Optional[dict[str, Any]]:
        """Get a preset by name"""
        self.discover_presets()
        return self._presets.get(name)

    def get_preset_path(self, name: str) -> Optional[Path]:
        """Get the path to a preset file"""
        self.discover_presets()
        return self._preset_paths.get(name)

    def list_presets(self) -> list[dict[str, Any]]:
        """List all available presets with metadata"""
        self.discover_presets()
        presets = []
        for name, data in self._presets.items():
            presets.append({
                "name": name,
                "description": data.get("description", "No description"),
                "source": data.get("_source", "unknown"),
                "extends": data.get("extends"),
            })
        return sorted(presets, key=lambda x: x["name"])

    def preset_exists(self, name: str) -> bool:
        """Check if a preset exists"""
        self.discover_presets()
        return name in self._presets

    def register_preset(self, name: str, data: dict[str, Any]) -> None:
        """Register a preset programmatically"""
        self.discover_presets()
        data["_source"] = "programmatic"
        self._presets[name] = data

    def clear(self) -> None:
        """Clear all loaded presets"""
        self._presets = {}
        self._preset_paths = {}
        self._loaded = False


def get_preset_registry() -> PresetRegistry:
    """Get the global preset registry instance"""
    return PresetRegistry.get_instance()
