"""Tests for CLI preset commands"""

import tempfile
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from axolotl.cli.presets import presets


class TestPresetsListCommand:
    """Tests for 'axolotl presets list' command"""

    def test_list_presets(self):
        """Test listing presets"""
        runner = CliRunner()
        result = runner.invoke(presets, ["list"])

        assert result.exit_code == 0
        assert "Available Presets" in result.output
        assert "qlora-default" in result.output
        assert "dpo" in result.output

    def test_list_shows_descriptions(self):
        """Test that descriptions are shown"""
        runner = CliRunner()
        result = runner.invoke(presets, ["list"])

        assert result.exit_code == 0
        assert "QLoRA" in result.output or "qlora" in result.output.lower()


class TestPresetsShowCommand:
    """Tests for 'axolotl presets show' command"""

    def test_show_preset(self):
        """Test showing preset details"""
        runner = CliRunner()
        result = runner.invoke(presets, ["show", "qlora-default"])

        assert result.exit_code == 0
        assert "qlora-default" in result.output
        assert "adapter: qlora" in result.output
        assert "lora_r:" in result.output

    def test_show_preset_with_extends(self):
        """Test showing preset that extends another"""
        runner = CliRunner()
        result = runner.invoke(presets, ["show", "dpo"])

        assert result.exit_code == 0
        assert "Extends:" in result.output
        assert "qlora-default" in result.output

    def test_show_nonexistent_preset(self):
        """Test showing non-existent preset"""
        runner = CliRunner()
        result = runner.invoke(presets, ["show", "nonexistent"])

        assert result.exit_code == 1
        assert "not found" in result.output


class TestPresetsCreateCommand:
    """Tests for 'axolotl presets create' command"""

    def test_create_config(self):
        """Test creating config from preset"""
        runner = CliRunner()
        result = runner.invoke(presets, ["create", "qlora-default"])

        assert result.exit_code == 0
        assert "preset: qlora-default" in result.output
        assert "base_model: YOUR_MODEL_HERE" in result.output

    def test_create_config_to_file(self):
        """Test creating config and saving to file"""
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "config.yml"
            result = runner.invoke(
                presets, ["create", "qlora-default", "-o", str(output_file)]
            )

            assert result.exit_code == 0
            assert output_file.exists()

            # Verify file content
            with open(output_file) as f:
                content = f.read()
            assert "preset: qlora-default" in content

    def test_create_shows_preset_defaults(self):
        """Test that create shows preset defaults in comments"""
        runner = CliRunner()
        result = runner.invoke(presets, ["create", "qlora-default"])

        assert result.exit_code == 0
        # Should have comments showing default values
        assert "#" in result.output
        assert "lora_r" in result.output


class TestPresetsValidateCommand:
    """Tests for 'axolotl presets validate' command"""

    def test_validate_basic_config(self):
        """Test validating a basic config"""
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "config.yml"
            config = {
                "preset": "qlora-default",
                "base_model": "meta-llama/Llama-3.1-8B",
                "output_dir": "./outputs",
                "datasets": [{"path": "test-dataset", "type": "alpaca"}],
            }
            with open(config_file, "w") as f:
                yaml.dump(config, f)

            result = runner.invoke(presets, ["validate", str(config_file)])

            assert result.exit_code == 0
            assert "Validation passed" in result.output

    def test_validate_with_explain(self):
        """Test validating with --explain flag"""
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "config.yml"
            config = {
                "preset": "qlora-default",
                "base_model": "meta-llama/Llama-3.1-8B",
                "output_dir": "./outputs",
            }
            with open(config_file, "w") as f:
                yaml.dump(config, f)

            result = runner.invoke(presets, ["validate", str(config_file), "--explain"])

            assert result.exit_code == 0
            assert "Values from preset" in result.output

    def test_validate_missing_base_model(self):
        """Test validation fails without base_model"""
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "config.yml"
            config = {
                "preset": "qlora-default",
                "output_dir": "./outputs",
            }
            with open(config_file, "w") as f:
                yaml.dump(config, f)

            result = runner.invoke(presets, ["validate", str(config_file)])

            assert result.exit_code == 1
            assert "base_model" in result.output

    def test_validate_invalid_preset(self):
        """Test validation with invalid preset"""
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "config.yml"
            config = {
                "preset": "nonexistent-preset",
                "base_model": "some-model",
            }
            with open(config_file, "w") as f:
                yaml.dump(config, f)

            result = runner.invoke(presets, ["validate", str(config_file)])

            assert result.exit_code == 1
            assert "not found" in result.output

    def test_validate_shows_recommendations(self):
        """Test that validation shows recommendations"""
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "config.yml"
            config = {
                "preset": "qlora-default",
                "base_model": "meta-llama/Meta-Llama-3.1-70B",
                "output_dir": "./outputs",
                "gradient_checkpointing": False,
            }
            with open(config_file, "w") as f:
                yaml.dump(config, f)

            result = runner.invoke(presets, ["validate", str(config_file)])

            # May have recommendations for large model
            assert "Validation passed" in result.output or "Recommendations" in result.output


class TestPresetsIntegration:
    """Integration tests for preset system"""

    def test_full_workflow(self):
        """Test complete preset workflow: list -> show -> create -> validate"""
        runner = CliRunner()

        # 1. List presets
        result = runner.invoke(presets, ["list"])
        assert result.exit_code == 0

        # 2. Show preset details
        result = runner.invoke(presets, ["show", "qlora-default"])
        assert result.exit_code == 0

        # 3. Create config from preset
        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "config.yml"
            result = runner.invoke(
                presets, ["create", "qlora-default", "-o", str(config_file)]
            )
            assert result.exit_code == 0

            # Modify config with actual values
            with open(config_file) as f:
                config = yaml.safe_load(f)
            config["base_model"] = "meta-llama/Llama-3.1-8B"
            config["datasets"][0]["path"] = "tatsu-lab/alpaca"
            with open(config_file, "w") as f:
                yaml.dump(config, f)

            # 4. Validate config
            result = runner.invoke(presets, ["validate", str(config_file)])
            assert result.exit_code == 0
