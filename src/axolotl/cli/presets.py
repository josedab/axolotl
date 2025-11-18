"""CLI commands for managing presets"""

import click
import yaml

from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)


@click.group()
def presets():
    """Manage configuration presets"""
    pass


@presets.command(name="list")
def list_presets():
    """List all available presets"""
    from axolotl.presets import list_presets as get_presets

    preset_list = get_presets()

    if not preset_list:
        click.echo("No presets found.")
        return

    click.echo("\nAvailable Presets:")
    click.echo("-" * 50)

    for preset in preset_list:
        name = preset["name"]
        desc = preset["description"]
        source = preset["source"]
        extends = preset.get("extends")

        # Format output
        source_indicator = "[user]" if source == "user" else ""
        extends_info = f" (extends: {extends})" if extends else ""

        click.echo(f"  {name:<20} {source_indicator}")
        click.echo(f"    {desc}{extends_info}")
        click.echo()

    click.echo("Use 'axolotl presets show <name>' for details.")


@presets.command()
@click.argument("name")
def show(name: str):
    """Show details of a specific preset"""
    from axolotl.presets import get_preset_info

    try:
        info = get_preset_info(name)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        raise SystemExit(1)

    click.echo(f"\nPreset: {info.name}")
    click.echo(f"Description: {info.description}")
    click.echo(f"Source: {info.source}")
    if info.extends:
        click.echo(f"Extends: {info.extends}")

    click.echo("\nConfiguration:")
    click.echo("-" * 50)

    # Format config nicely
    config_yaml = yaml.dump(info.config, default_flow_style=False, sort_keys=False)
    for line in config_yaml.split("\n"):
        click.echo(f"  {line}")

    click.echo("\nUsage:")
    click.echo("-" * 50)
    click.echo(f"  preset: {name}")
    click.echo("  base_model: your-model-here")
    click.echo("  datasets:")
    click.echo("    - path: your-dataset")
    click.echo("  output_dir: ./outputs")


@presets.command()
@click.argument("name")
@click.option("--output", "-o", type=click.Path(), help="Output file (default: stdout)")
def create(name: str, output: str):
    """Create a configuration file from a preset"""
    from axolotl.presets import get_preset_info

    try:
        info = get_preset_info(name)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        raise SystemExit(1)

    # Create a template config
    template = {
        "preset": name,
        "base_model": "YOUR_MODEL_HERE",
        "datasets": [
            {
                "path": "YOUR_DATASET_HERE",
                "type": "alpaca",
            }
        ],
        "output_dir": "./outputs",
    }

    # Add comment explaining the preset
    output_content = f"# Configuration using preset: {name}\n"
    output_content += f"# {info.description}\n"
    output_content += "#\n"
    output_content += "# The preset provides these defaults:\n"
    for key, value in info.config.items():
        output_content += f"#   {key}: {value}\n"
    output_content += "#\n"
    output_content += "# Override any values below as needed:\n\n"

    output_content += yaml.dump(template, default_flow_style=False, sort_keys=False)

    if output:
        with open(output, "w", encoding="utf-8") as f:
            f.write(output_content)
        click.echo(f"Configuration written to {output}")
    else:
        click.echo(output_content)


@presets.command()
@click.argument("config", type=click.Path(exists=True))
@click.option("--explain", is_flag=True, help="Show detailed explanations")
def validate(config: str, explain: bool):
    """Validate a configuration file with preset support"""
    import yaml as pyyaml

    from axolotl.presets.loader import apply_preset_to_config
    from axolotl.utils.detection.auto_configure import get_configuration_recommendations

    # Load the config file
    with open(config, "r", encoding="utf-8") as f:
        user_config = pyyaml.safe_load(f)

    click.echo(f"\nValidating: {config}")
    click.echo("-" * 50)

    # Check for preset
    preset_name = user_config.get("preset")
    extends_name = user_config.get("extends")

    if preset_name:
        click.echo(f"Using preset: {preset_name}")
    if extends_name:
        click.echo(f"Extends: {extends_name}")

    # Apply preset
    try:
        merged_config = apply_preset_to_config(user_config)
        click.echo("Preset applied successfully")
    except ValueError as e:
        click.echo(f"Error applying preset: {e}", err=True)
        raise SystemExit(1)

    # Show what the preset provides
    if explain and (preset_name or extends_name):
        click.echo("\nValues from preset:")
        for key, value in merged_config.items():
            if key not in user_config:
                click.echo(f"  {key}: {value}")

    # Get recommendations
    recommendations = get_configuration_recommendations(merged_config)

    if recommendations:
        click.echo("\nRecommendations:")
        for rec in recommendations:
            click.echo(f"  - {rec['field']}: {rec['reason']}")
            if explain:
                click.echo(f"    Current: {rec['current']}, Recommended: {rec['recommended']}")

    # Basic validation
    if not merged_config.get("base_model"):
        click.echo("\nError: 'base_model' is required", err=True)
        raise SystemExit(1)

    if not merged_config.get("output_dir"):
        click.echo("\nWarning: 'output_dir' not specified")

    if not merged_config.get("datasets"):
        click.echo("\nWarning: No datasets specified")

    click.echo("\nValidation passed!")

    # Show final merged config if explain flag
    if explain:
        click.echo("\nFinal merged configuration:")
        click.echo("-" * 50)
        config_yaml = yaml.dump(merged_config, default_flow_style=False, sort_keys=False)
        for line in config_yaml.split("\n"):
            click.echo(f"  {line}")


def main():
    """Entry point for presets CLI"""
    presets()


if __name__ == "__main__":
    main()
