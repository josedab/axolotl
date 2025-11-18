#!/usr/bin/env python3
# pylint: disable=too-many-lines
"""
Configuration Schema Documentation Generator

Generates comprehensive configuration reference documentation from Pydantic schema
definitions, ensuring documentation stays in sync with code.

Usage:
    # Generate markdown
    python scripts/generate_config_docs.py > docs/config-reference.md

    # Generate JSON schema
    python scripts/generate_config_docs.py --format json > docs/schema.json

    # Generate with specific output file
    python scripts/generate_config_docs.py --output docs/config-reference.md
"""

import argparse
import json
import sys
import types
import typing
from typing import Any, get_args, get_origin

from pydantic import BaseModel
from pydantic.fields import FieldInfo

from axolotl.utils.schemas.config import AxolotlInputConfig


def get_type_string(annotation: Any) -> str:
    """Convert a type annotation to a readable string."""
    if annotation is None:
        return "None"

    # Handle None type
    if annotation is type(None):
        return "None"

    # Handle basic types
    if isinstance(annotation, type):
        return annotation.__name__

    # Handle string annotations
    if isinstance(annotation, str):
        return annotation

    # Handle Union types (Python 3.10+ syntax: X | Y)
    if hasattr(annotation, "__class__") and annotation.__class__ is types.UnionType:
        args = annotation.__args__
        type_strs = [get_type_string(arg) for arg in args]
        return " | ".join(type_strs)

    # Handle typing module types
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is typing.Union:
        type_strs = [get_type_string(arg) for arg in args]
        # Simplify Optional[X] to X | None
        if len(type_strs) == 2 and "None" in type_strs:
            other = [t for t in type_strs if t != "None"][0]
            return f"{other} | None"
        return " | ".join(type_strs)

    if origin is typing.Annotated:
        # Return the base type from Annotated
        if args:
            return get_type_string(args[0])
        return str(annotation)

    if origin is list or origin is typing.List:
        if args:
            return f"list[{get_type_string(args[0])}]"
        return "list"

    if origin is dict or origin is typing.Dict:
        if args and len(args) >= 2:
            return f"dict[{get_type_string(args[0])}, {get_type_string(args[1])}]"
        return "dict"

    if origin is typing.Literal:
        values = ", ".join(repr(arg) for arg in args)
        return f"Literal[{values}]"

    # Handle other generic types
    if origin is not None:
        origin_name = getattr(origin, "__name__", str(origin))
        if args:
            args_str = ", ".join(get_type_string(arg) for arg in args)
            return f"{origin_name}[{args_str}]"
        return origin_name

    # Fallback to string representation
    result = str(annotation)
    # Clean up common patterns
    result = result.replace("typing.", "")
    result = result.replace("<class '", "").replace("'>", "")
    return result


def get_default_value(field: FieldInfo) -> str:
    """Get the default value as a string for display."""
    if field.is_required():
        return "Required"

    default = field.default

    # Handle PydanticUndefined
    if str(default) == "PydanticUndefined":
        if field.default_factory is not None:
            return "factory"
        return "Required"

    if default is None:
        return "None"

    if isinstance(default, bool):
        return str(default)

    if isinstance(default, (int, float)):
        return str(default)

    if isinstance(default, str):
        return f'"{default}"'

    if isinstance(default, (list, dict)):
        return json.dumps(default)

    return str(default)


def get_field_description(field: FieldInfo) -> str:
    """Extract description from field info."""
    # Check json_schema_extra first (Axolotl's pattern)
    if field.json_schema_extra and isinstance(field.json_schema_extra, dict):
        desc = field.json_schema_extra.get("description", "")
        if desc:
            return desc

    # Check field description attribute
    if field.description:
        return field.description

    return ""


def get_field_constraints(field: FieldInfo, annotation: Any) -> str:
    """Extract constraints from field metadata."""
    constraints = []

    # Check field-level constraints (Pydantic v2 uses metadata)
    if hasattr(field, 'metadata') and field.metadata:
        for meta in field.metadata:
            meta_str = str(meta)
            # Extract common constraint patterns
            if 'Ge(' in meta_str or 'ge=' in meta_str:
                constraints.append(meta_str)
            elif 'Gt(' in meta_str or 'gt=' in meta_str:
                constraints.append(meta_str)
            elif 'Le(' in meta_str or 'le=' in meta_str:
                constraints.append(meta_str)
            elif 'Lt(' in meta_str or 'lt=' in meta_str:
                constraints.append(meta_str)
            elif 'MinLen' in meta_str:
                constraints.append(meta_str)
            elif 'MaxLen' in meta_str:
                constraints.append(meta_str)
            elif 'Pattern' in meta_str:
                constraints.append(meta_str)

    # Fallback for older Pydantic versions
    if hasattr(field, 'ge') and field.ge is not None:
        constraints.append(f">= {field.ge}")
    if hasattr(field, 'gt') and field.gt is not None:
        constraints.append(f"> {field.gt}")
    if hasattr(field, 'le') and field.le is not None:
        constraints.append(f"<= {field.le}")
    if hasattr(field, 'lt') and field.lt is not None:
        constraints.append(f"< {field.lt}")
    if hasattr(field, 'min_length') and field.min_length is not None:
        constraints.append(f"min_len={field.min_length}")
    if hasattr(field, 'max_length') and field.max_length is not None:
        constraints.append(f"max_len={field.max_length}")
    if hasattr(field, 'pattern') and field.pattern is not None:
        constraints.append(f"pattern={field.pattern}")

    # Check Annotated metadata for constraints
    if get_origin(annotation) is typing.Annotated:
        args = get_args(annotation)
        for arg in args[1:]:  # Skip the first arg (the actual type)
            arg_str = str(arg)
            if "MinLen" in arg_str or "MaxLen" in arg_str:
                constraints.append(arg_str)

    return ", ".join(constraints) if constraints else ""


def get_field_examples(field: FieldInfo) -> list[Any]:
    """Extract examples from field json_schema_extra."""
    if field.json_schema_extra and isinstance(field.json_schema_extra, dict):
        examples = field.json_schema_extra.get("examples", [])
        if examples:
            return examples
    return []


def get_field_see_also(field: FieldInfo) -> list[str]:
    """Extract see_also references from field json_schema_extra."""
    if field.json_schema_extra and isinstance(field.json_schema_extra, dict):
        see_also = field.json_schema_extra.get("see_also", [])
        if see_also:
            return see_also
    return []


def get_field_category(field: FieldInfo) -> str:
    """Extract category from field json_schema_extra."""
    if field.json_schema_extra and isinstance(field.json_schema_extra, dict):
        return field.json_schema_extra.get("category", "")
    return ""


def is_field_deprecated(field: FieldInfo) -> bool:
    """Check if a field is marked as deprecated."""
    return field.deprecated is not None and field.deprecated


def group_fields_by_mixin(config_class: type[BaseModel]) -> dict[str, dict[str, FieldInfo]]:
    """Group fields by their source mixin class."""
    groups: dict[str, dict[str, FieldInfo]] = {}
    seen_fields: set[str] = set()

    # Get MRO excluding BaseModel and object
    mro_classes = [
        cls for cls in config_class.__mro__
        if cls not in (BaseModel, object)
        and hasattr(cls, "__annotations__")
        and cls.__annotations__  # Only classes with annotations
    ]

    # Process classes in MRO order (most specific first)
    for cls in mro_classes:
        class_name = cls.__name__

        # Skip internal classes
        if class_name.startswith("_"):
            continue

        # Get fields defined directly in this class
        direct_annotations = cls.__annotations__

        for field_name in direct_annotations:
            if field_name in seen_fields:
                continue
            if field_name.startswith("_"):
                continue

            # Get field info from the config class
            if field_name in config_class.model_fields:
                field_info = config_class.model_fields[field_name]

                if class_name not in groups:
                    groups[class_name] = {}

                groups[class_name][field_name] = field_info
                seen_fields.add(field_name)

    return groups


def escape_markdown(text: str) -> str:
    """Escape special markdown characters in text."""
    # Replace pipe characters which break tables
    text = text.replace("|", "\\|")
    # Replace newlines with spaces
    text = text.replace("\n", " ")
    return text


def generate_field_table(
    fields: dict[str, FieldInfo],
    config_class: type[BaseModel],
    include_constraints: bool = True,
    include_examples: bool = False
) -> str:
    """Generate markdown table for fields."""
    if include_constraints:
        header = "| Field | Type | Default | Constraints | Description |\n"
        header += "|-------|------|---------|-------------|-------------|\n"
    else:
        header = "| Field | Type | Default | Description |\n"
        header += "|-------|------|---------|-------------|\n"

    rows = []

    for name, field in fields.items():
        # Get annotation from config class
        if name in config_class.model_fields:
            annotation = config_class.model_fields[name].annotation
        else:
            annotation = None

        field_type = get_type_string(annotation)
        default = get_default_value(field)
        description = escape_markdown(get_field_description(field))

        # Mark deprecated fields
        if is_field_deprecated(field):
            description = f"**DEPRECATED** {description}"

        if include_constraints:
            constraints = get_field_constraints(field, annotation)
            row = f"| `{name}` | `{field_type}` | `{default}` | {constraints} | {description} |"
        else:
            row = f"| `{name}` | `{field_type}` | `{default}` | {description} |"

        rows.append(row)

    return header + "\n".join(rows)


def generate_examples_section(fields: dict[str, FieldInfo]) -> str:
    """Generate examples section for fields with examples."""
    examples_md = ""

    for name, field in fields.items():
        examples = get_field_examples(field)
        if examples:
            if not examples_md:
                examples_md = "\n### Examples\n\n```yaml\n"
            examples_md += f"{name}: {examples[0]}\n"

    if examples_md:
        examples_md += "```\n"

    return examples_md


def generate_see_also_section(fields: dict[str, FieldInfo]) -> str:
    """Generate see also section for related fields."""
    see_also_items = set()

    for field in fields.values():
        see_also = get_field_see_also(field)
        see_also_items.update(see_also)

    if see_also_items:
        items = ", ".join(f"`{item}`" for item in sorted(see_also_items))
        return f"\n### Related Configuration\n\n{items}\n"

    return ""


def generate_markdown_docs(config_class: type[BaseModel]) -> str:
    """Generate markdown documentation from Pydantic schema."""
    groups = group_fields_by_mixin(config_class)

    markdown = "# Configuration Reference\n\n"
    markdown += "This document provides a complete reference for all Axolotl configuration options.\n\n"
    markdown += "---\n\n"

    # Define a preferred order for groups (main ones first)
    preferred_order = [
        "AxolotlInputConfig",
        "ModelInputConfig",
        "ModelOutputConfig",
        "HyperparametersConfig",
        "LoraConfig",
        "ReLoRAConfig",
        "QLoRAConfig",
        "WandbConfig",
        "MLFlowConfig",
        "CometConfig",
        "OpenTelemetryConfig",
        "LISAConfig",
        "GradioConfig",
        "RayConfig",
        "MultiModalConfig",
        "JaggedLRConfig",
        "RemappedParameters",
        "DeprecatedParameters",
    ]

    # Sort groups by preferred order, then alphabetically
    def sort_key(group_name: str) -> tuple[int, str]:
        if group_name in preferred_order:
            return (preferred_order.index(group_name), group_name)
        return (len(preferred_order), group_name)

    sorted_groups = sorted(groups.keys(), key=sort_key)

    for group_name in sorted_groups:
        group_fields = groups[group_name]

        if not group_fields:
            continue

        # Create human-readable section title
        title = group_name.replace("Config", " Configuration")
        title = title.replace("Mixin", "")

        markdown += f"## {title}\n\n"
        markdown += generate_field_table(group_fields, config_class)
        markdown += "\n"

        # Add examples if available
        examples = generate_examples_section(group_fields)
        if examples:
            markdown += examples

        # Add see also section if available
        see_also = generate_see_also_section(group_fields)
        if see_also:
            markdown += see_also

        markdown += "\n"

    return markdown


def generate_json_schema(config_class: type[BaseModel]) -> str:
    """Generate JSON schema from Pydantic model."""
    try:
        schema = config_class.model_json_schema()
        return json.dumps(schema, indent=2)
    except Exception as e:
        # Some fields may contain types that can't be serialized to JSON schema
        # (e.g., torch.dtype). In this case, return a simplified schema.
        print(f"Warning: Could not generate full JSON schema ({e})", file=sys.stderr)
        print("Generating simplified schema from model fields...", file=sys.stderr)

        simplified_schema = {
            "title": config_class.__name__,
            "type": "object",
            "properties": {},
        }

        for name, field in config_class.model_fields.items():
            description = get_field_description(field)
            default = get_default_value(field)

            simplified_schema["properties"][name] = {
                "description": description,
                "default": default if default != "Required" else None,
            }

        return json.dumps(simplified_schema, indent=2)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate configuration documentation from Pydantic schemas"
    )
    parser.add_argument(
        "--format",
        choices=["markdown", "json"],
        default="markdown",
        help="Output format (default: markdown)"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        help="Output file path (default: stdout)"
    )
    parser.add_argument(
        "--no-constraints",
        action="store_true",
        help="Exclude constraints column from tables"
    )

    args = parser.parse_args()

    # Generate documentation
    if args.format == "json":
        output = generate_json_schema(AxolotlInputConfig)
    else:
        output = generate_markdown_docs(AxolotlInputConfig)

    # Write output
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output)
        print(f"Documentation written to {args.output}", file=sys.stderr)
    else:
        print(output)


if __name__ == "__main__":
    main()
