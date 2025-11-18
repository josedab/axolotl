"""
Tests for the configuration documentation generator.
"""

import json
import sys
import types
import typing
from typing import Literal, Optional
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, Field

# Add scripts to path for import
sys.path.insert(0, "scripts")

from generate_config_docs import (
    escape_markdown,
    generate_field_table,
    generate_json_schema,
    generate_markdown_docs,
    get_default_value,
    get_field_constraints,
    get_field_description,
    get_field_examples,
    get_field_see_also,
    get_type_string,
    group_fields_by_mixin,
    is_field_deprecated,
)


class TestGetTypeString:
    """Tests for get_type_string function."""

    def test_basic_types(self):
        """Test basic Python types."""
        assert get_type_string(int) == "int"
        assert get_type_string(str) == "str"
        assert get_type_string(float) == "float"
        assert get_type_string(bool) == "bool"
        assert get_type_string(None) == "None"

    def test_optional_types(self):
        """Test Optional types."""
        # Using typing.Optional
        result = get_type_string(Optional[int])
        assert "int" in result
        assert "None" in result

    def test_union_types(self):
        """Test Union types."""
        result = get_type_string(typing.Union[int, str])
        assert "int" in result
        assert "str" in result

    def test_list_types(self):
        """Test list types."""
        result = get_type_string(list[int])
        assert result == "list[int]"

    def test_dict_types(self):
        """Test dict types."""
        result = get_type_string(dict[str, int])
        assert result == "dict[str, int]"

    def test_literal_types(self):
        """Test Literal types."""
        result = get_type_string(Literal["a", "b", "c"])
        assert "Literal" in result
        assert "'a'" in result
        assert "'b'" in result
        assert "'c'" in result


class TestGetDefaultValue:
    """Tests for get_default_value function."""

    def test_required_field(self):
        """Test required field."""
        field = MagicMock()
        field.is_required.return_value = True
        assert get_default_value(field) == "Required"

    def test_none_default(self):
        """Test None default."""
        field = MagicMock()
        field.is_required.return_value = False
        field.default = None
        field.default_factory = None
        assert get_default_value(field) == "None"

    def test_bool_default(self):
        """Test boolean default."""
        field = MagicMock()
        field.is_required.return_value = False
        field.default = True
        field.default_factory = None
        assert get_default_value(field) == "True"

        field.default = False
        assert get_default_value(field) == "False"

    def test_numeric_default(self):
        """Test numeric defaults."""
        field = MagicMock()
        field.is_required.return_value = False
        field.default_factory = None

        field.default = 42
        assert get_default_value(field) == "42"

        field.default = 3.14
        assert get_default_value(field) == "3.14"

    def test_string_default(self):
        """Test string default."""
        field = MagicMock()
        field.is_required.return_value = False
        field.default = "hello"
        field.default_factory = None
        assert get_default_value(field) == '"hello"'


class TestGetFieldDescription:
    """Tests for get_field_description function."""

    def test_json_schema_extra_description(self):
        """Test extracting description from json_schema_extra."""
        field = MagicMock()
        field.json_schema_extra = {"description": "Test description"}
        field.description = None
        assert get_field_description(field) == "Test description"

    def test_field_description(self):
        """Test extracting description from field attribute."""
        field = MagicMock()
        field.json_schema_extra = None
        field.description = "Field description"
        assert get_field_description(field) == "Field description"

    def test_no_description(self):
        """Test field with no description."""
        field = MagicMock()
        field.json_schema_extra = None
        field.description = None
        assert get_field_description(field) == ""

    def test_json_schema_extra_priority(self):
        """Test that json_schema_extra takes priority."""
        field = MagicMock()
        field.json_schema_extra = {"description": "Priority description"}
        field.description = "Secondary description"
        assert get_field_description(field) == "Priority description"


class TestGetFieldConstraints:
    """Tests for get_field_constraints function."""

    def test_ge_constraint(self):
        """Test greater than or equal constraint."""
        field = MagicMock()
        field.metadata = []
        field.ge = 0
        field.gt = None
        field.le = None
        field.lt = None
        field.min_length = None
        field.max_length = None
        field.pattern = None
        result = get_field_constraints(field, int)
        assert ">= 0" in result

    def test_multiple_constraints(self):
        """Test multiple constraints."""
        field = MagicMock()
        field.metadata = []
        field.ge = 1
        field.gt = None
        field.le = 100
        field.lt = None
        field.min_length = None
        field.max_length = None
        field.pattern = None
        result = get_field_constraints(field, int)
        assert ">= 1" in result
        assert "<= 100" in result

    def test_empty_constraints(self):
        """Test field with no constraints."""
        field = MagicMock()
        field.metadata = []
        field.ge = None
        field.gt = None
        field.le = None
        field.lt = None
        field.min_length = None
        field.max_length = None
        field.pattern = None
        result = get_field_constraints(field, int)
        assert result == ""


class TestGetFieldExamples:
    """Tests for get_field_examples function."""

    def test_with_examples(self):
        """Test field with examples."""
        field = MagicMock()
        field.json_schema_extra = {"examples": [8, 16, 32]}
        result = get_field_examples(field)
        assert result == [8, 16, 32]

    def test_without_examples(self):
        """Test field without examples."""
        field = MagicMock()
        field.json_schema_extra = None
        result = get_field_examples(field)
        assert result == []


class TestGetFieldSeeAlso:
    """Tests for get_field_see_also function."""

    def test_with_see_also(self):
        """Test field with see_also."""
        field = MagicMock()
        field.json_schema_extra = {"see_also": ["lora_alpha", "lora_dropout"]}
        result = get_field_see_also(field)
        assert result == ["lora_alpha", "lora_dropout"]

    def test_without_see_also(self):
        """Test field without see_also."""
        field = MagicMock()
        field.json_schema_extra = None
        result = get_field_see_also(field)
        assert result == []


class TestIsFieldDeprecated:
    """Tests for is_field_deprecated function."""

    def test_deprecated_field(self):
        """Test deprecated field."""
        field = MagicMock()
        field.deprecated = "Use new_field instead"
        assert is_field_deprecated(field) is True

    def test_not_deprecated_field(self):
        """Test non-deprecated field."""
        field = MagicMock()
        field.deprecated = None
        assert is_field_deprecated(field) is False


class TestEscapeMarkdown:
    """Tests for escape_markdown function."""

    def test_pipe_escape(self):
        """Test pipe character escaping."""
        result = escape_markdown("a | b | c")
        assert result == "a \\| b \\| c"

    def test_newline_escape(self):
        """Test newline escaping."""
        result = escape_markdown("line1\nline2")
        assert result == "line1 line2"

    def test_combined_escape(self):
        """Test combined escaping."""
        result = escape_markdown("a | b\nc | d")
        assert result == "a \\| b c \\| d"


class TestGroupFieldsByMixin:
    """Tests for group_fields_by_mixin function."""

    def test_simple_model(self):
        """Test grouping fields from a simple model."""

        class SimpleConfig(BaseModel):
            field1: str = "default"
            field2: int = 0

        groups = group_fields_by_mixin(SimpleConfig)
        assert "SimpleConfig" in groups
        assert "field1" in groups["SimpleConfig"]
        assert "field2" in groups["SimpleConfig"]

    def test_inherited_model(self):
        """Test grouping fields from inherited models."""

        class ParentConfig(BaseModel):
            parent_field: str = "parent"

        class ChildConfig(ParentConfig):
            child_field: int = 0

        groups = group_fields_by_mixin(ChildConfig)
        # Both parent and child fields should be present
        all_fields = set()
        for fields in groups.values():
            all_fields.update(fields.keys())

        assert "parent_field" in all_fields
        assert "child_field" in all_fields


class TestGenerateFieldTable:
    """Tests for generate_field_table function."""

    def test_basic_table(self):
        """Test generating a basic field table."""

        class TestConfig(BaseModel):
            test_field: str = Field(
                default="default",
                json_schema_extra={"description": "A test field"},
            )

        fields = TestConfig.model_fields
        result = generate_field_table(fields, TestConfig)

        # Check table structure
        assert "| Field |" in result
        assert "| Type |" in result
        assert "| Default |" in result
        assert "| Description |" in result
        assert "`test_field`" in result
        assert "A test field" in result


class TestGenerateMarkdownDocs:
    """Tests for generate_markdown_docs function."""

    def test_generates_markdown(self):
        """Test that markdown is generated."""

        class TestConfig(BaseModel):
            field1: str = Field(
                default="value",
                json_schema_extra={"description": "First field"},
            )

        result = generate_markdown_docs(TestConfig)

        # Check markdown structure
        assert "# Configuration Reference" in result
        assert "---" in result


class TestGenerateJsonSchema:
    """Tests for generate_json_schema function."""

    def test_generates_valid_json(self):
        """Test that valid JSON is generated."""

        class TestConfig(BaseModel):
            field1: str = "default"
            field2: int = 0

        result = generate_json_schema(TestConfig)

        # Should be valid JSON
        parsed = json.loads(result)
        assert "properties" in parsed
        assert "field1" in parsed["properties"]
        assert "field2" in parsed["properties"]


class TestIntegration:
    """Integration tests for the documentation generator."""

    def test_axolotl_config_docs(self):
        """Test generating docs from actual AxolotlInputConfig."""
        from axolotl.utils.schemas.config import AxolotlInputConfig

        # Generate markdown
        markdown = generate_markdown_docs(AxolotlInputConfig)

        # Should contain main sections
        assert "# Configuration Reference" in markdown
        assert "## " in markdown  # Should have section headers

        # Should contain some known fields
        assert "base_model" in markdown.lower() or "learning_rate" in markdown.lower()

    def test_axolotl_json_schema(self):
        """Test generating JSON schema from actual AxolotlInputConfig."""
        from axolotl.utils.schemas.config import AxolotlInputConfig

        # Generate JSON schema
        json_str = generate_json_schema(AxolotlInputConfig)

        # Should be valid JSON
        schema = json.loads(json_str)
        assert "properties" in schema

    def test_group_fields_by_mixin_axolotl(self):
        """Test grouping fields from AxolotlInputConfig."""
        from axolotl.utils.schemas.config import AxolotlInputConfig

        groups = group_fields_by_mixin(AxolotlInputConfig)

        # Should have multiple groups
        assert len(groups) > 1

        # Should have known mixin names
        group_names = set(groups.keys())
        # At least some of these should be present
        expected_names = {
            "AxolotlInputConfig",
            "ModelInputConfig",
            "HyperparametersConfig",
            "LoraConfig",
        }
        assert len(group_names.intersection(expected_names)) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
