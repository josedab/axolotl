"""Tests for dashboard configuration schema."""

import pytest

from axolotl.utils.schemas.integrations import DashboardConfig


class TestDashboardConfig:
    """Tests for DashboardConfig schema."""

    def test_default_values(self):
        """Test that default values are set correctly."""
        config = DashboardConfig()

        assert config.dashboard is False
        assert config.dashboard_host == "0.0.0.0"
        assert config.dashboard_port == 8080
        assert config.dashboard_max_history == 10000

    def test_custom_values(self):
        """Test that custom values can be set."""
        config = DashboardConfig(
            dashboard=True,
            dashboard_host="127.0.0.1",
            dashboard_port=3000,
            dashboard_max_history=5000,
        )

        assert config.dashboard is True
        assert config.dashboard_host == "127.0.0.1"
        assert config.dashboard_port == 3000
        assert config.dashboard_max_history == 5000

    def test_none_values(self):
        """Test that None values are allowed."""
        config = DashboardConfig(
            dashboard=None,
            dashboard_host=None,
            dashboard_port=None,
            dashboard_max_history=None,
        )

        assert config.dashboard is None
        assert config.dashboard_host is None
        assert config.dashboard_port is None
        assert config.dashboard_max_history is None

    def test_model_dump(self):
        """Test that the model can be serialized."""
        config = DashboardConfig(
            dashboard=True,
            dashboard_port=9000,
        )

        data = config.model_dump()

        assert data["dashboard"] is True
        assert data["dashboard_port"] == 9000
        assert "dashboard_host" in data

    def test_from_dict(self):
        """Test that config can be created from dict."""
        data = {
            "dashboard": True,
            "dashboard_host": "localhost",
            "dashboard_port": 8000,
        }

        config = DashboardConfig(**data)

        assert config.dashboard is True
        assert config.dashboard_host == "localhost"
        assert config.dashboard_port == 8000


class TestDashboardConfigInAxolotlConfig:
    """Tests for dashboard config integration with AxolotlInputConfig."""

    def test_dashboard_fields_in_main_config(self):
        """Test that dashboard fields are available in main config."""
        from axolotl.utils.schemas.config import AxolotlInputConfig

        # Check that the fields exist
        assert "dashboard" in AxolotlInputConfig.model_fields
        assert "dashboard_host" in AxolotlInputConfig.model_fields
        assert "dashboard_port" in AxolotlInputConfig.model_fields
        assert "dashboard_max_history" in AxolotlInputConfig.model_fields

    def test_dashboard_config_defaults(self):
        """Test that dashboard config has correct defaults in main config."""
        from axolotl.utils.schemas.config import AxolotlInputConfig

        # Get default values
        dashboard_field = AxolotlInputConfig.model_fields["dashboard"]
        dashboard_host_field = AxolotlInputConfig.model_fields["dashboard_host"]
        dashboard_port_field = AxolotlInputConfig.model_fields["dashboard_port"]

        assert dashboard_field.default is False
        assert dashboard_host_field.default == "0.0.0.0"
        assert dashboard_port_field.default == 8080
