"""Test suite for robusta_ml.config module.

This test verifies that configuration constants are correctly defined
and match the expected parameter grids for the ML pipeline.
"""
from robusta_ml import config


def test_config_matches_legacy_grids():
    """Verify that config constants match expected values.

    This test ensures the configuration scaffold provides all required
    constants for the ML pipeline with correct default values.
    """
    assert config.TICKER == "GGBR4"
    assert config.HORIZONS == [20, 45, 90]
