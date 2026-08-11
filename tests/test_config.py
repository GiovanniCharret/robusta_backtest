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
    assert config.TICKER == "PETR4"
    assert config.WINDOWS == [10, 26, 50, 200]
    assert config.TOLS == [0.0, 0.015, 0.03]
    assert config.PERSISTS == [0, 1, 2, 3, 4]
    assert config.HORIZONS == [20, 45, 90]
    assert config.MIN_EVENTS == 5
