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
    assert config.WINDOWS == [10, 26, 50, 200]
    # Lean mma (user decision 2026-08-11): tol reduced to [0.0], persist reduced to [1]
    # (next-day break confirmation). The raw break signal is always emitted regardless.
    assert config.TOLS == [0.0]
    assert config.PERSISTS == [1]
    assert config.HORIZONS == [20, 45, 90]
    assert config.MIN_EVENTS == 5
    # Binning supervisionado da mma_dist: desligado por default (overfit), granularidade rasa.
    assert config.BIN_DIST is False
    assert config.DIST_BINS_MAX_LEAF == 3
    assert config.DIST_BIN_MIN_LEAF == 0.05
    # Painel multi-ticker pooled: 4 papéis líquidos da B3.
    assert config.MULTI_TICKER is True
    assert config.TICKERS == ["GGBR4", "VALE3", "PETR4", "ITUB4"]
