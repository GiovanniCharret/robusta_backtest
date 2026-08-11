"""Configuration module for the ML pipeline.

This module centralizes all tunable parameters for the technical indicator
model-building system. It exists to:
  1. Define a single source of truth for all hyperparameters and dataset
     choices (ticker, period, parameter grids).
  2. Allow reproducible runs without editing code — change only this file
     to retrain with different settings.
  3. Separate configuration (data and parameters) from logic (modeling,
     evaluation), making the pipeline logic agnostic to specific values.

Every constant here must be documented and must trace directly to either
the legacy ROBUSTA notebook's effective parameters or deliberate design
choices for the ML rebuild.
"""

# ============================================================================
# Data source and time window
# ============================================================================

# Primary ticker to analyze (B3 code without suffix; suffix added at download)
TICKER = "PETR4"

# Suffix applied to ticker when downloading from yfinance (B3 convention)
TICKER_SUFFIX = ".SA"

# Historical lookback period for price data (yfinance format: e.g., "10y", "5y")
PERIOD = "10y"

# ============================================================================
# Technical indicator parameter grids
# ============================================================================

# Moving average window lengths (days) for mma/mme indicators
# Common choices: 10 (short), 26 (medium-fast), 50 (medium), 200 (long)
WINDOWS = [10, 26, 50, 200]

# Tolerance band width for oscillator entry/exit (as fraction of price)
# 0.0: no band; 0.015, 0.03: tighter, more selective onsets
TOLS = [0.0, 0.015, 0.03]

# Number of days to persist the signal post-onset (one-shot: onset + N days)
# Values: 0 (onset only), 1-4 (extend signal), 5+ (prolonged regimes)
PERSISTS = [0, 1, 2, 3, 4]

# ============================================================================
# Prediction and evaluation parameters
# ============================================================================

# Prediction horizons (days ahead) for forward-return labels
# 20 days: ~1 month; 45: ~2 months; 90: ~3-4 months (trading calendar)
HORIZONS = [20, 45, 90]

# Lookback window (days) for computing slope/trend features
# 5 days is typical for short-term momentum in daily data
SLOPE_LAG = 5

# Minimum number of signal onsets required to fit a model (sanity check)
# Prevents overfitting on sparse events; 5 is conservative
MIN_EVENTS = 5

# ============================================================================
# Model training and selection parameters
# ============================================================================

# Fraction of data to reserve for holdout testing (0.2 = 20% test, 80% train)
TEST_FRAC = 0.2

# Maximum Variance Inflation Factor threshold for multicollinearity checks
# VIF > 10 indicates problematic redundancy; used for feature selection
VIF_THRESHOLD = 10.0

# Maximum absolute correlation between features to retain both (redundancy)
# Correlations above threshold trigger feature removal; 0.8 is standard
CORR_THRESHOLD = 0.8

# Whether to standardize (z-score) dummy variable features before modeling
# True: standardized (mean 0, std 1); False: raw 0/1 values
STANDARDIZE_DUMMIES = True

# ============================================================================
# Output and logging
# ============================================================================

# Directory for writing analysis results (xlsx summaries, plots, diagnostics)
# Relative to project root; created if missing
OUTPUT_DIR = "src/output"
