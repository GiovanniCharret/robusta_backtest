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
TICKER = "GGBR4"

# Multi-ticker POOLED panel: fit one model on all tickers' rows stacked together.
# Split is done PER ticker (train = each one's old 80%, test = recent 20%, embargo=h)
# then pooled, so no future of any ticker leaks into training. dist/slope are scale-free
# ratios, so cross-ticker pooling is meaningful.
MULTI_TICKER = True

# Tickers pooled when MULTI_TICKER is True (B3 codes without suffix)
TICKERS = ["GGBR4", "VALE3", "PETR4", "ITUB4"]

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

# Tolerance band width for the mma break (as fraction of price)
# Reduced to [0.0] by user decision (2026-08-11): tol bands added no consistency —
# the continuous `dist` feature (Close/mma - 1) already encodes "how far above" the
# average, making discrete tol thresholds redundant. Do not re-add tol variants.
TOLS = [0.0]

# Persistence levels (k) to emit as one-shot dummies after a genuine onset.
# Reduced to [1] by user decision (2026-08-11): only the next-day break confirmation
# (onset held one more day) is kept as legitimate; persist 2-4 added no consistency.
# The raw break (`signal`, = persist 0) is always emitted regardless of this list.
PERSISTS = [1]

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
# Supervised binning of mma_dist (experiment)
# ============================================================================

# Replace each continuous mma_dist_w{W} with one-hot bins whose cut points are
# found by a shallow DecisionTreeClassifier (target = direction), fit on TRAIN
# only. Toggle to compare binned vs continuous dist. See src/robusta_ml/binning.py.
# Default False: the experiment showed it overfits (worse OOS). Flip to True to revisit.
BIN_DIST = False

# Max leaf nodes of the per-dist classifier → at most (max_leaf-1) cuts / max_leaf bins
DIST_BINS_MAX_LEAF = 3

# Minimum fraction of TRAIN samples per leaf (guards against tiny, overfit bins)
DIST_BIN_MIN_LEAF = 0.05

# ============================================================================
# Output and logging
# ============================================================================

# Directory for writing analysis results (xlsx summaries, plots, diagnostics)
# Relative to project root; created if missing
OUTPUT_DIR = "src/output"
