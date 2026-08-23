# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A ground-up rebuild of **ROBUSTA**, a legacy financial backtesting system. The goal is an
**effective, interpretable predictive model of technical indicators** (e.g. `mma50`, `mme50` —
simple and exponential moving averages and similar financial indicators).

The legacy system has scientific testing gaps (*"furos científicos de testes"*). The rebuild's
mandate is to close them while keeping the model **as simple as possible**:

- Test very few variables, but test them extensively. Interpretability is a first-class goal.
- Evaluate **stepwise forward and backward** variable selection.
- Study **causal relationships** between variables — avoid heuristics, think structurally.
- Compare regression models to find which work best.

**nota do usuário** O sistema legado tem furos científicos de testes. Vamos cobrí-los e criar um
modelo preditivo as simple as possible, mas eficaz de indicadores técnicos.

### Two rebuilds — only the second is live

- **Rebuild #1 (indicator sweep) — ARCHIVED.** The `robusta` package (ten indicator plug-ins,
  `summary_ALL.xlsx`, `run_all`, Phases 1–4) now lives in **`scripts legados/src/robusta/`**. It is
  *reference only*: do not extend it, do not import it, and `python -m robusta.run_all` will fail
  (`ModuleNotFoundError`) because it is no longer on the path. Its planning docs are in
  `planning/finished.read_only/`. Its `indicators/mma.py` is the behavioral spec that
  `robusta_ml/features_mma.py` reproduces.
- **Rebuild #2 (ML model) — ACTIVE.** Package **`src/robusta_ml/`**, branch `feat/mma-ml`,
  **44 tests passing (offline)**. Entrypoint `python -m robusta_ml.run_mma_ml`.

**`planning/PLAN.md` is the source of truth — read its `## ✅ STATUS` section first.** It carries
the build history (Tasks 1–13, all done; the `- [ ]` checkboxes there are a historical record, not
a TODO list), the post-plan experiment table with verdicts, and the open backlog. Supporting docs:
`planning/ADVERSARIAL_REVIEW.md` (the critique that guides the rebuild) and
`planning/2026-08-10-mma-ml-design.md` (design doc).

## Documentation workflow (read this before doing anything)

All project documentation lives in `planning/`. The conventions are strict:

- **`planning/PLAN.md` is the single source of truth.** All decisions, phases, and progress
  tracking live here. Read it first, update it as work happens.
- **Never edit `planning/PROJECT_BUILDING.md`.** It is a human-owned checklist for deciding *what*
  to build (not a task list for the AI). Treat it as read-only reference.
- `planning/BEHAVIORAL_GUIDELINES.md` — behavioral rules that apply to all work here (see below).
- **`planning/REGRAS_DE_ESCRITA.md` — NO ABBREVIATIONS, ever, in prose.** Write every term out in
  full: "intervalo de confiança", never "IC"; "coeficiente de determinação", never a bare "R²";
  "fora da amostra", never "OOS". This applies to chat replies, planning docs, docstrings, code
  comments, console output and xlsx column descriptions. The user is learning, and unexplained
  acronyms stall the reading. The *only* exception is code identifiers and column names
  (`mma_dist_w50`, `ret_20d`, `VIF_THRESHOLD`), which are locked by another rule — but the prose
  explaining them must spell the concept out. That file carries the full glossary; when a term is
  missing from it, write it out in full **and add the row**.

## Behavioral guidelines (from planning/BEHAVIORAL_GUIDELINES.md)

These bias toward caution over speed; use judgment on trivial tasks.

- **Think before coding.** State assumptions explicitly; if uncertain, ask. If multiple
  interpretations exist, surface them — don't pick silently. If a simpler approach exists, say so.
- **Simplicity first.** Minimum code that solves the problem, nothing speculative. No abstractions
  for single-use code, no unrequested configurability. If 200 lines could be 50, rewrite.
- **Surgical changes.** Touch only what the task requires. Don't refactor working code or "improve"
  adjacent code. Match existing style. Mention unrelated dead code rather than deleting it. Every
  changed line should trace directly to the request.
- **Goal-driven execution.** Turn tasks into verifiable goals (e.g. "fix the bug" → "write a test
  that reproduces it, then make it pass"). State a brief numbered plan with a verify step each.
- **TDD.** Failing test → minimal implementation → green → commit. Tests are **offline by design**
  (synthetic fixtures); network lives only in `data.load_prices`, which is not unit-tested.

## Files and folders that are NOT inputs

- `scripts legados/` — the legacy ROBUSTA notebook
  (`Robust Decisor -v11.4.2-- Age of Triggers-Persistence.ipynb`, ~1666 LOC) plus the archived
  rebuild #1 package. **Specification reference**, never edit.
- `minhas_notas/` — personal notes (regression-model study notebooks, operational manual PDF,
  HTML effectiveness examples).
- `bug_fix/` — workspace for isolating bug reproductions (currently empty).
- `src/output/` — generated xlsx/png artifacts, gitignored.

## Code architecture (`src/robusta_ml/`)

One **linear pipeline of pure, offline-testable functions** plus a thin I/O entrypoint. Every
feature step *adds columns to the same OHLCV "df-fundação"* rather than passing new objects around,
so any trading day can be reviewed row-by-row (a deliberate carry-over from the legacy notebook).

Module roles (import as `from robusta_ml.<mod> import ...`):

1. **`data.py`** — the *only* module that touches the network. `load_prices(ticker, period)`
   (yfinance, relative window like `"10y"`) plus the pure, unit-tested `normalize_ohlcv`.
2. **`target.py`** — `add_forward_returns(df, horizons)` appends `ret_{h}d = Close[t+h]/Close[t]−1`.
   **Continuous returns only** — the legacy `y_{h}d` sign flag was deliberately dropped.
3. **`features_mma.py`** — `build_features(df, windows, tols, persists, slope_lag)` returns
   `(df_enriquecido, feats)`. Two helpers: `_add_continuous_columns` (`mma_dist_w{w}` = `Close/mma−1`,
   `mma_slope_w{w}` = `mma/mma.shift(slope_lag)−1`) and `_add_trigger_columns`
   (`mma_state_*`, `mma_signal_*`, `mma_persist_*_k{k}`, all Int8). `feats` **excludes** the
   intermediate value column `mma_w{w}` and OHLCV. The `signal` onset requires a *valid* reference
   on t−1, so no phantom warm-up onsets; `persist{k}` is one-shot, anchored on a genuine onset.
4. **`collinearity.py`** — three-stage pruning: `drop_near_constant` (no variance, or a 0/1 dummy
   with fewer than `min_events` ones), `correlation_report` (diagnostic pairs above threshold — not
   wired into the pipeline), and `prune_by_vif` (iteratively drops the highest-VIF column until all
   are under threshold; returns `(X, dropped, vif_table)`).
5. **`ml_model.py`** — `temporal_split(n, embargo, test_frac)` (train `[0, train_end)`, test
   `[test_start, n)`, the `embargo` rows between them discarded), `standardize` (train statistics
   applied to both sets; `dummy_cols` optionally exempted), `fit_ols` (statsmodels OLS with
   intercept), `evaluate` (train R² + **unclamped** test R², which may be negative — that is the
   honest number), and `directional_report` (sklearn `classification_report` on sign(pred) vs
   sign(actual); printed, not written to xlsx).
6. **`binning.py`** — the supervised-binning experiment: `fit_dist_bins` finds cut points for a
   `mma_dist` column with a shallow `DecisionTreeClassifier` on the **train** direction label,
   `apply_bins`/`transform_dist_bins` replace the continuous column with one-hot bins, `bin_labels`
   produces the human-readable single-column version for inspection. Gated by `config.BIN_DIST`.
7. **`viz.py`** — `surrogate_tree` (shallow `DecisionTreeRegressor` as a complementary non-linear
   lens over the same features) and `render_tree`, which always writes `.dot` and renders `.png` via
   the Graphviz binary when `dot` is on PATH, falling back to matplotlib otherwise.
8. **`mlp_compare.py`** — didactic experiment: OLS vs. a small neural net (`MLPRegressor`) over the
   *same* features, split and standardization, so only the model varies. Verdict: the net is **worse**
   out-of-sample (it memorizes train) — the problem was never model capacity, it is absence of signal.
9. **`sweep_windows.py`** — sweeps windows `[3..200]` **one at a time** (adjacent windows correlate
   ~0.99, so they cannot share a model — VIF would collapse them), measuring OLS and tree per window.
   Verdict: no window escapes R²≈0; the best window jumps 163→27→26 across horizons, i.e. noise.
10. **`extremos.py`** — the **tail** study, which produced finding L (see `PLAN.md`). Replaces R² with
    *mean forward return per bucket*: `add_dist_zscore` (dist ÷ rolling std — the operational
    definition of "too far"), `quantis_do_treino`/`atribui_faixa` (deciles with **train-only** cut
    points), `conta_episodios` (contiguous days count as **one** episode — the honest `n`) and
    `ic_bootstrap_blocos` (block bootstrap CI that returns **NaN when degenerate**, i.e. absence of an
    interval rather than a tight one). Uses `EXTREMOS_PERIOD="max"`, deliberately separate from the
    global `PERIOD` so the OLS pipeline is not silently altered.
11. **`run_mma_ml.py`** — the orchestration. `run_pipeline` (single ticker) and `run_pipeline_multi`
   (pooled panel) are **pure**: no network, no disk, so tests drive them with synthetic prices.
   `main()` is the I/O shell (download, xlsx, console, trees). `_write_report` is shared by both
   modes and emits sheets `coefs_{h}d` + `resumo` + `dicionário` (the last documents every `resumo`
   column, per project convention — `RESUMO_DICIONARIO` is that legend).

### The leak discipline (the point of the whole rebuild — do not break it)

Every anti-look-ahead rule is deliberate; a change that violates one invalidates the results:

- **Embargo = h.** `temporal_split(n, embargo=h)` throws away the `h` rows between train and test,
  because `ret_{h}d` at the end of train overlaps the start of test.
- **Feature pruning fits on train only.** `drop_near_constant` and `prune_by_vif` see `X_train`;
  the surviving `kept` column list is then *applied* to test.
- **Standardization uses train statistics only** for both sets.
- **Binning cut points come from train only** (target = train direction), then applied to both.
- **Pooling splits per ticker first, then stacks.** In `run_pipeline_multi`, each ticker gets its own
  train/test split with its own embargo, and only the train slices are concatenated — no ticker's
  future reaches any other ticker's training rows. This is valid because `dist`/`slope` are
  scale-free ratios and the triggers are 0/1, so rows are comparable across assets.
- **`dropna()` before splitting** removes the moving-average warm-up head and the last `h` rows
  (unknown forward return). `.astype(float)` after it is required: the Int8-nullable trigger dummies
  mixed with float64 columns would give dtype `object` and break statsmodels.

### Two run modes (`config.MULTI_TICKER`)

| | `False` (single ticker) | `True` (current — pooled panel) |
|---|---|---|
| data | `config.TICKER` | `config.TICKERS`, one model over stacked rows |
| feature dump | `mma_features_{TICKER}.xlsx` | `mma_features_{t}.xlsx` per ticker |
| report | `mma_ml_report[_binned_dist].xlsx` | `mma_ml_report_pooled_{n}tickers.xlsx` |
| surrogate trees | `tree_{TICKER}_{h}d.png/.dot` | not rendered |
| bin inspection | `mma_dist_bins_{TICKER}.xlsx` when `BIN_DIST` | not written |

Note the pooled report name does **not** encode `BIN_DIST`, so a binned pooled run overwrites the
continuous one — rename manually if comparing.

### Configuration

**All tunable knobs live in `src/robusta_ml/config.py`** — it is the source of truth; verify values
there rather than trusting any listing (including this file). Nothing is hardcoded in
`run_mma_ml.py`; `main()` passes every parameter down from `config`.

Decisions already made and empirically settled (see `planning/PLAN.md` §STATUS — **do not silently
re-litigate these**):

- `TOLS = [0.0]` and `PERSISTS = [1]` — the "lean mma". Tolerance bands and persistence levels 2–4
  added no consistency; the continuous `dist` already encodes "how far above" the average.
- `BIN_DIST = False` — supervised binning overfits (train R² up, test R² down).
- Bearish `signal_down`/`persist_down` dummies were implemented, tested, and **reverted**
  (commit `3fae6cf`) — they did not help.
- **Central honest result:** the pooled panel moves test R² from clearly negative to ≈0. The model
  stopped being *worse* than predicting the mean, but `mma` alone creates **no edge**. Directional
  accuracy of ~0.6–0.68 is a base-rate mirage (these blue chips mostly rose) — read the printed
  per-class precision/recall, not the accuracy.
- **⚠️ That verdict is about the LINEAR conditional mean over ALL days — and only that.** Finding L
  (`extremos.py`, GGBR4, 26 years) shows that **conditioning on the tails** there *is* signal: an
  out-of-sample monotonic gradient (+5.5% at the most-negative decile → −1.9% at the most-positive),
  16 independent episodes, CIs excluding zero. R² measures variance explained across the whole
  sample, so an effect living in 10% of days barely moves it. Do not read "mma does not predict the
  mean return" as "mma says nothing" — the second claim is now **refuted**. See `PLAN.md` §Achado L,
  including its three caveats (short window carries the evidence, not w90/w200; recent-era
  dependence; possibly a risk premium rather than an anomaly).

## Python environment

The project uses [`uv`](https://docs.astral.sh/uv/). On Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # install uv (once)
.venv\Scripts\activate                # activate the venv
uv pip install <package>              # add a dependency
uv pip freeze > requirements.txt      # then freeze
```

Stack: pandas, numpy, statsmodels (OLS + VIF), scikit-learn (trees, `classification_report`),
yfinance (network, isolated), openpyxl (xlsx), matplotlib/graphviz (tree rendering).

## Commands

`pyproject.toml` sets `pythonpath = ["src"]` and `testpaths = ["tests"]`, so pytest needs no flags.

```powershell
uv run pytest                          # full suite (44 tests, offline — synthetic fixtures)
uv run pytest tests/test_run_mma_ml.py # one file
uv run pytest -k persist               # tests matching an expression
uv run pytest tests/test_ml_model.py::test_standardize_uses_train_stats_only -v   # one test

# Real pipeline: downloads prices, builds mma features, fits OLS per horizon, writes src/output/*.xlsx.
# `-m` needs src on PYTHONPATH (pytest's pythonpath setting does not apply); run from the project root:
$env:PYTHONPATH="src"; uv run python -m robusta_ml.run_mma_ml
```

Tests mirror modules one-to-one (`tests/test_<module>.py`); add a test file alongside any new module.

## Project rules

- **Não faça alterações** em `planning/PROJECT_BUILDING.md`. Todas as decisões vivem em `planning/PLAN.md`.
- Toda a documentação estará em `planning/` e o key document is PLAN.md.
- Toda função com docstring explicando, nesta ordem: por que a função existe (o problema que ela
  resolve / o motivo de ser função separada); a lógica do input ao output, em fases numeradas
  (Entrada → Fase 1 → Fase 2 → … → Saída), descrevendo o que cada bloco transforma. Além disso,
  **toda linha de código comentada** — inclusive as que parecem óbvias.
- Docstrings, inline comments, console output, and xlsx column names are in **Portuguese**; keep
  writing them in Portuguese. Identifiers and column keys stay as-is (`mma_dist_w50`, `ret_20d`).
- Column-name convention is locked and used across every module: value (not a feature) `mma_w{w}`;
  features `mma_state_w{w}_t{tol}`, `mma_signal_w{w}_t{tol}`, `mma_persist_w{w}_t{tol}_k{k}` (Int8),
  `mma_dist_w{w}`, `mma_slope_w{w}` (float); target `ret_{h}d` (float).
- Work on a branch, never on `main` (current: `feat/mma-ml`).
