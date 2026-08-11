# Modelo ML #1 (mma → retorno, PETR4) — Plano de Implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Construir, em `src/robusta_ml/`, um modelo OLS interpretável que relaciona os gatilhos da `mma` (como o legado os constrói — com tolerância e persistência) ao retorno futuro contínuo de PETR4, com poda de colinearidade e validação temporal honesta.

**Architecture:** Pipeline linear de funções puras e testáveis (offline) + um entrypoint fino de I/O. Por horizonte (20/45/90d): split temporal com embargo → poda de features quase-constantes → correlação/VIF → padronização (stats do treino) → OLS statsmodels → relatório com R² treino vs teste.

**Tech Stack:** Python (uv), pandas, numpy, statsmodels (OLS + VIF), yfinance (rede, isolada), openpyxl (relatório xlsx).

**Design de referência:** `planning/2026-08-10-mma-ml-design.md` (+ `.html`). **Crítica que guia tudo:** `planning/ADVERSARIAL_REVIEW.md`. **mma legado (referência):** `scripts legados/src/robusta/indicators/mma.py`.

## Global Constraints

- **Branch primeiro.** Não trabalhar na `main`. Criar `git checkout -b feat/mma-ml` antes da Task 1.
- **Pacote novo:** todo código em `src/robusta_ml/`. Imports são `from robusta_ml.<mod> import ...`. **Nunca** editar `scripts legados/` (referência apenas).
- **Docstrings/comentários (CLAUDE.md):** toda função com docstring "por quê + fases numeradas (Entrada → Fase 1 → … → Saída)"; **toda linha comentada**. O código nas tasks abaixo mostra a lógica essencial; ao implementar, adicione a documentação completa exigida.
- **TDD sempre:** teste falha primeiro, implementação mínima, teste passa, commit. Testes **offline** (sem rede — `data.py` não é unit-testado).
- **pyproject.toml** já tem `pythonpath=["src"]` e `testpaths=["tests"]` — não mexer. `uv run pytest` roda sem flags.
- **Grades da mma (idênticas ao legado):** `window ∈ {10,26,50,200}`, `tol ∈ {0.0,0.015,0.03}`, `persist ∈ {0,1,2,3,4}`. **Horizontes:** `{20,45,90}`. `MIN_EVENTS=5`, `SLOPE_LAG=5`, `TEST_FRAC=0.2`, `VIF_THRESHOLD=10.0`, `CORR_THRESHOLD=0.8`, `STANDARDIZE_DUMMIES=True`.
- **Convenção de nomes de coluna (travada, usada por todas as tasks):**
  - valor (intermediário, NÃO é feature): `mma_w{w}`
  - `mma_state_w{w}_t{tol}` · `mma_signal_w{w}_t{tol}` · `mma_persist_w{w}_t{tol}_k{k}` (Int8)
  - `mma_dist_w{w}` · `mma_slope_w{w}` (float)
  - alvo: `ret_{h}d` (float)

---

### Task 1: Scaffold do pacote + `config`

**Files:**
- Create: `src/robusta_ml/__init__.py` (vazio)
- Create: `src/robusta_ml/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: módulo `config` com constantes `TICKER, TICKER_SUFFIX, PERIOD, WINDOWS, TOLS, PERSISTS, HORIZONS, SLOPE_LAG, MIN_EVENTS, TEST_FRAC, VIF_THRESHOLD, CORR_THRESHOLD, STANDARDIZE_DUMMIES, OUTPUT_DIR`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
from robusta_ml import config

def test_config_matches_legacy_grids():
    assert config.TICKER == "PETR4"
    assert config.WINDOWS == [10, 26, 50, 200]
    assert config.TOLS == [0.0, 0.015, 0.03]
    assert config.PERSISTS == [0, 1, 2, 3, 4]
    assert config.HORIZONS == [20, 45, 90]
    assert config.MIN_EVENTS == 5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL (`ModuleNotFoundError: robusta_ml`)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/config.py
TICKER = "PETR4"
TICKER_SUFFIX = ".SA"
PERIOD = "10y"
WINDOWS = [10, 26, 50, 200]
TOLS = [0.0, 0.015, 0.03]
PERSISTS = [0, 1, 2, 3, 4]
HORIZONS = [20, 45, 90]
SLOPE_LAG = 5
MIN_EVENTS = 5
TEST_FRAC = 0.2
VIF_THRESHOLD = 10.0
CORR_THRESHOLD = 0.8
STANDARDIZE_DUMMIES = True
OUTPUT_DIR = "src/output"
```
Also create empty `src/robusta_ml/__init__.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/__init__.py src/robusta_ml/config.py tests/test_config.py
git commit -m "feat(ml): scaffold robusta_ml package + config grids"
```

---

### Task 2: `target.add_forward_returns`

**Files:**
- Create: `src/robusta_ml/target.py`
- Test: `tests/test_target.py`

**Interfaces:**
- Produces: `add_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame` — acrescenta `ret_{h}d = Close[t+h]/Close[t] − 1`; últimas `h` linhas `NaN`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_target.py
import numpy as np, pandas as pd
from robusta_ml.target import add_forward_returns

def test_forward_return_and_nan_tail():
    df = pd.DataFrame({"Close": [10.0, 11.0, 12.0, 13.0]})
    out = add_forward_returns(df, horizons=[2])
    assert np.isclose(out["ret_2d"].iloc[0], 12/10 - 1)
    assert np.isclose(out["ret_2d"].iloc[1], 13/11 - 1)
    assert out["ret_2d"].iloc[2:].isna().all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_target.py -v`
Expected: FAIL (`ModuleNotFoundError` / function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/target.py
import pandas as pd

def add_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    for h in horizons:
        df[f"ret_{h}d"] = df["Close"].shift(-h) / df["Close"] - 1.0
    return df
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_target.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/target.py tests/test_target.py
git commit -m "feat(ml): forward continuous returns (ret_{h}d), no y flags"
```

---

### Task 3: Features — gatilhos legados por (window × tol)

**Files:**
- Create: `src/robusta_ml/features_mma.py`
- Test: `tests/test_features_mma.py`

**Interfaces:**
- Produces: `_add_trigger_columns(df, window: int, tol: float, persists: list[int]) -> pd.DataFrame` — acrescenta `mma_w{w}` (valor), `mma_state_w{w}_t{tol}`, `mma_signal_w{w}_t{tol}`, e `mma_persist_w{w}_t{tol}_k{k}` para cada k>0 em `persists`. Lógica *leakage-safe* portada do `mma.py` legado.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_features_mma.py
import pandas as pd
from robusta_ml.features_mma import _add_trigger_columns

def test_state_signal_respect_tol_and_no_warmup_phantom():
    # window=2, tol=0: above só em t2 (20>15), cruzamento genuíno em t2.
    df = pd.DataFrame({"Close": [10.0, 10.0, 20.0, 20.0, 10.0]})
    out = _add_trigger_columns(df, window=2, tol=0.0, persists=[0])
    assert out["mma_state_w2_t0.0"].tolist() == [0, 0, 1, 0, 0]
    assert out["mma_signal_w2_t0.0"].tolist() == [0, 0, 1, 0, 0]

def test_persist_fires_on_kth_day_after_onset():
    # window=2: above em t2,t3,t4 (sequência); onset em t2.
    df = pd.DataFrame({"Close": [10.0, 10.0, 20.0, 30.0, 40.0, 10.0]})
    out = _add_trigger_columns(df, window=2, tol=0.0, persists=[1, 2])
    assert out["mma_persist_w2_t0.0_k1"].tolist() == [0, 0, 0, 1, 0, 0]
    assert out["mma_persist_w2_t0.0_k2"].tolist() == [0, 0, 0, 0, 1, 0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_features_mma.py -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/features_mma.py
import pandas as pd

def _add_trigger_columns(df: pd.DataFrame, window: int, tol: float, persists: list[int]) -> pd.DataFrame:
    vcol = f"mma_w{window}"
    df[vcol] = df["Close"].rolling(window).mean()
    above = df["Close"] > df[vcol] * (1 + tol)
    df[f"mma_state_w{window}_t{tol}"] = above.astype("Int8")
    cross = above & ~above.shift(1, fill_value=False) & df[vcol].notna().shift(1, fill_value=False)
    df[f"mma_signal_w{window}_t{tol}"] = cross.astype("Int8")
    streak = above.groupby((above != above.shift()).cumsum()).cumcount() + 1
    for k in persists:
        if k <= 0:
            continue
        fires = above & (streak == k + 1) & cross.shift(k, fill_value=False)
        df[f"mma_persist_w{window}_t{tol}_k{k}"] = fires.astype("Int8")
    return df
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_features_mma.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/features_mma.py tests/test_features_mma.py
git commit -m "feat(ml): mma legacy trigger columns (state/signal/persist) per window×tol"
```

---

### Task 4: Features — contínuas (`dist`, `slope`) por janela

**Files:**
- Modify: `src/robusta_ml/features_mma.py`
- Test: `tests/test_features_mma.py`

**Interfaces:**
- Produces: `_add_continuous_columns(df, window: int, slope_lag: int) -> pd.DataFrame` — acrescenta `mma_dist_w{w}` = `Close/mma_w{w} − 1` e `mma_slope_w{w}` = `mma_w{w}/mma_w{w}.shift(slope_lag) − 1`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_features_mma.py  (append)
import numpy as np
from robusta_ml.features_mma import _add_continuous_columns

def test_dist_and_slope():
    df = pd.DataFrame({"Close": [10.0, 10.0, 20.0]})
    out = _add_continuous_columns(df, window=2, slope_lag=1)
    # mma_w2 = [nan, 10, 15]; dist = Close/mma - 1
    assert np.isnan(out["mma_dist_w2"].iloc[0])
    assert np.isclose(out["mma_dist_w2"].iloc[2], 20/15 - 1)
    # slope(lag1) = mma/mma.shift(1) - 1 = [nan, nan, 15/10 - 1]
    assert np.isclose(out["mma_slope_w2"].iloc[2], 15/10 - 1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_features_mma.py::test_dist_and_slope -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/features_mma.py  (append)
def _add_continuous_columns(df: pd.DataFrame, window: int, slope_lag: int) -> pd.DataFrame:
    vcol = f"mma_w{window}"
    if vcol not in df:
        df[vcol] = df["Close"].rolling(window).mean()
    df[f"mma_dist_w{window}"] = df["Close"] / df[vcol] - 1.0
    df[f"mma_slope_w{window}"] = df[vcol] / df[vcol].shift(slope_lag) - 1.0
    return df
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_features_mma.py -v`
Expected: PASS (todos)

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/features_mma.py tests/test_features_mma.py
git commit -m "feat(ml): continuous mma features dist/slope per window"
```

---

### Task 5: `build_features` (assembler + nomes das features)

**Files:**
- Modify: `src/robusta_ml/features_mma.py`
- Test: `tests/test_features_mma.py`

**Interfaces:**
- Consumes: `_add_trigger_columns`, `_add_continuous_columns`.
- Produces: `build_features(df, windows: list[int], tols: list[float], persists: list[int], slope_lag: int = 5) -> tuple[pd.DataFrame, list[str]]` — devolve o df enriquecido e a lista de colunas de feature (state/signal/persist/dist/slope; **exclui** `mma_w{w}` valor e OHLCV).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_features_mma.py  (append)
from robusta_ml.features_mma import build_features

def test_build_features_names_and_count():
    df = pd.DataFrame({"Close": [10.0, 11, 12, 13, 14, 13, 12, 11, 12, 13]})
    out, feats = build_features(df, windows=[2, 3], tols=[0.0, 0.02], persists=[0, 1, 2], slope_lag=1)
    # por (window×tol): state + signal + persist{1,2} = 4; ×2 janelas ×2 tols = 16 dummies
    # + contínuas dist/slope por janela = 4  → 20 features
    assert len(feats) == 20
    assert "mma_state_w2_t0.0" in feats
    assert "mma_persist_w3_t0.02_k2" in feats
    assert "mma_dist_w2" in feats and "mma_slope_w3" in feats
    # valor e Close NÃO são features
    assert "mma_w2" not in feats and "Close" not in feats
    # todas as colunas de feature existem no df
    assert all(c in out.columns for c in feats)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_features_mma.py::test_build_features_names_and_count -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/features_mma.py  (append)
def build_features(df, windows, tols, persists, slope_lag=5):
    feats = []
    for w in windows:
        _add_continuous_columns(df, window=w, slope_lag=slope_lag)
        feats += [f"mma_dist_w{w}", f"mma_slope_w{w}"]
        for tol in tols:
            _add_trigger_columns(df, window=w, tol=tol, persists=persists)
            feats.append(f"mma_state_w{w}_t{tol}")
            feats.append(f"mma_signal_w{w}_t{tol}")
            for k in persists:
                if k > 0:
                    feats.append(f"mma_persist_w{w}_t{tol}_k{k}")
    return df, feats
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_features_mma.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/features_mma.py tests/test_features_mma.py
git commit -m "feat(ml): build_features assembler over window×tol×persist + continuous"
```

---

### Task 6: `collinearity.drop_near_constant`

**Files:**
- Create: `src/robusta_ml/collinearity.py`
- Test: `tests/test_collinearity.py`

**Interfaces:**
- Produces: `drop_near_constant(X: pd.DataFrame, min_events: int = 5) -> tuple[pd.DataFrame, list[str]]` — remove colunas constantes e dummies binárias com menos de `min_events` uns. Devolve `(X_reduzido, dropadas)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_collinearity.py
import numpy as np, pandas as pd
from robusta_ml.collinearity import drop_near_constant

def test_drop_near_constant():
    X = pd.DataFrame({
        "dummy_raro": [0, 0, 0, 1, 0, 1, 0, 0, 0, 0],   # 2 uns < 5 → dropa
        "dummy_ok":   [0, 1, 1, 1, 1, 1, 1, 0, 0, 0],   # 6 uns → mantém
        "constante":  [3, 3, 3, 3, 3, 3, 3, 3, 3, 3],   # variância 0 → dropa
        "continua":   np.arange(10.0),                   # mantém
    })
    Xr, dropped = drop_near_constant(X, min_events=5)
    assert set(dropped) == {"dummy_raro", "constante"}
    assert list(Xr.columns) == ["dummy_ok", "continua"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_collinearity.py -v`
Expected: FAIL (module/function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/collinearity.py
import pandas as pd

def drop_near_constant(X: pd.DataFrame, min_events: int = 5):
    keep, dropped = [], []
    for c in X.columns:
        col = X[c]
        if col.nunique(dropna=True) < 2:                 # constante
            dropped.append(c); continue
        vals = set(pd.unique(col.dropna()))
        is_dummy = vals <= {0, 1}
        if is_dummy and float(col.sum()) < min_events:    # dummy rara
            dropped.append(c); continue
        keep.append(c)
    return X[keep], dropped
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_collinearity.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/collinearity.py tests/test_collinearity.py
git commit -m "feat(ml): drop_near_constant guard (min_events) before VIF"
```

---

### Task 7: `collinearity.correlation_report`

**Files:**
- Modify: `src/robusta_ml/collinearity.py`
- Test: `tests/test_collinearity.py`

**Interfaces:**
- Produces: `correlation_report(X: pd.DataFrame, threshold: float = 0.8) -> list[tuple[str, str, float]]` — pares `(col_a, col_b, r)` com `|r| > threshold` (diagnóstico).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_collinearity.py  (append)
from robusta_ml.collinearity import correlation_report

def test_correlation_report_flags_duplicate():
    base = np.arange(20.0)
    X = pd.DataFrame({"a": base, "b": base * 2 + 1, "c": (base % 3)})  # a,b perfeitamente correlacionadas
    pairs = correlation_report(X, threshold=0.8)
    flagged = {tuple(sorted((p[0], p[1]))) for p in pairs}
    assert ("a", "b") in flagged
    assert all(abs(r) > 0.8 for _, _, r in pairs)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_collinearity.py::test_correlation_report_flags_duplicate -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/collinearity.py  (append)
def correlation_report(X: pd.DataFrame, threshold: float = 0.8):
    corr = X.corr()
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if pd.notna(r) and abs(r) > threshold:
                pairs.append((cols[i], cols[j], float(r)))
    return pairs
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_collinearity.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/collinearity.py tests/test_collinearity.py
git commit -m "feat(ml): correlation_report (|r|>threshold pairs)"
```

---

### Task 8: `collinearity.prune_by_vif`

**Files:**
- Modify: `src/robusta_ml/collinearity.py`
- Test: `tests/test_collinearity.py`

**Interfaces:**
- Produces: `prune_by_vif(X: pd.DataFrame, vif_threshold: float = 10.0) -> tuple[pd.DataFrame, list[tuple[str, float]], pd.DataFrame]` — remove iterativamente a feature de maior VIF enquanto houver VIF > threshold. Devolve `(X_reduzido, dropadas[(col, vif)], vif_table[feature, vif])`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_collinearity.py  (append)
from robusta_ml.collinearity import prune_by_vif

def test_prune_by_vif_removes_redundant():
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=200)
    X = pd.DataFrame({
        "x1": x1,
        "x1_dup": x1 + rng.normal(scale=1e-3, size=200),  # quase idêntica a x1
        "x3": rng.normal(size=200),                        # independente
    })
    Xr, dropped, vif_table = prune_by_vif(X, vif_threshold=10.0)
    dropped_cols = {c for c, _ in dropped}
    assert dropped_cols & {"x1", "x1_dup"}          # uma das colineares saiu
    assert "x3" in Xr.columns                        # a independente ficou
    assert (vif_table["vif"] <= 10.0 + 1e-6).all()   # nada acima do limiar sobra
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_collinearity.py::test_prune_by_vif_removes_redundant -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/collinearity.py  (append)
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor

def _vifs(X: pd.DataFrame) -> list[float]:
    arr = X.values.astype(float)
    return [variance_inflation_factor(arr, i) for i in range(arr.shape[1])]

def prune_by_vif(X: pd.DataFrame, vif_threshold: float = 10.0):
    X = X.copy()
    dropped = []
    while X.shape[1] > 1:
        vifs = _vifs(X)
        max_i = int(np.argmax(vifs))
        if vifs[max_i] <= vif_threshold:
            break
        dropped.append((X.columns[max_i], float(vifs[max_i])))
        X = X.drop(columns=X.columns[max_i])
    final = _vifs(X) if X.shape[1] >= 1 else []
    vif_table = pd.DataFrame({"feature": list(X.columns), "vif": final})
    return X, dropped, vif_table
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_collinearity.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/collinearity.py tests/test_collinearity.py
git commit -m "feat(ml): iterative VIF pruning (drop highest VIF>threshold)"
```

---

### Task 9: `ml_model.temporal_split`

**Files:**
- Create: `src/robusta_ml/ml_model.py`
- Test: `tests/test_ml_model.py`

**Interfaces:**
- Produces: `temporal_split(n: int, embargo: int, test_frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]` — índices posicionais: treino = `[0, n − n_test − embargo)`, teste = `[n − n_test, n)`. Sem sobreposição; embargo = `h` linhas descartadas na fronteira.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ml_model.py
import numpy as np
from robusta_ml.ml_model import temporal_split

def test_temporal_split_embargo_and_no_overlap():
    train, test = temporal_split(n=100, embargo=20, test_frac=0.2)
    assert train.tolist() == list(range(0, 60))     # 80 - 20
    assert test.tolist() == list(range(80, 100))     # últimos 20
    assert set(train).isdisjoint(set(test))          # sem sobreposição
    # a fronteira [60,80) é o embargo (descartada)
    assert 70 not in train and 70 not in test
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ml_model.py -v`
Expected: FAIL (module/function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/ml_model.py
import numpy as np

def temporal_split(n: int, embargo: int, test_frac: float = 0.2):
    n_test = int(round(n * test_frac))
    test_start = n - n_test
    train_end = max(0, test_start - embargo)
    return np.arange(0, train_end), np.arange(test_start, n)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ml_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/ml_model.py tests/test_ml_model.py
git commit -m "feat(ml): temporal_split with embargo (anti look-ahead)"
```

---

### Task 10: `ml_model.standardize`

**Files:**
- Modify: `src/robusta_ml/ml_model.py`
- Test: `tests/test_ml_model.py`

**Interfaces:**
- Produces: `standardize(X_train, X_test, dummy_cols=None, standardize_dummies=True) -> tuple[pd.DataFrame, pd.DataFrame]` — z-score usando **média/desvio do treino** (ddof=0), aplicado a ambos. Se `standardize_dummies=False`, as colunas em `dummy_cols` ficam cruas. Desvio 0 vira 1 (evita divisão por zero).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ml_model.py  (append)
import pandas as pd
from robusta_ml.ml_model import standardize

def test_standardize_uses_train_stats_only():
    X_train = pd.DataFrame({"a": [0.0, 2.0, 4.0, 6.0]})   # média 3, desvio(ddof=0)=~2.236
    X_test = pd.DataFrame({"a": [3.0, 3.0]})               # = média do treino → vira 0
    Xtr, Xte = standardize(X_train, X_test)
    assert abs(Xtr["a"].mean()) < 1e-9                     # treino centrado em 0
    assert (Xte["a"].abs() < 1e-9).all()                   # teste padronizado c/ stats do treino
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ml_model.py::test_standardize_uses_train_stats_only -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/ml_model.py  (append)
def standardize(X_train, X_test, dummy_cols=None, standardize_dummies=True):
    mean = X_train.mean()
    std = X_train.std(ddof=0).replace(0, 1.0)
    if not standardize_dummies and dummy_cols:
        for c in dummy_cols:
            mean[c] = 0.0
            std[c] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ml_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/ml_model.py tests/test_ml_model.py
git commit -m "feat(ml): standardize with train-only stats (no leakage)"
```

---

### Task 11: `ml_model.fit_ols` + `evaluate`

**Files:**
- Modify: `src/robusta_ml/ml_model.py`
- Test: `tests/test_ml_model.py`

**Interfaces:**
- Consumes: nada de tasks anteriores (recebe X/y prontos).
- Produces:
  - `fit_ols(X_train_std: pd.DataFrame, y_train: pd.Series)` → resultado do `statsmodels` OLS (com constante).
  - `evaluate(res, X_train_std, y_train, X_test_std, y_test) -> dict` → `{r2_train, r2_test, n_train, n_test}` (R² de teste é *out-of-sample*, pode ser negativo — honesto).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ml_model.py  (append)
import numpy as np
from robusta_ml.ml_model import fit_ols, evaluate

def test_fit_ols_recovers_planted_relationship():
    rng = np.random.default_rng(1)
    x = rng.normal(size=400)
    y = 2.0 * x + rng.normal(scale=0.01, size=400)
    X = pd.DataFrame({"x": x})
    Xtr, ytr = X.iloc[:300], pd.Series(y[:300])
    Xte, yte = X.iloc[300:], pd.Series(y[300:])
    res = fit_ols(Xtr, ytr)
    assert abs(res.params["x"] - 2.0) < 0.05          # coef recuperado
    m = evaluate(res, Xtr, ytr, Xte, yte)
    assert m["r2_test"] > 0.9 and m["n_test"] == 100
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ml_model.py::test_fit_ols_recovers_planted_relationship -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/ml_model.py  (append)
import statsmodels.api as sm

def fit_ols(X_train_std, y_train):
    X = sm.add_constant(X_train_std, has_constant="add")
    return sm.OLS(y_train.astype(float), X).fit()

def evaluate(res, X_train_std, y_train, X_test_std, y_test):
    Xte = sm.add_constant(X_test_std, has_constant="add")
    pred = res.predict(Xte)
    ss_res = float(((y_test.values - pred.values) ** 2).sum())
    ss_tot = float(((y_test.values - y_test.values.mean()) ** 2).sum())
    r2_test = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "r2_train": float(res.rsquared),
        "r2_test": r2_test,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ml_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/ml_model.py tests/test_ml_model.py
git commit -m "feat(ml): fit_ols + out-of-sample evaluate (R² train vs test)"
```

---

### Task 12: `data.load_prices` (+ helper puro `normalize_ohlcv`)

**Files:**
- Create: `src/robusta_ml/data.py`
- Test: `tests/test_data.py` (só o helper puro; `load_prices` toca a rede e NÃO é unit-testado)

**Interfaces:**
- Produces:
  - `normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame` — ordena por índice ascendente e devolve colunas `Open, High, Low, Close, Volume` (puro).
  - `load_prices(ticker: str, period: str) -> pd.DataFrame` — baixa via yfinance e chama `normalize_ohlcv` (único ponto de rede).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_data.py
import pandas as pd
from robusta_ml.data import normalize_ohlcv

def test_normalize_orders_and_selects_ohlcv():
    idx = pd.to_datetime(["2020-01-03", "2020-01-01", "2020-01-02"])
    df = pd.DataFrame({
        "Open": [3, 1, 2], "High": [3, 1, 2], "Low": [3, 1, 2],
        "Close": [3, 1, 2], "Volume": [3, 1, 2], "Extra": [9, 9, 9],
    }, index=idx)
    out = normalize_ohlcv(df)
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert out.index.is_monotonic_increasing
    assert out["Close"].tolist() == [1, 2, 3]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_data.py -v`
Expected: FAIL (module/function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/data.py
import pandas as pd
import yfinance as yf

_OHLCV = ["Open", "High", "Low", "Close", "Volume"]

def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_index()
    return out[_OHLCV].copy()

def load_prices(ticker: str, period: str) -> pd.DataFrame:
    raw = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return normalize_ohlcv(raw)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_data.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/data.py tests/test_data.py
git commit -m "feat(ml): load_prices (yfinance) + pure normalize_ohlcv"
```

---

### Task 13: `run_mma_ml` — pipeline + entrypoint + relatório

**Files:**
- Create: `src/robusta_ml/run_mma_ml.py`
- Test: `tests/test_run_mma_ml.py` (testa `run_pipeline` com preços sintéticos, offline)

**Interfaces:**
- Consumes: `target.add_forward_returns`, `features_mma.build_features`, `collinearity.drop_near_constant`/`prune_by_vif`, `ml_model.temporal_split`/`standardize`/`fit_ols`/`evaluate`, `config`.
- Produces:
  - `run_pipeline(prices, windows, tols, persists, horizons, slope_lag, min_events, test_frac, vif_threshold, standardize_dummies) -> dict[int, dict]` — por horizonte: `{r2_train, r2_test, n_train, n_test, dropped_near_constant, dropped_vif, coefs}`.
  - `main() -> None` — I/O: baixa PETR4, roda `run_pipeline` com `config`, imprime e salva `OUTPUT_DIR/mma_ml_report.xlsx`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_run_mma_ml.py
import numpy as np, pandas as pd
from robusta_ml.run_mma_ml import run_pipeline

def _synthetic_prices(n=400):
    # tendência + ruído determinístico, OHLCV mínimo (só Close importa aqui)
    rng = np.random.default_rng(7)
    close = 10 + np.cumsum(rng.normal(0.05, 1.0, size=n))
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": 1.0}, index=idx)

def test_run_pipeline_reports_per_horizon():
    prices = _synthetic_prices()
    rep = run_pipeline(
        prices, windows=[5, 10], tols=[0.0, 0.02], persists=[0, 1, 2],
        horizons=[5, 10], slope_lag=5, min_events=5, test_frac=0.2,
        vif_threshold=10.0, standardize_dummies=True,
    )
    assert set(rep.keys()) == {5, 10}
    for h, r in rep.items():
        assert {"r2_train", "r2_test", "n_train", "n_test", "coefs"} <= set(r)
        assert r["n_train"] > 0 and r["n_test"] > 0
        assert isinstance(r["coefs"], pd.DataFrame)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_run_mma_ml.py -v`
Expected: FAIL (module/function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/run_mma_ml.py
from pathlib import Path
import pandas as pd
from robusta_ml import config
from robusta_ml.data import load_prices
from robusta_ml.target import add_forward_returns
from robusta_ml.features_mma import build_features
from robusta_ml.collinearity import drop_near_constant, correlation_report, prune_by_vif
from robusta_ml.ml_model import temporal_split, standardize, fit_ols, evaluate

def run_pipeline(prices, windows, tols, persists, horizons, slope_lag,
                 min_events, test_frac, vif_threshold, standardize_dummies):
    df, feats = build_features(prices.copy(), windows, tols, persists, slope_lag)
    df = add_forward_returns(df, horizons)
    reports = {}
    for h in horizons:
        # linhas com features e alvo válidos (descarta warm-up e cauda NaN)
        cols = feats + [f"ret_{h}d"]
        d = df[cols].dropna().reset_index(drop=True)
        n = len(d)
        train_idx, test_idx = temporal_split(n, embargo=h, test_frac=test_frac)
        y = d[f"ret_{h}d"]
        X = d[feats]
        X_train_full = X.iloc[train_idx]
        # poda de colinearidade SÓ no treino
        X_train_nc, dropped_nc = drop_near_constant(X_train_full, min_events)
        X_train_vif, dropped_vif, _vif = prune_by_vif(X_train_nc, vif_threshold)
        kept = list(X_train_vif.columns)
        dummy_cols = [c for c in kept if "state" in c or "signal" in c or "persist" in c]
        Xtr_std, Xte_std = standardize(
            X_train_vif, X.iloc[test_idx][kept], dummy_cols, standardize_dummies)
        res = fit_ols(Xtr_std, y.iloc[train_idx])
        metrics = evaluate(res, Xtr_std, y.iloc[train_idx], Xte_std, y.iloc[test_idx])
        coefs = pd.DataFrame({"feature": res.params.index,
                              "coef": res.params.values,
                              "p_value": res.pvalues.values}).sort_values(
            "coef", key=lambda s: s.abs(), ascending=False)
        reports[h] = {**metrics, "dropped_near_constant": dropped_nc,
                      "dropped_vif": [c for c, _ in dropped_vif], "coefs": coefs}
    return reports

def main() -> None:
    prices = load_prices(f"{config.TICKER}{config.TICKER_SUFFIX}", config.PERIOD)
    rep = run_pipeline(prices, config.WINDOWS, config.TOLS, config.PERSISTS,
                       config.HORIZONS, config.SLOPE_LAG, config.MIN_EVENTS,
                       config.TEST_FRAC, config.VIF_THRESHOLD, config.STANDARDIZE_DUMMIES)
    out = Path(config.OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out / "mma_ml_report.xlsx", engine="openpyxl") as writer:
        for h, r in rep.items():
            print(f"[h={h}d] R² treino={r['r2_train']:.4f}  teste={r['r2_test']:.4f}  "
                  f"n_train={r['n_train']} n_test={r['n_test']}  "
                  f"dropadas(nc={len(r['dropped_near_constant'])}, vif={len(r['dropped_vif'])})")
            r["coefs"].to_excel(writer, sheet_name=f"coefs_{h}d", index=False)
    print(f"Relatório salvo em {out}/mma_ml_report.xlsx")

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_run_mma_ml.py -v`
Expected: PASS

- [ ] **Step 5: Run the full suite + a real smoke run**

Run: `uv run pytest`
Expected: todos verdes.
Run (rede, opcional — baixa PETR4): `$env:PYTHONPATH="src"; uv run python -m robusta_ml.run_mma_ml`
Expected: imprime R² treino/teste por horizonte e salva `src/output/mma_ml_report.xlsx`.

- [ ] **Step 6: Commit**

```bash
git add src/robusta_ml/run_mma_ml.py tests/test_run_mma_ml.py
git commit -m "feat(ml): run_pipeline + entrypoint (per-horizon report, xlsx)"
```

---

## Fases seguintes (fora deste plano — ver `planning/2026-08-10-mma-ml-design.md` §9)

- **Fase 2 — Regularização:** OLS × Ridge × Lasso sobre o mesmo X.
- **Fase 3 — Cross-asset:** features de BOVA11/SMAL11; desgastar mais a mma.
- **Backlog aberto:** dummies de rompimento **short** (lado vendido), entre outros.

## Self-review (feito ao escrever)

- **Cobertura do spec:** dados/alvo (T2, T12), features legadas+contínuas (T3–T5), colinearidade em 3 passos (T6–T8), validação temporal+embargo+padronização (T9–T10), OLS+avaliação OOS (T11), pipeline+relatório (T13). ✓
- **Sem placeholders:** todo passo tem teste e implementação reais. ✓
- **Consistência de tipos/nomes:** nomes de coluna e assinaturas travados nas Global Constraints e reusados entre tasks (`build_features → feats`; `kept`/`dummy_cols` no pipeline; `mma_persist_..._k{k}`). ✓
- **Pendência de design registrada:** `STANDARDIZE_DUMMIES=True` (decisão reversível de 1 linha em `config.py`).
