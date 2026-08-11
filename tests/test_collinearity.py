import numpy as np
import pandas as pd
from robusta_ml.collinearity import drop_near_constant, correlation_report


def test_drop_near_constant():
    # Testa remoção de colunas constantes e dummies raras
    X = pd.DataFrame({
        "dummy_raro": [0, 0, 0, 1, 0, 1, 0, 0, 0, 0],   # 2 uns < 5 → dropa
        "dummy_ok":   [0, 1, 1, 1, 1, 1, 1, 0, 0, 0],   # 6 uns → mantém
        "constante":  [3, 3, 3, 3, 3, 3, 3, 3, 3, 3],   # variância 0 → dropa
        "continua":   np.arange(10.0),                   # mantém
    })
    Xr, dropped = drop_near_constant(X, min_events=5)
    assert set(dropped) == {"dummy_raro", "constante"}
    assert list(Xr.columns) == ["dummy_ok", "continua"]


def test_correlation_report_flags_duplicate():
    base = np.arange(20.0)
    X = pd.DataFrame({"a": base, "b": base * 2 + 1, "c": (base % 3)})  # a,b perfeitamente correlacionadas
    pairs = correlation_report(X, threshold=0.8)
    flagged = {tuple(sorted((p[0], p[1]))) for p in pairs}
    assert ("a", "b") in flagged
    assert all(abs(r) > 0.8 for _, _, r in pairs)


def test_prune_by_vif_removes_redundant():
    from robusta_ml.collinearity import prune_by_vif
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


def test_prune_by_vif_survives_collinearity_down_to_one_column():
    from robusta_ml.collinearity import prune_by_vif
    x = np.arange(50.0)
    X = pd.DataFrame({"a": x, "b": x * 2.0})  # perfeitamente colineares → VIF inf
    Xr, dropped, vif_table = prune_by_vif(X, vif_threshold=10.0)
    assert Xr.shape[1] == 1            # sobra 1 coluna, sem crash
    assert len(vif_table) == 1


def test_prune_by_vif_single_column_input():
    from robusta_ml.collinearity import prune_by_vif
    X = pd.DataFrame({"a": np.arange(20.0)})
    Xr, dropped, vif_table = prune_by_vif(X, vif_threshold=10.0)
    assert list(Xr.columns) == ["a"] and dropped == [] and len(vif_table) == 1
