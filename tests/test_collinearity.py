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
