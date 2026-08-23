import numpy as np, pandas as pd
from robusta_ml.sweep_windows import sweep_mma_windows


def _synthetic_prices(n=400):
    # mesmo padrão dos outros testes: tendência + ruído determinístico, OHLCV mínimo.
    rng = np.random.default_rng(7)
    close = 10 + np.cumsum(rng.normal(0.05, 1.0, size=n))
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": 1.0}, index=idx)


def test_sweep_returns_one_row_per_window_with_both_models():
    # A varredura devolve, por horizonte, um DataFrame com uma linha por janela e o R² dos DOIS
    # modelos (OLS e árvore) em treino e teste.
    prices = _synthetic_prices()
    res = sweep_mma_windows(
        prices, windows=[5, 10], tols=[0.0], persists=[1], horizons=[5, 10],
        slope_lag=5, min_events=5, test_frac=0.2, vif_threshold=10.0,
        standardize_dummies=True, tree_max_depth=3,
    )
    assert set(res.keys()) == {5, 10}
    for h, df in res.items():
        assert list(df["window"]) == [5, 10]
        for col in ("ols_r2_train", "ols_r2_test", "tree_r2_train", "tree_r2_test",
                    "n_train", "n_test", "n_features"):
            assert col in df.columns


def test_sweep_ols_matches_run_pipeline_per_window():
    # O R² do OLS de cada janela deve bater com run_pipeline rodado só naquela janela —
    # prova de que a varredura reusa o pipeline canônico sem alterar o pré-processamento.
    from robusta_ml.run_mma_ml import run_pipeline
    prices = _synthetic_prices()
    kwargs = dict(tols=[0.0], persists=[1], horizons=[5, 10], slope_lag=5,
                  min_events=5, test_frac=0.2, vif_threshold=10.0, standardize_dummies=True)
    res = sweep_mma_windows(prices, windows=[5, 10], tree_max_depth=3, **kwargs)
    for w in (5, 10):
        base = run_pipeline(prices, windows=[w], **kwargs)
        for h in (5, 10):
            row = res[h].set_index("window").loc[w]
            assert abs(row["ols_r2_train"] - base[h]["r2_train"]) < 1e-9
            assert abs(row["ols_r2_test"] - base[h]["r2_test"]) < 1e-9
