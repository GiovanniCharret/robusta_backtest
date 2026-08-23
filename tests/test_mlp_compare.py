import numpy as np, pandas as pd
from robusta_ml.mlp_compare import compare_ols_mlp


def _synthetic_prices(n=400):
    # mesmo padrão dos outros testes: tendência + ruído determinístico, OHLCV mínimo.
    rng = np.random.default_rng(7)
    close = 10 + np.cumsum(rng.normal(0.05, 1.0, size=n))
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": 1.0}, index=idx)


def test_compare_ols_mlp_reports_both_models_per_horizon():
    # A comparação roda offline e devolve, por horizonte, o R² de treino/teste dos DOIS modelos
    # (OLS e MLP), medidos exatamente sobre o mesmo split/padronização.
    prices = _synthetic_prices()
    rep = compare_ols_mlp(
        prices, windows=[5, 10], tols=[0.0], persists=[1], horizons=[5, 10],
        slope_lag=5, min_events=5, test_frac=0.2, vif_threshold=10.0,
        standardize_dummies=True, mlp_hidden=(8,), mlp_alpha=0.01,
        mlp_max_iter=500, random_state=42,
    )
    assert set(rep.keys()) == {5, 10}
    for h, r in rep.items():
        # os dois modelos, treino e teste, além dos tamanhos e nº de features.
        assert {"ols_r2_train", "ols_r2_test", "mlp_r2_train", "mlp_r2_test",
                "n_train", "n_test", "n_features"} <= set(r)
        assert r["n_train"] > 0 and r["n_test"] > 0
        # os R² são números finitos ou NaN (nunca strings); sanidade de tipo.
        for k in ("ols_r2_train", "ols_r2_test", "mlp_r2_train", "mlp_r2_test"):
            assert isinstance(r[k], float)


def test_compare_ols_mlp_shares_split_with_ols_pipeline():
    # O OLS medido aqui deve bater EXATAMENTE com o run_pipeline (mesmo pré-processo reusado),
    # provando que a única coisa que muda entre os dois modelos é o modelo em si.
    from robusta_ml.run_mma_ml import run_pipeline
    prices = _synthetic_prices()
    kwargs = dict(windows=[5, 10], tols=[0.0], persists=[1], horizons=[5, 10],
                  slope_lag=5, min_events=5, test_frac=0.2, vif_threshold=10.0,
                  standardize_dummies=True)
    rep = compare_ols_mlp(prices, mlp_hidden=(8,), mlp_alpha=0.01,
                          mlp_max_iter=500, random_state=42, **kwargs)
    base = run_pipeline(prices, **kwargs)
    for h in (5, 10):
        # mesmo R² de treino e de teste do OLS canônico (tolerância numérica mínima).
        assert abs(rep[h]["ols_r2_train"] - base[h]["r2_train"]) < 1e-9
        assert abs(rep[h]["ols_r2_test"] - base[h]["r2_test"]) < 1e-9
