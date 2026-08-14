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


def test_run_pipeline_with_binning_runs():
    # Com bin_dist=True o pipeline roda e devolve o mesmo formato de relatório (dist binada).
    prices = _synthetic_prices()
    rep = run_pipeline(
        prices, windows=[5, 10], tols=[0.0], persists=[1], horizons=[5, 10],
        slope_lag=5, min_events=5, test_frac=0.2, vif_threshold=10.0,
        standardize_dummies=True, bin_dist=True, dist_bins_max_leaf=3, dist_bin_min_leaf=0.05,
    )
    assert set(rep.keys()) == {5, 10}
    for h, r in rep.items():
        assert {"r2_train", "r2_test", "coefs", "direction"} <= set(r)


def test_run_pipeline_multi_pools_tickers():
    # Pooling de 2 tickers sintéticos: mesmo schema de relatório, e n_train MAIOR que 1 ticker só.
    from robusta_ml.run_mma_ml import run_pipeline_multi
    p1 = _synthetic_prices()
    p2 = _synthetic_prices(n=350)
    rep = run_pipeline_multi(
        [p1, p2], windows=[5, 10], tols=[0.0], persists=[1], horizons=[5, 10],
        slope_lag=5, min_events=5, test_frac=0.2, vif_threshold=10.0, standardize_dummies=True,
    )
    assert set(rep.keys()) == {5, 10}
    for h, r in rep.items():
        assert {"r2_train", "r2_test", "coefs", "direction"} <= set(r)
    # o pool empilha os treinos → n_train do pool > n_train de 1 ticker isolado.
    single = run_pipeline(
        p1, windows=[5, 10], tols=[0.0], persists=[1], horizons=[5, 10],
        slope_lag=5, min_events=5, test_frac=0.2, vif_threshold=10.0, standardize_dummies=True,
    )
    assert rep[5]["n_train"] > single[5]["n_train"]
