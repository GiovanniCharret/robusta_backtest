import numpy as np, pandas as pd
from robusta_ml.sweep_decis import sweep_gradiente


def _synthetic_prices(n=1200):
    # mesmo padrão dos outros testes: tendência + ruído determinístico, OHLCV mínimo.
    rng = np.random.default_rng(7)
    close = 10 + np.cumsum(rng.normal(0.05, 1.0, size=n))
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": 1.0}, index=idx)


def test_sweep_gradiente_uma_linha_por_janela_e_horizonte():
    # A varredura devolve o gradiente dos decis para cada combinação de janela e horizonte.
    prices = _synthetic_prices()
    t = sweep_gradiente(prices, windows=[10, 20, 30], horizons=[5, 10],
                        slope_lag=5, vol_lag=60, n_faixas=5, test_frac=0.2)
    # 3 janelas × 2 horizontes.
    assert len(t) == 6
    assert sorted(t["window"].unique()) == [10, 20, 30]
    for c in ("window", "horizonte", "grad_train", "grad_test", "n_train", "n_test"):
        assert c in t.columns, c
    # gradiente é uma correlação: sempre entre -1 e 1 (ou NaN se a amostra for degenerada).
    g = t["grad_test"].dropna()
    assert ((g >= -1.0) & (g <= 1.0)).all()


def test_sweep_gradiente_detecta_gradiente_fabricado():
    # Prova de que a métrica mede o que promete: se o retorno futuro for construído para ser MAIOR
    # onde a distância até a média é MENOR, o gradiente medido tem de sair positivo e alto.
    n = 1500
    rng = np.random.default_rng(11)
    # passeio aleatório com forte reversão à média: cada dia puxa de volta ao nível 100.
    close = np.empty(n); close[0] = 100.0
    for i in range(1, n):
        close[i] = close[i - 1] + 0.25 * (100.0 - close[i - 1]) / 10.0 + rng.normal(0, 1.0)
    idx = pd.bdate_range("2010-01-01", periods=n)
    prices = pd.DataFrame({"Open": close, "High": close, "Low": close,
                           "Close": close, "Volume": 1.0}, index=idx)
    t = sweep_gradiente(prices, windows=[50], horizons=[20], slope_lag=5,
                        vol_lag=252, n_faixas=10, test_frac=0.2)
    # com reversão à média embutida, o decil mais afastado para baixo tem de render mais.
    assert float(t.iloc[0]["grad_test"]) > 0.5


def test_sweep_gradiente_aceita_janela_por_calendario():
    # Para comparar papéis entre si, a varredura precisa da mesma janela de calendário.
    prices = _synthetic_prices()
    t = sweep_gradiente(prices, windows=[10], horizons=[5], slope_lag=5, vol_lag=60,
                        n_faixas=5, test_frac=0.2, data_inicio_teste="2018-01-01")
    # o conjunto de teste existe e é menor que a amostra completa.
    assert 0 < int(t.iloc[0]["n_test"]) < len(prices)
