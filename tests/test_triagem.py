import numpy as np, pandas as pd
from robusta_ml.triagem import perfil_extremos


def _precos_com_reversao(n=2000, forca=0.25, semente=11):
    # Passeio com reversão à média embutida: cada dia puxa de volta ao nível 100.
    rng = np.random.default_rng(semente)
    close = np.empty(n); close[0] = 100.0
    for i in range(1, n):
        close[i] = close[i-1] + forca * (100.0 - close[i-1]) / 10.0 + rng.normal(0, 1.0)
    idx = pd.bdate_range("2008-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": 1e6}, index=idx)


def test_perfil_traz_as_DUAS_caudas_em_retorno_absoluto():
    # A pergunta que decide se "short" se sustenta: o decil ALTO rende negativo em termos
    # absolutos, ou apenas abaixo da média do próprio papel? O perfil precisa separar as duas coisas.
    t = perfil_extremos(_precos_com_reversao(), windows=[50], horizons=[20], slope_lag=5,
                        vol_lag=252, n_faixas=10, test_frac=0.2, n_boot=200, semente=1)
    assert len(t) == 1
    for c in ("window", "horizonte", "base_test", "gradiente",
              "d0_media", "d0_freq_pos", "d0_n", "d0_episodios",
              "d9_media", "d9_freq_pos", "d9_n", "d9_episodios"):
        assert c in t.columns, c
    linha = t.iloc[0]
    # com reversão embutida, o decil baixo rende acima da base e o alto abaixo dela.
    assert linha["d0_media"] > linha["base_test"]
    assert linha["d9_media"] < linha["base_test"]
    # as frequências são proporções válidas.
    for c in ("d0_freq_pos", "d9_freq_pos"):
        assert 0.0 <= float(linha[c]) <= 1.0


def test_perfil_distingue_abaixo_da_media_de_negativo():
    # O ponto central da ressalva sobre "short": num papel com deriva positiva forte, o decil alto
    # pode ficar ABAIXO da média e ainda assim ser POSITIVO. O perfil precisa deixar isso visível.
    n = 2000
    rng = np.random.default_rng(5)
    # deriva forte para cima + ruído: a média sobe, então "abaixo da média" não implica negativo.
    close = 10 * np.exp(np.cumsum(rng.normal(0.0015, 0.02, size=n)))
    idx = pd.bdate_range("2008-01-01", periods=n)
    p = pd.DataFrame({"Open": close, "High": close, "Low": close,
                      "Close": close, "Volume": 1e6}, index=idx)
    t = perfil_extremos(p, windows=[50], horizons=[20], slope_lag=5, vol_lag=252,
                        n_faixas=10, test_frac=0.2, n_boot=200, semente=1)
    linha = t.iloc[0]
    # a coluna que responde diretamente: o decil alto é negativo em termos absolutos?
    assert "d9_negativo_absoluto" in t.columns
    assert bool(linha["d9_negativo_absoluto"]) == bool(linha["d9_media"] < 0)


def test_perfil_conta_episodios_nao_dias():
    # Dias contíguos de evento contam como um episódio — é o "n" honesto.
    t = perfil_extremos(_precos_com_reversao(), windows=[50], horizons=[20], slope_lag=5,
                        vol_lag=252, n_faixas=10, test_frac=0.2, n_boot=100, semente=1)
    linha = t.iloc[0]
    assert 0 < int(linha["d0_episodios"]) <= int(linha["d0_n"])
