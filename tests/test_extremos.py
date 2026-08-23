import numpy as np, pandas as pd, pytest
from robusta_ml.extremos import (add_dist_zscore, quantis_do_treino, atribui_faixa,
                                 conta_episodios, ic_bootstrap_blocos, run_extremos)


def _synthetic_prices(n=1200):
    # mesmo padrão dos outros testes: tendência + ruído determinístico, OHLCV mínimo.
    rng = np.random.default_rng(7)
    close = 10 + np.cumsum(rng.normal(0.05, 1.0, size=n))
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": 1.0}, index=idx)


def test_zscore_e_causal_e_normaliza():
    # O z-score da dist só pode usar passado: o valor em t não muda se o futuro mudar.
    df = pd.DataFrame({"mma_dist_w5": np.linspace(-0.2, 0.2, 300)})
    z1 = add_dist_zscore(df.copy(), [5], vol_lag=50)["mma_dist_z_w5"]
    # altera o FUTURO (últimas 50 linhas) e confere que o passado não se mexeu.
    df2 = df.copy(); df2.loc[250:, "mma_dist_w5"] = 99.0
    z2 = add_dist_zscore(df2, [5], vol_lag=50)["mma_dist_z_w5"]
    pd.testing.assert_series_equal(z1.iloc[:250], z2.iloc[:250])
    # o warm-up do desvio móvel vira NaN (não há dispersão suficiente ainda).
    assert z1.iloc[:49].isna().all()


def test_quantis_saem_so_do_treino():
    # As bordas de faixa vêm SÓ do treino — mudar o teste não pode mexer nos cortes.
    x = pd.Series(np.arange(100, dtype=float))
    tr = np.arange(0, 80)
    e1 = quantis_do_treino(x, tr, n_faixas=10)
    x2 = x.copy(); x2.iloc[80:] = 9999.0
    e2 = quantis_do_treino(x2, tr, n_faixas=10)
    assert e1 == e2
    # 10 faixas → 9 cortes internos.
    assert len(e1) == 9


def test_atribui_faixa_cobre_todas_as_linhas():
    # Toda linha com valor cai em exatamente uma faixa 0..n-1; NaN continua NaN.
    x = pd.Series([-5.0, 0.0, 5.0, np.nan])
    faixas = atribui_faixa(x, [-1.0, 1.0])
    assert list(faixas.dropna().astype(int)) == [0, 1, 2]
    assert faixas.isna().sum() == 1


def test_conta_episodios_agrupa_dias_contiguos():
    # 10 dias seguidos de evento = 1 episódio, não 10 (é o ponto do "limite honesto").
    pos = np.arange(100, 110)
    assert conta_episodios(pos, gap=20) == 1
    # dois blocos separados por mais que o gap = 2 episódios.
    pos2 = np.concatenate([np.arange(0, 5), np.arange(200, 205)])
    assert conta_episodios(pos2, gap=20) == 2
    # separados por MENOS que o gap = ainda 1 episódio (sobreposição do retorno futuro).
    pos3 = np.concatenate([np.arange(0, 5), np.arange(15, 20)])
    assert conta_episodios(pos3, gap=20) == 1
    # vazio = 0 episódios.
    assert conta_episodios(np.array([], dtype=int), gap=20) == 0


def test_ic_bootstrap_contem_a_media_e_e_reprodutivel():
    # O IC por blocos deve conter a média amostral e ser determinístico com a mesma semente.
    rng = np.random.default_rng(0)
    y = rng.normal(0.02, 0.1, size=300)
    lo, hi = ic_bootstrap_blocos(y, bloco=20, n_boot=200, semente=1)
    assert lo < y.mean() < hi
    assert (lo, hi) == ic_bootstrap_blocos(y, bloco=20, n_boot=200, semente=1)
    # amostra vazia → NaN, sem quebrar.
    lo2, hi2 = ic_bootstrap_blocos(np.array([]), bloco=20, n_boot=50, semente=1)
    assert np.isnan(lo2) and np.isnan(hi2)


def test_run_extremos_schema_e_disciplina_de_treino():
    # A orquestração devolve, por horizonte, as quatro tabelas do desenho aprovado.
    prices = _synthetic_prices()
    rep = run_extremos(prices, windows=[10, 20], horizons=[5, 10], slope_lag=5,
                       vol_lag=60, n_faixas=5, test_frac=0.2, n_boot=100, semente=1)
    assert set(rep.keys()) == {5, 10}
    for h, r in rep.items():
        assert {"decis", "regime", "amplitude", "assimetria", "episodios"} <= set(r)
        d = r["decis"]
        # uma linha por (janela, faixa) — 2 janelas × 5 faixas.
        assert len(d) == 2 * 5
        for c in ("window", "faixa", "n_train", "media_train", "n_test", "media_test"):
            assert c in d.columns
        # o regime separa a faixa extrema em mma subindo vs. descendo.
        assert set(r["regime"]["regime"]) <= {"mma subindo", "mma descendo"}
        # a assimetria compara a faixa 0 com a última, por janela.
        assert len(r["assimetria"]) == 2


def test_ic_degenerado_vira_nan_em_vez_de_intervalo_falso():
    # Quando o bloco cobre a amostra inteira só existe UM bloco possível: toda reamostra é idêntica
    # e o IC colapsaria em [x, x] — o que se lê como precisão altíssima quando na verdade significa
    # "nenhuma replicação independente". Nesse caso o IC deve ser NaN, explicitamente.
    y = np.linspace(0.0, 1.0, 50)
    lo, hi = ic_bootstrap_blocos(y, bloco=50, n_boot=100, semente=1)   # bloco == n
    assert np.isnan(lo) and np.isnan(hi)
    lo2, hi2 = ic_bootstrap_blocos(y, bloco=90, n_boot=100, semente=1)  # bloco > n
    assert np.isnan(lo2) and np.isnan(hi2)
    # com folga para mais de um início de bloco, o IC volta a existir.
    lo3, hi3 = ic_bootstrap_blocos(y, bloco=10, n_boot=200, semente=1)
    assert not np.isnan(lo3) and lo3 < hi3


def test_ic_exige_pelo_menos_tres_blocos_independentes():
    # Defeito encontrado em 22/08/2026: com o bloco quase do tamanho da amostra, o bootstrap monta
    # cada reamostra com um ou dois pedaços quase idênticos. A distribuição resultante chega a NÃO
    # CONTER a própria média amostral — o intervalo contradiz o número que deveria cercar.
    # Regra: sem espaço para pelo menos três blocos, não há intervalo (NaN), e isso é honesto.
    rng = np.random.default_rng(3)
    y = rng.normal(0.02, 0.1, size=100)
    # 100 observações com bloco 90 → cabe pouco mais de um bloco: sem intervalo.
    assert all(np.isnan(v) for v in ic_bootstrap_blocos(y, bloco=90, n_boot=200, semente=1))
    # 100 com bloco 40 → 2,5 blocos, ainda insuficiente.
    assert all(np.isnan(v) for v in ic_bootstrap_blocos(y, bloco=40, n_boot=200, semente=1))
    # 100 com bloco 20 → 5 blocos: intervalo existe...
    lo, hi = ic_bootstrap_blocos(y, bloco=20, n_boot=500, semente=1)
    assert not np.isnan(lo) and lo < hi
    # ...e, o ponto do conserto, ele CONTÉM a média amostral que deveria cercar.
    assert lo <= y.mean() <= hi


def test_run_extremos_devolve_df_inspecionavel():
    # O df usado deve voltar no relatório, com datas preservadas, a faixa de cada dia e a marca
    # treino/embargo/teste — é o que permite revisar dia a dia quais dias formaram cada episódio.
    prices = _synthetic_prices()
    rep = run_extremos(prices, windows=[10, 20], horizons=[5], slope_lag=5, vol_lag=60,
                       n_faixas=5, test_frac=0.2, n_boot=50, semente=1)
    df = rep[5]["df"]
    # índice de datas preservado (não pode ter virado 0..n).
    assert isinstance(df.index, pd.DatetimeIndex)
    # colunas de inspeção: preço, dist bruta, z, slope, alvo, faixa e conjunto.
    for c in ("Close", "mma_dist_w10", "mma_dist_z_w10", "mma_slope_w10",
              "ret_5d", "faixa_w10", "faixa_w20", "conjunto"):
        assert c in df.columns, c
    # os três conjuntos do split aparecem e somam o total de linhas.
    assert set(df["conjunto"]) <= {"treino", "embargo", "teste"}
    assert len(df) == df["conjunto"].isin(["treino", "embargo", "teste"]).sum()
    # a contagem de treino/teste do df bate com a das tabelas de decis.
    d = rep[5]["decis"]
    assert (df["conjunto"] == "treino").sum() == d[d.window == 10]["n_train"].sum()
    assert (df["conjunto"] == "teste").sum() == d[d.window == 10]["n_test"].sum()


def test_tabela_comparativa_poe_tickers_lado_a_lado():
    # A replicação transversal precisa de uma tabela com uma linha por (ticker, horizonte, janela),
    # trazendo o decil extremo contra a taxa-base do próprio papel.
    from robusta_ml.extremos import tabela_comparativa
    prices = _synthetic_prices()
    rep_a = run_extremos(prices, windows=[10], horizons=[5], slope_lag=5, vol_lag=60,
                         n_faixas=4, test_frac=0.2, n_boot=50, semente=1)
    rep_b = run_extremos(_synthetic_prices(n=1100), windows=[10], horizons=[5], slope_lag=5,
                         vol_lag=60, n_faixas=4, test_frac=0.2, n_boot=50, semente=1)
    tab = tabela_comparativa({"AAAA3": rep_a, "BBBB4": rep_b})
    # uma linha por (ticker, horizonte, janela) → 2 tickers × 1 h × 1 janela.
    assert len(tab) == 2
    assert set(tab["ticker"]) == {"AAAA3", "BBBB4"}
    for c in ("ticker", "horizonte", "window", "media_extremo_test", "base_test",
              "excesso", "episodios", "ic_lo", "ic_hi", "ic_exclui_zero", "assimetria"):
        assert c in tab.columns, c
    # o excesso é a diferença entre o decil extremo e a base do próprio papel.
    linha = tab.iloc[0]
    assert abs(linha["excesso"] - (linha["media_extremo_test"] - linha["base_test"])) < 1e-12


def test_janela_de_teste_por_calendario():
    # Para comparar a deriva ENTRE papéis, todos precisam da mesma janela de calendário — o corte
    # percentual daria a cada um um período diferente, e as derivas não seriam comparáveis.
    prices = _synthetic_prices(n=1200)
    corte = "2018-01-01"
    rep = run_extremos(prices, windows=[10], horizons=[5], slope_lag=5, vol_lag=60,
                       n_faixas=4, test_frac=0.2, n_boot=50, semente=1,
                       data_inicio_teste=corte)
    df = rep[5]["df"]
    teste = df[df["conjunto"] == "teste"]
    treino = df[df["conjunto"] == "treino"]
    # todo dia de teste está a partir do corte; todo dia de treino está antes dele.
    assert teste.index.min() >= pd.Timestamp(corte)
    assert treino.index.max() < pd.Timestamp(corte)
    # o embargo de h dias separa os dois conjuntos (nenhum dia de treino encosta no teste).
    assert len(df[df["conjunto"] == "embargo"]) == 5


def test_teste_ordenacao_mede_correlacao_de_postos():
    # O teste do pré-registro: a ordenação prevista bate com a ordem da deriva realizada?
    from robusta_ml.extremos import teste_ordenacao
    # deriva fabricada: AAAA3 é a melhor, DDDD3 a pior.
    tab = pd.DataFrame({
        "ticker": ["AAAA3", "BBBB3", "CCCC3", "DDDD3"],
        "horizonte": [20, 20, 20, 20], "window": [26, 26, 26, 26],
        "base_test": [0.10, 0.05, -0.02, -0.09],
    })
    # ordenação perfeita → correlação de postos = 1.
    r = teste_ordenacao(tab, {"A": ["AAAA3", "BBBB3", "CCCC3", "DDDD3"]})
    assert abs(float(r[r["ordenacao"] == "A"].iloc[0]["rho"]) - 1.0) < 1e-9
    # ordenação invertida → correlação de postos = -1.
    r2 = teste_ordenacao(tab, {"B": ["DDDD3", "CCCC3", "BBBB3", "AAAA3"]})
    assert abs(float(r2[r2["ordenacao"] == "B"].iloc[0]["rho"]) + 1.0) < 1e-9
    # o resultado traz o p-valor e a deriva de cada papel para inspeção.
    for c in ("ordenacao", "horizonte", "rho", "p_valor", "n_tickers"):
        assert c in r.columns, c


def test_run_extremos_faixas_particionam_a_amostra():
    # As faixas devem cobrir a amostra sem sobrepor: soma dos n = total de linhas do split.
    prices = _synthetic_prices()
    rep = run_extremos(prices, windows=[10], horizons=[5], slope_lag=5, vol_lag=60,
                       n_faixas=4, test_frac=0.2, n_boot=50, semente=1)
    d = rep[5]["decis"]
    assert d["n_train"].sum() > 0 and d["n_test"].sum() > 0
    # nenhuma faixa negativa ou duplicada.
    assert sorted(d["faixa"].unique().tolist()) == [0, 1, 2, 3]
