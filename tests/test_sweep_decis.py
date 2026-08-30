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


# ---------------------------------------------------------------------------------------------
# Episódios independentes e intervalo de confiança na varredura (28/08/2026)
# ---------------------------------------------------------------------------------------------

def test_sweep_gradiente_conta_dias_e_episodios_do_decil_extremo():
    # Motivo: comparar setups exige saber com QUANTAS observações independentes cada um foi medido.
    # Um excesso grande apoiado em 3 episódios não vale o mesmo que um excesso menor com 16.
    prices = _synthetic_prices()
    t = sweep_gradiente(prices, windows=[10, 30], horizons=[5, 20], slope_lag=5, vol_lag=60,
                        n_faixas=5, test_frac=0.2)
    for c in ("n_decil0", "episodios_decil0", "episodios_decil0_train"):
        assert c in t.columns, c
    # Episódios nunca podem exceder os dias que os geraram, e existem quando há dias.
    assert (t["episodios_decil0"] <= t["n_decil0"]).all()
    assert (t.loc[t["n_decil0"] > 0, "episodios_decil0"] >= 1).all()


def test_sweep_gradiente_so_calcula_intervalo_quando_pedido():
    # Motivo: o bootstrap de blocos é o gargalo da varredura. Com 198 janelas ele custa minutos,
    # e o intervalo só interessa nos setups efetivamente escolhidos — por isso é opcional.
    prices = _synthetic_prices()
    sem = sweep_gradiente(prices, windows=[10], horizons=[5], slope_lag=5, vol_lag=60,
                          n_faixas=5, test_frac=0.2, n_boot=0)
    assert "ic_lo" in sem.columns and "ic_hi" in sem.columns
    assert np.isnan(float(sem.iloc[0]["ic_lo"]))
    com = sweep_gradiente(prices, windows=[10], horizons=[5], slope_lag=5, vol_lag=60,
                          n_faixas=5, test_frac=0.2, n_boot=200, semente=42)
    # Com amostra suficiente o intervalo existe e cerca a própria média do decil.
    assert float(com.iloc[0]["ic_lo"]) < float(com.iloc[0]["ic_hi"])


# ---------------------------------------------------------------------------------------------
# Escolha do setup por papel — seleção no treino, relato no teste (28/08/2026)
# ---------------------------------------------------------------------------------------------

def _tabela_sintetica():
    # Tabela de varredura montada à mão, com o pico do TREINO deliberadamente em janela diferente
    # do pico do TESTE. É o cenário que separa escolha honesta de escolha a posteriori.
    return pd.DataFrame([
        # janela 10: melhor no treino, mediana no teste  → é a que deve ser escolhida.
        dict(window=10, horizonte=20, grad_train=0.90, grad_test=0.30, excesso_decil0=0.02,
             n_decil0=40, episodios_decil0=8, episodios_decil0_train=20, ic_lo=np.nan, ic_hi=np.nan),
        # janela 20: a referência atual.
        dict(window=20, horizonte=20, grad_train=0.40, grad_test=0.20, excesso_decil0=0.01,
             n_decil0=45, episodios_decil0=9, episodios_decil0_train=22, ic_lo=np.nan, ic_hi=np.nan),
        # janela 30: melhor no TESTE — é o teto do superajuste, nunca a escolha.
        dict(window=30, horizonte=20, grad_train=0.10, grad_test=0.95, excesso_decil0=0.05,
             n_decil0=30, episodios_decil0=5, episodios_decil0_train=18, ic_lo=np.nan, ic_hi=np.nan),
    ])


def test_melhor_setup_escolhe_pelo_treino_e_relata_o_teste():
    # A regra central do experimento: a janela sai do treino e o número reportado é o do teste.
    # Se um dia esta asserção for afrouxada, o resultado inteiro vira seleção sobre ruído.
    from robusta_ml.sweep_decis import melhor_setup
    e = melhor_setup(_tabela_sintetica(), janela_referencia=20, min_episodios_treino=5)
    assert len(e) == 1
    linha = e.iloc[0]
    # Escolheu a janela de maior gradiente NO TREINO (10), não a de maior gradiente no teste (30).
    assert int(linha["janela_treino"]) == 10
    assert float(linha["grad_test"]) == 0.30
    # E registra o teto do superajuste separadamente, para leitura, jamais como afirmação.
    assert int(linha["melhor_janela_teste"]) == 30
    assert float(linha["melhor_grad_teste"]) == 0.95
    # Mais a referência em uso hoje, para saber se houve ganho.
    assert float(linha["grad_test_referencia"]) == 0.20


def test_melhor_setup_descarta_janela_sem_episodios_no_treino():
    # Um gradiente de treino altíssimo apoiado em pouquíssimos episódios é ruído com aparência de
    # sinal. A peneira acontece ANTES da escolha, e por isso vive do lado do treino.
    from robusta_ml.sweep_decis import melhor_setup
    t = _tabela_sintetica()
    # A janela 40 tem o melhor treino de todos, mas só 2 episódios independentes o sustentam.
    t = pd.concat([t, pd.DataFrame([dict(window=40, horizonte=20, grad_train=0.99, grad_test=0.80,
                                         excesso_decil0=0.09, n_decil0=6, episodios_decil0=2,
                                         episodios_decil0_train=2, ic_lo=np.nan, ic_hi=np.nan)])],
                  ignore_index=True)
    e = melhor_setup(t, janela_referencia=20, min_episodios_treino=5)
    # Continua escolhendo a janela 10: a 40 nem entra na disputa.
    assert int(e.iloc[0]["janela_treino"]) == 10


# ---------------------------------------------------------------------------------------------
# Proteção contra perda, medida por episódio (30/08/2026)
# ---------------------------------------------------------------------------------------------

def test_agrupa_episodios_separa_blocos_contiguos():
    # Motivo: a contagem de episódios já existia, mas para medir "quantos episódios terminaram
    # positivos" é preciso os GRUPOS, não só o total.
    from robusta_ml.sweep_decis import agrupa_episodios
    # Três blocos: 0-2, 10-11 e 30, separados por saltos maiores que o gap de 5.
    grupos = agrupa_episodios([0, 1, 2, 10, 11, 30], gap=5)
    assert [list(g) for g in grupos] == [[0, 1, 2], [10, 11], [30]]
    # Sem eventos, nenhum grupo.
    assert agrupa_episodios([], gap=5) == []


def test_sweep_gradiente_mede_protecao_por_episodio():
    # Motivo: o critério passou a ser "com que confiança o evento NAO vira negativo", medido sobre
    # episódios independentes, e não sobre o tamanho do retorno.
    prices = _synthetic_prices()
    t = sweep_gradiente(prices, windows=[10, 30], horizons=[5, 20], slope_lag=5, vol_lag=60,
                        n_faixas=5, test_frac=0.2)
    for c in ("episodios_positivos", "prot_episodios", "prot_lo", "freq_pos_base"):
        assert c in t.columns, c
    # Episódios positivos nunca passam do total de episódios.
    assert (t["episodios_positivos"] <= t["episodios_decil0"]).all()
    # Proporções vivem em [0, 1], e o limite inferior nunca supera a própria proporção.
    for c in ("prot_episodios", "prot_lo", "freq_pos_base"):
        v = t[c].dropna()
        assert ((v >= 0.0) & (v <= 1.0)).all(), c
    ok = t[t["episodios_decil0"] > 0]
    assert (ok["prot_lo"] <= ok["prot_episodios"]).all()


def test_protecao_com_poucos_episodios_tem_limite_inferior_baixo():
    # A propriedade que faz a exigência de amostra agir sozinha: dois acertos em dois episódios
    # NAO produzem confiança, porque o intervalo binomial exato sobre n=2 é largo demais.
    from robusta_ml.sweep_decis import _limite_inferior_proporcao
    assert _limite_inferior_proporcao(2, 2) < 0.30
    # Com vinte episódios, a mesma proporção de acerto vira evidência de verdade.
    assert _limite_inferior_proporcao(20, 20) > 0.80


def test_setup_mais_protegido_prefere_mais_episodios_entre_os_significativos():
    # A regra do usuário: entre os setups que passam da barra de proteção, vence o que reúne MAIS
    # episódios independentes — porque é ele que comporta receber novos parâmetros depois.
    from robusta_ml.sweep_decis import setup_mais_protegido
    t = pd.DataFrame([
        # proteção altíssima, mas apoiada em pouquíssimos episódios: nao passa da barra.
        dict(window=200, horizonte=20, prot_lo=0.20, prot_episodios=1.00, episodios_decil0=2,
             episodios_positivos=2, freq_pos_base=0.5, grad_test=0.9, excesso_decil0=0.10,
             n_decil0=15, grad_train=0.8),
        # passa da barra e tem 12 episódios.
        dict(window=50, horizonte=20, prot_lo=0.62, prot_episodios=0.83, episodios_decil0=12,
             episodios_positivos=10, freq_pos_base=0.5, grad_test=0.7, excesso_decil0=0.03,
             n_decil0=60, grad_train=0.6),
        # passa da barra e tem 30 episódios: é a vencedora, mesmo com excesso menor.
        dict(window=20, horizonte=20, prot_lo=0.58, prot_episodios=0.73, episodios_decil0=30,
             episodios_positivos=22, freq_pos_base=0.5, grad_test=0.4, excesso_decil0=0.01,
             n_decil0=90, grad_train=0.5),
    ])
    e = setup_mais_protegido(t, barra_prot=0.5)
    assert len(e) == 1
    assert int(e.iloc[0]["janela"]) == 20
    assert int(e.iloc[0]["episodios_decil0"]) == 30


def test_agrupa_episodios_concorda_com_a_contagem_ja_existente():
    # As duas aplicam a MESMA regra, em módulos diferentes. Este teste amarra a equivalência para
    # que uma não possa mudar sem a outra.
    from robusta_ml.sweep_decis import agrupa_episodios
    from robusta_ml.extremos import conta_episodios
    for gap in (1, 5, 20, 45):
        for p in ([], [3], [0, 1, 2, 40, 41, 200], list(range(0, 300, 7)), [5, 6, 7, 8]):
            assert len(agrupa_episodios(p, gap)) == conta_episodios(p, gap), (p, gap)


def test_setup_mais_protegido_exige_bater_a_taxa_base_do_papel():
    # A barra fixa de 0,5 nao basta: num papel que sobe em 55% dos dias, um setup que protege em
    # 52% dos episodios protege MENOS que nao fazer nada. A barra tem de ser a maior entre a moeda
    # honesta e a taxa-base do proprio papel no mesmo periodo.
    from robusta_ml.sweep_decis import setup_mais_protegido
    t = pd.DataFrame([
        # muitos episodios, passa de 0,5, mas fica ABAIXO da taxa-base: nao vale nada.
        dict(window=6, horizonte=10, prot_lo=0.524, prot_episodios=0.68, episodios_decil0=44,
             episodios_positivos=30, freq_pos_base=0.555, grad_test=0.5, excesso_decil0=-0.002,
             n_decil0=120, grad_train=0.4),
        # menos episodios, mas o limite inferior supera a taxa-base: e este que deve vencer.
        dict(window=32, horizonte=10, prot_lo=0.698, prot_episodios=0.938, episodios_decil0=16,
             episodios_positivos=15, freq_pos_base=0.555, grad_test=0.8, excesso_decil0=0.016,
             n_decil0=70, grad_train=0.6),
    ])
    e = setup_mais_protegido(t)
    assert len(e) == 1
    assert int(e.iloc[0]["janela"]) == 32
    assert int(e.iloc[0]["n_aprovados"]) == 1


# ---------------------------------------------------------------------------------------------
# Validação encadeada — várias divisões sucessivas, episódios somados (30/08/2026)
# ---------------------------------------------------------------------------------------------

def test_divide_por_janela_calendario_limita_o_teste_nos_dois_lados():
    # Motivo: `divide_por_calendario` abre o teste do corte até o fim da série. Na validação
    # encadeada cada divisão precisa de um teste FECHADO, senão as divisões se sobrepõem.
    from robusta_ml.sweep_decis import divide_por_janela_calendario
    idx = pd.bdate_range("2010-01-01", periods=1000)
    tr, te = divide_por_janela_calendario(idx, "2012-01-01", "2013-01-01", embargo=10)
    # O teste cobre exatamente o intervalo pedido, fechado à direita.
    assert idx[te[0]] >= pd.Timestamp("2012-01-01")
    assert idx[te[-1]] < pd.Timestamp("2013-01-01")
    # O treino termina dez linhas antes do começo do teste — o embargo.
    assert len(tr) == te[0] - 10
    # E não há sobreposição nenhuma.
    assert set(tr).isdisjoint(set(te))


def test_sweep_encadeado_soma_episodios_das_divisoes():
    # A razão de ser da validação encadeada: converter história ociosa em episódios de teste.
    # Com três divisões o número de episódios tem de superar o de uma divisão só.
    from robusta_ml.sweep_decis import sweep_gradiente_encadeado
    prices = _synthetic_prices(n=2000)
    divisoes = [("2017-01-01", "2019-01-01"), ("2019-01-01", "2021-01-01"),
                ("2021-01-01", "2023-01-01")]
    enc = sweep_gradiente_encadeado(prices, windows=[20], horizons=[10], slope_lag=5, vol_lag=60,
                                    n_faixas=5, divisoes=divisoes)
    uma = sweep_gradiente(prices, windows=[20], horizons=[10], slope_lag=5, vol_lag=60,
                          n_faixas=5, data_inicio_teste="2021-01-01")
    assert len(enc) == 1
    assert int(enc.iloc[0]["episodios_decil0"]) > int(uma.iloc[0]["episodios_decil0"])
    # As colunas que o critério da proteção consome continuam lá, com os mesmos nomes.
    for c in ("prot_lo", "prot_episodios", "freq_pos_base", "episodios_positivos", "grad_test"):
        assert c in enc.columns, c


def test_sweep_encadeado_abre_o_resultado_por_epoca():
    # A ressalva de dependência de época só é respondível se o resultado vier separado por divisão.
    from robusta_ml.sweep_decis import sweep_gradiente_encadeado
    prices = _synthetic_prices(n=2000)
    divisoes = [("2017-01-01", "2020-01-01"), ("2020-01-01", "2023-01-01")]
    enc = sweep_gradiente_encadeado(prices, windows=[20], horizons=[10], slope_lag=5, vol_lag=60,
                                    n_faixas=5, divisoes=divisoes)
    linha = enc.iloc[0]
    assert int(linha["n_divisoes"]) == 2
    # Uma contagem por divisão, na ordem cronológica, legível na planilha.
    assert len(str(linha["episodios_por_divisao"]).split("|")) == 2
    assert len(str(linha["positivos_por_divisao"]).split("|")) == 2


# ---------------------------------------------------------------------------------------------
# Treino móvel — janela fixa em vez de acumulada (30/08/2026)
# ---------------------------------------------------------------------------------------------

def test_divide_por_janela_calendario_aceita_treino_movel():
    # Motivo: o treino acumulado deixa cortes de decil de 2006 pesando na leitura de 2026. O treino
    # móvel responde se cortes calibrados só no passado recente sustentam o mesmo resultado.
    from robusta_ml.sweep_decis import divide_por_janela_calendario
    idx = pd.bdate_range("2010-01-01", periods=2000)
    tr_ac, te = divide_por_janela_calendario(idx, "2016-01-01", "2017-01-01", embargo=10)
    tr_mv, _ = divide_por_janela_calendario(idx, "2016-01-01", "2017-01-01", embargo=10,
                                            janela_treino=500)
    # O móvel tem exatamente o tamanho pedido, e o acumulado é maior.
    assert len(tr_mv) == 500
    assert len(tr_ac) > len(tr_mv)
    # Os dois terminam no mesmo ponto: o embargo é o que separa treino de teste, nos dois casos.
    assert tr_mv[-1] == tr_ac[-1]
    # E o móvel é o pedaço final do acumulado, não um pedaço qualquer.
    assert list(tr_mv) == list(tr_ac[-500:])


def test_sweep_encadeado_com_treino_movel_limita_o_treino():
    # A varredura precisa repassar o parâmetro até a divisão, senão o experimento não muda nada.
    from robusta_ml.sweep_decis import sweep_gradiente_encadeado
    prices = _synthetic_prices(n=2500)
    divisoes = [("2019-01-01", "2021-01-01"), ("2021-01-01", "2023-01-01")]
    mv = sweep_gradiente_encadeado(prices, windows=[20], horizons=[10], slope_lag=5, vol_lag=60,
                                   n_faixas=5, divisoes=divisoes, janela_treino=400)
    ac = sweep_gradiente_encadeado(prices, windows=[20], horizons=[10], slope_lag=5, vol_lag=60,
                                   n_faixas=5, divisoes=divisoes)
    assert int(mv.iloc[0]["n_train"]) == 400
    assert int(ac.iloc[0]["n_train"]) > 400
    # O teste é o mesmo nos dois: só a origem dos cortes muda.
    assert int(mv.iloc[0]["n_test"]) == int(ac.iloc[0]["n_test"])
