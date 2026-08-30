import numpy as np, pandas as pd
import pytest
from robusta_ml import permutacao
from robusta_ml.permutacao import rotaciona, protecao_dos_grupos, grupos_por_combinacao


def _synthetic_prices(n=1500, semente=7):
    # mesmo padrão dos outros testes: passeio aleatório determinístico, OHLCV mínimo.
    rng = np.random.default_rng(semente)
    close = 10 + np.cumsum(rng.normal(0.05, 1.0, size=n))
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": 1.0}, index=idx)


class TestRotaciona:
    def test_preserva_os_valores_e_o_tamanho(self):
        # A rotação existe para destruir SÓ o alinhamento entre sinal e retorno. Tudo o mais — a
        # distribuição dos retornos e a dependência entre dias vizinhos — tem de sobreviver.
        y = np.arange(10.0)
        r = rotaciona(y, 3)
        assert len(r) == len(y)
        assert sorted(r) == sorted(y)
        # É um deslocamento circular: o começo vira o fim.
        assert list(r) == [3, 4, 5, 6, 7, 8, 9, 0, 1, 2]

    def test_preserva_a_dependencia_local(self):
        # O motivo de rotacionar em vez de embaralhar: o embaralhamento quebraria a autocorrelação
        # dos retornos sobrepostos e tornaria a hipótese nula fácil demais de rejeitar.
        rng = np.random.default_rng(1)
        y = np.cumsum(rng.normal(0, 1, 500))          # série fortemente autocorrelacionada
        r = rotaciona(y, 137)
        # A correlação entre dias vizinhos sobrevive quase intacta (só a emenda circular a afeta).
        assert np.corrcoef(r[:-1], r[1:])[0, 1] > 0.95


class TestProtecaoDosGrupos:
    def test_conta_episodios_positivos(self):
        # A estatística é medida por episódio, não por dia — o mesmo critério do Achado O.
        y = np.array([1.0, 1.0, -5.0, 2.0, 2.0])
        grupos = [np.array([0, 1]), np.array([2]), np.array([3, 4])]
        # Episódios 1 e 3 têm média positiva; o 2 é negativo.
        assert protecao_dos_grupos(grupos, y) == pytest.approx(2 / 3)

    def test_sem_grupos_devolve_nan(self):
        assert np.isnan(protecao_dos_grupos([], np.array([1.0])))


class TestTestePermutacao:
    def test_detecta_sinal_fabricado(self):
        # Prova de que o teste tem poder: se os episódios caem exatamente onde o retorno é positivo,
        # o valor-p tem de ser pequeno.
        rng = np.random.default_rng(17)
        y = rng.normal(0.0, 1.0, 1000)                 # ruído em toda parte...
        # Posições IRREGULARES de propósito: episódios igualmente espaçados criam um sinal
        # periódico, e a rotação por um múltiplo do período o realinharia inteiro — metade do nulo
        # empataria com o observado e o teste pareceria fraco sem ser.
        inicios = np.sort(rng.choice(np.arange(0, 990), size=40, replace=False))
        grupos = [np.array([i, i + 1]) for i in inicios]
        for g in grupos:
            y[g] = 5.0                                 # ...menos exatamente onde estão os episódios
        obs, nulo, p = permutacao.teste_permutacao(grupos, y, n_perm=200, semente=1, deslocamento_minimo=5)
        assert obs == 1.0
        assert p < 0.05

    def test_nao_acusa_sinal_em_ruido(self):
        # E de que não é um teste que rejeita qualquer coisa: em ruído puro, o valor-p não é pequeno.
        rng = np.random.default_rng(3)
        y = rng.normal(0, 1, 1000)
        grupos = [np.array([i, i + 1]) for i in range(0, 900, 30)]
        _obs, _nulo, p = permutacao.teste_permutacao(grupos, y, n_perm=300, semente=2, deslocamento_minimo=5)
        assert p > 0.05

    def test_valor_p_respeita_a_formula_conservadora(self):
        # (1 + quantos do nulo alcançam o observado) / (1 + permutações) — nunca zero, que seria
        # afirmar impossibilidade a partir de uma amostra finita.
        rng = np.random.default_rng(5)
        y = rng.normal(0, 1, 400)
        grupos = [np.array([i]) for i in range(0, 300, 15)]
        obs, nulo, p = permutacao.teste_permutacao(grupos, y, n_perm=100, semente=9, deslocamento_minimo=5)
        assert p == pytest.approx((1 + int((nulo >= obs).sum())) / (1 + len(nulo)))
        assert 0.0 < p <= 1.0


class TestGruposPorCombinacao:
    def test_concorda_com_a_varredura_encadeada(self):
        # Os grupos daqui têm de ser exatamente os que a varredura contou. Este teste amarra as
        # duas implementações: o teste de permutação precisa dos GRUPOS, a varredura só do número.
        from robusta_ml.sweep_decis import sweep_gradiente_encadeado
        prices = _synthetic_prices(n=1500)
        divisoes = [("2013-01-01", "2014-06-01"), ("2014-06-01", "2016-01-01")]
        mapa, ys, bases, excessos = grupos_por_combinacao(prices, [20, 40], [10], slope_lag=5,
                                                          vol_lag=60, n_faixas=5,
                                                          divisoes=divisoes)
        # Uma série e uma taxa-base por horizonte, para a rotação global.
        assert set(ys) == {10} and set(bases) == {10}
        tab = sweep_gradiente_encadeado(prices, [20, 40], [10], slope_lag=5, vol_lag=60,
                                        n_faixas=5, divisoes=divisoes)
        for _, linha in tab.iterrows():
            chave = (int(linha["window"]), int(linha["horizonte"]))
            assert len(mapa[chave]) == int(linha["episodios_decil0"]), chave
            # O excesso também tem de bater: é ele que o piso econômico do usuário filtra, e um
            # valor divergente aqui faria a lista de candidatos discordar da varredura.
            assert excessos[chave] == pytest.approx(float(linha["excesso_decil0"])), chave


class TestTestePermutacaoBusca:
    def test_corrige_pelo_tamanho_da_busca(self):
        # O ponto do teste corrigido: o melhor de muitas combinações é grande por construção. Sob a
        # mesma hipótese nula, o máximo da grade tem de superar a estatística de uma combinação só,
        # e por isso o valor-p corrigido nunca é menor que o marginal.
        rng = np.random.default_rng(11)
        y = rng.normal(0, 1, 1200)
        mapa = {(w, 10): [np.array([i, i + 1]) for i in range(w, 1100, 37)] for w in (5, 10, 20, 40)}
        obs_b, nulo_b, p_b = permutacao.teste_permutacao_busca(mapa, y, n_perm=150, semente=4,
                                                    deslocamento_minimo=5)
        # A combinação que atinge o máximo observado — é com ela que a comparação faz sentido.
        campea = max(mapa.values(), key=lambda g: protecao_dos_grupos(g, y))
        obs_m, _n, p_m = permutacao.teste_permutacao(campea, y, n_perm=150, semente=4,
                                                     deslocamento_minimo=5)
        assert obs_b >= obs_m
        assert p_b >= p_m
        assert len(nulo_b) == 150


    def test_busca_global_usa_um_deslocamento_para_todos_os_horizontes(self):
        # A busca real comparou janelas E horizontes. Corrigir só dentro de um horizonte
        # subestimaria a correção, então a rotação tem de ser conjunta.
        rng = np.random.default_rng(23)
        ys = {10: rng.normal(0, 1, 900), 90: rng.normal(0, 1, 820)}
        mapa = {(w, h): [np.array([i, i + 1]) for i in range(w, 800, 41)]
                for h in (10, 90) for w in (5, 20)}
        obs, nulo, p = permutacao.teste_permutacao_busca_global(mapa, ys, n_perm=120, semente=7,
                                                                deslocamento_minimo=5)
        assert 0.0 <= obs <= 1.0
        assert len(nulo) == 120
        assert 0.0 < p <= 1.0


class TestReferencialComum:
    def test_posicoes_valem_no_mesmo_referencial_para_todas_as_janelas(self):
        # O defeito que este teste tranca: cada janela tem um aquecimento diferente, logo um índice
        # limpo diferente. Se as posições dos episódios forem relativas ao índice DE CADA
        # combinação, elas não podem indexar uma única série por horizonte — e a rotação, que
        # precisa ser a mesma para toda a grade, fica impossível. Aqui as posições têm de valer no
        # referencial do horizonte, compartilhado por todas as janelas dele.
        prices = _synthetic_prices(n=1500)
        divisoes = [("2013-01-01", "2014-06-01"), ("2014-06-01", "2016-01-01")]
        mapa, ys, _bases, _exc = grupos_por_combinacao(prices, [10, 120], [10], slope_lag=5,
                                                       vol_lag=60, n_faixas=5, divisoes=divisoes)
        # Nenhuma posição de nenhuma janela pode estourar a série do horizonte.
        limite = len(ys[10])
        for (w, h), grupos in mapa.items():
            for g in grupos:
                assert int(np.max(g)) < limite, (w, h, int(np.max(g)), limite)


    def test_busca_global_usa_o_limite_inferior_e_nao_a_proporcao_crua(self):
        # O defeito que este teste tranca: medido pela proteção CRUA, o máximo de uma grade grande
        # satura em 100% — sempre existe uma combinação minúscula que acerta tudo — e o teste deixa
        # de discriminar. O limite inferior penaliza a amostra pequena e não satura.
        rng = np.random.default_rng(29)
        ys = {10: rng.normal(0, 1, 900)}
        # Uma combinação grande e honesta, e uma minúscula que acerta os dois episódios dela.
        mapa = {(5, 10): [np.array([i, i + 1]) for i in range(0, 800, 9)],
                (99, 10): [np.array([3]), np.array([500])]}
        ys[10][[3, 500]] = 9.0                          # a minúscula acerta 2 de 2 = 100%
        crua, _n1, _p1 = permutacao.teste_permutacao_busca_global(
            mapa, ys, n_perm=30, semente=1, deslocamento_minimo=5, bruto=True)
        limite, _n2, _p2 = permutacao.teste_permutacao_busca_global(
            mapa, ys, n_perm=30, semente=1, deslocamento_minimo=5)
        # A crua enxerga 100%; o limite inferior recusa dar crédito a dois episódios.
        assert crua == 1.0
        assert limite < 0.5
