import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from robusta_ml import painel_classificacao as painel
from robusta_ml.extremos import add_dist_zscore
from robusta_ml.faixa_extrema import mede_faixa_extrema
from robusta_ml.features_mma import build_features

DIVISOES = [("2014-01-01", "2018-01-01"), ("2018-01-01", "2022-01-01")]


def _precos(n=3200, semente=5):
    # Passeio multiplicativo (o aditivo chega a preço negativo em séries longas).
    rng = np.random.default_rng(semente)
    close = 30 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, size=n)))
    idx = pd.bdate_range("2010-01-04", periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close,
                         "Volume": 9_000_000.0}, index=idx)


def _painel(prices=None, n_sim=4, divisoes=DIVISOES):
    return painel.painel_do_papel(_precos() if prices is None else prices, [10, 30], [20, 45],
                                  [0.025, 0.05], divisoes, vol_lag=252, n_sim=n_sim, semente=1)


class TestEscores:
    def test_o_escore_rapido_e_o_mesmo_do_caminho_oficial(self):
        # O placebo refaz os escores centenas de vezes e usa uma conta enxuta; ela tem de dar o
        # mesmo número de `build_features` mais `add_dist_zscore`.
        px = _precos()
        df, _ = build_features(px.copy(), [10, 30], [0.0], [1], 5)
        df = add_dist_zscore(df, [10, 30], 252)
        rapido = painel.escores(px["Close"], [10, 30], 252)
        for w in (10, 30):
            oficial = df[f"mma_dist_z_w{w}"].dropna()
            assert np.allclose(rapido[w].dropna(), oficial)
            assert rapido[w].dropna().index.equals(oficial.index)


class TestPlacebo:
    def test_mantem_o_tamanho_de_cada_movimento_e_sorteia_a_direcao(self):
        close = _precos()["Close"]
        sorteada = painel.sorteia_direcao(close, semente=3)
        r, s = close.pct_change().dropna(), sorteada.pct_change().dropna()
        # O tamanho é o do afastamento até o retorno médio, que é o que a direção espelha.
        assert np.allclose((r - r.mean()).abs(), (s - r.mean()).abs())
        # E a direção de fato muda em parte dos dias, não em todos nem em nenhum.
        trocados = (np.sign(r - r.mean()) != np.sign(s - r.mean())).mean()
        assert 0.4 < trocados < 0.6

    def test_a_mesma_semente_repete_a_serie(self):
        close = _precos()["Close"]
        assert painel.sorteia_direcao(close, 3).equals(painel.sorteia_direcao(close, 3))
        assert not painel.sorteia_direcao(close, 3).equals(painel.sorteia_direcao(close, 4))


class TestCurvaCap:
    def test_nota_perfeita_junta_todas_as_altas_no_comeco(self):
        # Quatro dias, duas altas, e as duas têm as notas mais baixas.
        cap = painel.curva_cap(np.array([.1, .2, .8, .9]), np.array([True, True, False, False]),
                               np.array([0, .25, .5, 1]))
        assert np.allclose(cap, [0, .5, 1, 1])

    def test_nota_ao_contrario_fica_embaixo_da_diagonal(self):
        cap = painel.curva_cap(np.array([.9, .8, .2, .1]), np.array([True, True, False, False]),
                               np.array([0, .5, 1]))
        assert np.allclose(cap, [0, 0, 1])


class TestFaixaDoAcaso:
    def test_devolve_os_percentis_5_50_e_95_ignorando_os_ausentes(self):
        assert np.allclose(painel.faixa_do_acaso(list(range(101)) + [np.nan]), [5, 50, 95])

    def test_sem_valor_nenhum_fica_ausente(self):
        # Um valor não numérico quebraria a leitura do arquivo na página.
        assert painel.faixa_do_acaso([np.nan, np.nan]) is None


class TestPainelDoPapel:
    def test_bate_com_a_medida_oficial_da_v3(self):
        # A razão de ser deste módulo é LER a regra da v3, e não medir outra coisa.
        px = _precos()
        _, oficial = mede_faixa_extrema(px, [10, 30], [20, 45], [0.025, 0.05], DIVISOES, 252, 5,
                                        por_janela=True)
        p = _painel(px)
        assert len(oficial) == 8
        for _, o in oficial.iterrows():
            t = p["tabelas"][f"{o.horizonte}_{o.janela}"]
            m = t["cortes"][str(o.percentil)]
            assert m["precisao"] == pytest.approx(o.freq_dias, abs=1e-4)
            assert m["vp"] + m["fp"] == o.dias and m["episodios"] == o.episodios
            assert t["taxa_base"] == pytest.approx(o.taxa_base, abs=1e-4)

    def test_a_matriz_fecha_com_os_dias_e_as_metricas_saem_dela(self):
        t = _painel()["tabelas"]["45_30"]
        for m in t["cortes"].values():
            assert m["vp"] + m["fp"] + m["vn"] + m["fn"] == t["dias"]
            assert m["acuracia"] == pytest.approx((m["vp"] + m["vn"]) / t["dias"], abs=1e-4)
            assert m["cobertura"] == pytest.approx(m["vp"] / (m["vp"] + m["fn"]), abs=1e-4)
            assert m["excesso"] == pytest.approx(m["precisao"] - t["taxa_base"], abs=2e-4)

    def test_toda_medida_vem_com_a_faixa_do_acaso(self):
        p = _painel()
        for t in p["tabelas"].values():
            assert len(t["acaso_cap"]) == 2 and len(t["acaso_cap"][0]) == len(p["grade"]) == len(t["cap"])
            assert t["acaso_razao"][0] <= t["acaso_razao"][2]
            for m in t["cortes"].values():
                assert m["acaso_excesso"][0] <= m["acaso_excesso"][2]

    def test_os_quantis_da_historia_vao_juntos_para_a_tela_achar_o_percentil_de_hoje(self):
        px = _precos()
        q = _painel(px)["quantis"]["30"]
        z = painel.escores(px["Close"], [30], 252)[30].dropna()
        assert len(q) == 101 and q == sorted(q)
        assert q[0] == pytest.approx(z.min(), abs=1e-3) and q[100] == pytest.approx(z.max(), abs=1e-3)

    def test_tabela_sem_divisao_utilizavel_fica_de_fora(self):
        # Papel com história curta: a divisão de 2014 não tem treino, e sem outra não há o que medir.
        assert _painel(_precos(700), divisoes=[("2011-01-01", "2012-01-01")])["tabelas"] == {}

    def test_papel_sem_pregao_nenhum_depois_da_apara_fica_sem_tabela(self):
        # Aconteceu na primeira rodada completa (30/11/2026) e derrubou a medição no meio.
        assert _painel(_precos().iloc[:0])["tabelas"] == {}

    def test_o_resultado_vira_arquivo_sem_valor_invalido(self):
        # `allow_nan=False` recusa NaN e infinito, que o navegador não lê.
        json.dumps(_painel(), allow_nan=False)


class TestPapeisAMedir:
    LISTA = ["AAAA3", "BBBB4", "CCCC3"]

    def _estado(self, pasta, **campos):
        caminho = pasta / "estado.json"
        caminho.write_text(json.dumps({"data_pregao": "2026-11-30", **campos}), encoding="utf-8")
        return caminho

    def test_sem_argumento_mede_so_os_destaques_do_dia(self, tmp_path):
        estado = self._estado(tmp_path, destaques=["BBBB4"])
        assert painel.papeis_a_medir([], self.LISTA, estado, tmp_path) == ["BBBB4"]

    def test_dia_sem_destaque_nao_mede_ninguem(self, tmp_path):
        assert painel.papeis_a_medir([], self.LISTA, self._estado(tmp_path, destaques=[]), tmp_path) == []

    def test_sem_a_lista_de_destaques_avisa_em_vez_de_medir_todos(self, tmp_path):
        # Medir os cem papéis por engano custa mais de uma hora.
        with pytest.raises(SystemExit, match="gerar_extremos"):
            painel.papeis_a_medir([], self.LISTA, tmp_path / "nao_existe.json", tmp_path)
        with pytest.raises(SystemExit, match="gerar_extremos"):
            painel.papeis_a_medir([], self.LISTA, self._estado(tmp_path), tmp_path)

    def test_papel_nomeado_todos_e_faltantes_nao_dependem_do_estado(self, tmp_path):
        ausente = tmp_path / "nao_existe.json"
        (tmp_path / "AAAA3.json").write_text("{}", encoding="utf-8")
        assert painel.papeis_a_medir(["VALE3"], self.LISTA, ausente, tmp_path) == ["VALE3"]
        assert painel.papeis_a_medir(["--todos"], self.LISTA, ausente, tmp_path) == self.LISTA
        assert painel.papeis_a_medir(["--faltantes"], self.LISTA, ausente, tmp_path) == ["BBBB4", "CCCC3"]


def test_a_proveniencia_diz_commit_placebo_e_que_e_descricao():
    txt = painel.texto_proveniencia(["VULC3", "POMO4"], 82, 500, "abc1234", True,
                                    datetime(2026, 12, 1, 10, 0))
    assert "abc1234" in txt and "82" in txt and "500" in txt
    # O carimbo vale só para quem foi medido nesta execução; os outros arquivos são mais antigos.
    assert "VULC3, POMO4" in txt
    assert "alterações não commitadas" in txt and "descrição" in txt
