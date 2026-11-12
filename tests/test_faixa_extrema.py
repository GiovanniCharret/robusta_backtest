from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from robusta_ml.faixa_extrema import (cortes_faixa_extrema, mede_faixa_extrema,
                                      texto_proveniencia)

DIVISOES = [("2014-01-01", "2018-01-01"), ("2018-01-01", "2022-01-01")]


def _precos(n=3200, semente=5):
    # Passeio multiplicativo (o aditivo chega a preço negativo em séries longas).
    rng = np.random.default_rng(semente)
    close = 30 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, size=n)))
    idx = pd.bdate_range("2010-01-04", periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close,
                         "Volume": 9_000_000.0}, index=idx)


class TestCortes:
    def test_um_corte_por_janela_e_percentil_e_o_mais_fundo_e_o_menor(self):
        c = cortes_faixa_extrema(_precos(), [10, 30], [0.025, 0.05], vol_lag=252, slope_lag=5)
        assert len(c) == 4
        for w, d in c.groupby("janela"):
            d = d.set_index("percentil")
            # O percentil de 2,5% é mais extremo que o de 5%: o limiar dele fica mais abaixo.
            assert d.loc[0.025, "corte"] < d.loc[0.05, "corte"] < 0

    def test_sem_escores_bastantes_o_corte_fica_ausente(self):
        # Um quantil de 2,5% em duzentos escores sairia de cinco observações. Ausente é a resposta
        # honesta — a aplicação descarta a linha em vez de usar um limiar instável.
        c = cortes_faixa_extrema(_precos(600), [200], [0.025], vol_lag=252, slope_lag=5,
                                 min_escores=500)
        assert np.isnan(c.iloc[0]["corte"])
        assert c.iloc[0]["n_escores"] < 500


class TestMedida:
    def _mede(self, precos=None):
        return mede_faixa_extrema(_precos() if precos is None else precos, [10, 30], [20, 45],
                                  [0.025, 0.05], DIVISOES, vol_lag=252, slope_lag=5)

    def test_uma_linha_por_percentil_e_horizonte(self):
        m = self._mede()
        assert len(m) == 4
        assert set(zip(m["percentil"], m["horizonte"])) == {(0.025, 20), (0.025, 45),
                                                             (0.05, 20), (0.05, 45)}

    def test_o_limite_inferior_fica_abaixo_da_frequencia_e_usa_os_episodios(self):
        # Dias seguidos não são independentes: o intervalo usa o número de episódios como tamanho
        # de amostra, e por isso é bem mais largo do que seria com o número de dias.
        m = self._mede()
        assert (m["lim_inf"] < m["freq_dias"]).all()
        assert (m["episodios"] < m["dias"]).all()

    def test_o_corte_mais_fundo_aciona_menos_dias(self):
        m = self._mede().set_index(["percentil", "horizonte"])
        assert m.loc[(0.025, 20), "dias"] < m.loc[(0.05, 20), "dias"]

    def test_em_precos_sem_memoria_a_frequencia_fica_perto_da_taxa_base(self):
        # A propriedade que distingue esta medida da proteção por episódio (achado W): num passeio
        # aleatório, contar DIAS não fabrica vantagem. A proteção por episódio daria 75% ou mais
        # aqui; esta fica a poucos pontos da taxa-base, para um lado ou para o outro.
        excessos = []
        for s in range(8):
            m = self._mede(_precos(semente=100 + s))
            excessos.append((m["freq_dias"] - m["taxa_base"]).mean())
        assert abs(np.mean(excessos)) < 0.06

    def test_registra_o_periodo_e_as_divisoes_que_sustentam_o_numero(self):
        m = self._mede()
        assert (m["divisoes_usadas"] == 2).all()
        assert (m["inicio_medido"] >= "2014-01-01").all()
        assert (m["fim_medido"] < "2022-01-01").all()

    def test_a_medida_por_janela_reconstroi_o_agregado(self):
        # A tela passou a exibir a frequência das janelas em que o papel está no extremo hoje
        # (19/10/2026). O detalhe precisa ser o mesmo cálculo do agregado, janela a janela: a média
        # dos detalhes devolve a frequência agregada.
        agregado, detalhe = mede_faixa_extrema(_precos(), [10, 30], [20, 45], [0.025, 0.05],
                                               DIVISOES, vol_lag=252, slope_lag=5, por_janela=True)
        assert set(detalhe["janela"]) == {10, 30}
        media = detalhe.groupby(["percentil", "horizonte"])["freq_dias"].mean()
        for _, r in agregado.iterrows():
            assert media[(r["percentil"], r["horizonte"])] == pytest.approx(r["freq_dias"])

    def test_divisao_sem_treino_nao_entra(self):
        # A divisão de 2010 não tem história anterior para calibrar o corte; fica de fora, e o
        # número de divisões usadas mostra isso.
        m = mede_faixa_extrema(_precos(), [10], [20], [0.05],
                               [("2010-01-01", "2014-01-01")] + DIVISOES, vol_lag=252, slope_lag=5)
        assert int(m.iloc[0]["divisoes_usadas"]) == 2


class TestProveniencia:
    def test_carrega_o_aviso_de_que_e_indicio(self):
        # O aviso viaja junto dos números, para não depender de alguém ler o plano do laboratório.
        texto = texto_proveniencia(61, 1098, "abc1234", True, datetime(2026, 10, 12, 20, 0))
        assert "indício, não um achado" in texto
        assert "abc1234" in texto and "12/10/2026" in texto
        assert "não commitadas" in texto
