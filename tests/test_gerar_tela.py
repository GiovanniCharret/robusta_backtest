import numpy as np, pandas as pd, pytest
from distribuicao.gerar_tela import (classifica_evidencia, estado_de_hoje, monta_pagina, MARCADORES)


def _precos(n=2500, semente=3):
    # Passeio com reversão à média, longo o bastante para aquecimento + treino + teste.
    rng = np.random.default_rng(semente)
    close = np.empty(n); close[0] = 100.0
    for i in range(1, n):
        close[i] = close[i-1] + 0.25 * (100.0 - close[i-1]) / 10.0 + rng.normal(0, 1.0)
    idx = pd.bdate_range(end=pd.Timestamp("2026-08-21"), periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": 1e6}, index=idx)


class TestClassificaEvidencia:
    def test_alerta_vence_tudo_quando_bate_a_base_mas_perde(self):
        # O caso MGLU3: excesso positivo e retorno absoluto negativo. É o rótulo mais importante,
        # porque é o único que separa "melhor que a própria média" de "ganha dinheiro".
        c, r = classifica_evidencia(episodios=20, excesso=0.035, media=-0.044, na_zona=True)
        assert c == "c-alerta" and "perde" in r

    def test_alerta_quando_o_historico_contradiz(self):
        # Excesso negativo dentro da zona: o decil baixo rendeu PIOR que a base (caso CSNA3).
        c, r = classifica_evidencia(episodios=20, excesso=-0.027, media=-0.055, na_zona=True)
        assert c == "c-alerta" and "contradiz" in r

    def test_fora_da_zona_nao_recebe_forca(self):
        # Papel que não está nos decis baixos não é sinal, por melhor que seja o histórico.
        c, r = classifica_evidencia(episodios=30, excesso=0.08, media=0.09, na_zona=False)
        assert c == "c-fraca" and "fora da zona" in r

    def test_escala_por_episodios(self):
        # A força mede EVIDÊNCIA (nº de episódios), não tamanho do retorno.
        assert classifica_evidencia(20, 0.05, 0.06, True)[0] == "c-forte"
        assert classifica_evidencia(8, 0.05, 0.06, True)[0] == "c-moderada"
        assert classifica_evidencia(3, 0.05, 0.06, True)[0] == "c-fraca"

    def test_retorno_alto_com_poucos_episodios_continua_fraco(self):
        # Retorno enorme sustentado por 2 episódios não vira evidência forte.
        c, _ = classifica_evidencia(episodios=2, excesso=0.30, media=0.35, na_zona=True)
        assert c == "c-fraca"


def test_estado_de_hoje_devolve_decil_e_historico():
    # O estado de HOJE precisa usar a última linha disponível, inclusive as que ainda não têm
    # retorno futuro conhecido — senão a tela mostraria a posição de 45 pregões atrás.
    d = estado_de_hoje(_precos(), window=90, horizon=45, slope_lag=5, vol_lag=252,
                       n_faixas=10, data_inicio_teste="2021-01-01")
    for c in ("decil", "dist", "media", "base", "excesso", "freq_pos", "episodios", "n_dias"):
        assert c in d, c
    assert 0 <= d["decil"] <= 9
    assert d["episodios"] <= d["n_dias"]


def test_monta_pagina_substitui_todos_os_marcadores():
    # Nenhum marcador pode sobrar na página final — sobra de marcador é bug visível ao usuário.
    template = open("src/distribuicao/template.html", encoding="utf-8").read()
    indice = {"ticker": "BOVA11", "decil": 3, "dist": -0.027, "media": 0.016, "base": 0.016,
              "excesso": 0.0, "freq_pos": 0.51, "episodios": 10, "n_dias": 120}
    papeis = [{"ticker": "RENT3", "decil": 0, "dist": -0.173, "media": 0.108, "base": -0.002,
               "excesso": 0.110, "freq_pos": 0.73, "episodios": 7, "n_dias": 90}]
    html = monta_pagina(indice, papeis, template)
    for m in MARCADORES:
        assert "{{" + m + "}}" not in html, f"marcador {m} não substituído"
    assert "RENT3" in html and "BOVA11" in html


def test_monta_pagina_marca_o_decil_atual_na_regua():
    template = open("src/distribuicao/template.html", encoding="utf-8").read()
    indice = {"ticker": "BOVA11", "decil": 7, "dist": 0.05, "media": 0.01, "base": 0.01,
              "excesso": 0.0, "freq_pos": 0.5, "episodios": 8, "n_dias": 100}
    html = monta_pagina(indice, [], template)
    # a régua tem 10 segmentos e exatamente um marcado como "aqui".
    assert html.count('class="seg aqui"') == 1
    # o segmento marcado carrega o número do decil atual.
    assert '<div class="seg aqui"><i>7</i></div>' in html
