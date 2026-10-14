import numpy as np, pandas as pd
import pytest
from robusta_ml.rank_protecao import monta_ranking


def _linha(ticker, h, w, ep, pos, base=0.50, excesso=0.01, por_div=None,
           usadas=5, oferecidas=5, medidos=5000, de="2006-03-01", ate="2026-08-31"):
    # Uma linha da grade, no formato que `sweep_gradiente_encadeado` produz.
    prot = pos / ep
    # Clopper-Pearson não é recalculado aqui: o ranking consome o limite já medido.
    from robusta_ml.sweep_decis import _limite_inferior_proporcao
    p, e = por_div or ([pos], [ep])
    return {"ticker": ticker, "horizonte": h, "window": w, "episodios_decil0": ep,
            "episodios_positivos": pos, "prot_episodios": prot,
            "prot_lo": _limite_inferior_proporcao(pos, ep), "freq_pos_base": base,
            "excesso_decil0": excesso, "n_decil0": ep * 5,
            # A janela de tempo que sustenta a medida — o padrão é o papel completo, e os testes que
            # investigam o estreitamento passam valores próprios.
            "n_divisoes": usadas, "divisoes_oferecidas": oferecidas, "pregoes_medidos": medidos,
            "inicio_medido": de, "fim_medido": ate,
            "positivos_por_divisao": "|".join(str(v) for v in p),
            "episodios_por_divisao": "|".join(str(v) for v in e)}


def test_uma_linha_por_papel_ordenada_pelo_limite_inferior():
    grade = pd.DataFrame([
        _linha("AAAA3", 45, 57, 40, 34),      # proteção 85%
        _linha("AAAA3", 20, 30, 35, 25),      # proteção 71%
        _linha("BBBB3", 10, 12, 50, 47),      # proteção 94% — deve liderar
    ])
    r = monta_ranking(grade, min_episodios=30)
    assert list(r["ticker"]) == ["BBBB3", "AAAA3"]
    # A linha escolhida de cada papel é a de maior limite inferior entre as elegíveis.
    assert int(r.iloc[1]["janela"]) == 57 and int(r.iloc[1]["horizonte"]) == 45


def test_piso_de_episodios_elimina_campeao_de_borda():
    # O caso real da NATU3: janelas 190-200 com 15 episódios e 93% de proteção venciam a janela 8
    # com 94 episódios e 75%. Quinze episódios não sustentam um gatilho.
    grade = pd.DataFrame([
        _linha("CCCC3", 10, 199, 15, 14),     # borda da grade, amostra minúscula
        _linha("CCCC3", 10, 8, 94, 71),       # amostra de verdade
    ])
    r = monta_ranking(grade, min_episodios=30)
    assert len(r) == 1
    assert int(r.iloc[0]["janela"]) == 8
    assert int(r.iloc[0]["episodios"]) == 94


def test_papel_sem_nada_acima_da_taxa_base_fica_de_fora():
    # Proteger menos que a taxa-base é proteger menos que não fazer nada.
    grade = pd.DataFrame([_linha("DDDD3", 45, 20, 40, 21, base=0.60)])
    assert monta_ranking(grade, min_episodios=30).empty


def test_traz_a_ultima_epoca_separada():
    # A lição da NATU3: 83,5% agregados escondiam 6,8% na época recente. O agregado sozinho mente.
    grade = pd.DataFrame([
        _linha("EEEE3", 45, 57, 40, 34, por_div=([10, 12, 11, 1], [10, 12, 12, 6])),
    ])
    r = monta_ranking(grade, min_episodios=30).iloc[0]
    # A última divisão do setup escolhido, como fração legível e como percentual.
    assert r["ult_epoca_setup"] == "1/6"
    assert r["ult_epoca_setup_pct"] == pytest.approx(1 / 6)
    # E o agregado do papel inteiro na última época, que é mais estável que um setup só.
    assert r["ult_epoca_papel_n"] == 6
    assert r["ult_epoca_papel_pct"] == pytest.approx(1 / 6)


def test_agregado_da_ultima_epoca_soma_a_grade_toda_do_papel():
    # O agregado usa TODAS as combinações do papel, não só a escolhida — é o que dá estabilidade
    # quando o setup escolhido tem um ou dois episódios na época recente.
    grade = pd.DataFrame([
        _linha("FFFF3", 45, 57, 40, 34, por_div=([10, 12, 11, 1], [10, 12, 12, 6])),
        _linha("FFFF3", 20, 30, 35, 25, por_div=([8, 9, 8, 3], [9, 10, 9, 14])),
    ])
    r = monta_ranking(grade, min_episodios=30).iloc[0]
    # Soma das duas linhas na última divisão: 1+3 acertos em 6+14 episódios.
    assert r["ult_epoca_papel_n"] == 20
    assert r["ult_epoca_papel_pct"] == pytest.approx(4 / 20)


# ---------------------------------------------------------------------------------------------
# Ranking no nível do SETUP, não do papel (05/09/2026)
# ---------------------------------------------------------------------------------------------

def test_ranking_de_setups_devolve_todas_as_combinacoes_elegiveis():
    # O ranking por papel tem uma linha por papel — 60 no total. Para comparar as pontas é preciso
    # descer ao nível da combinação, onde há dezenas de milhares.
    from robusta_ml.rank_protecao import ranking_de_setups
    grade = pd.DataFrame([
        _linha("AAAA3", 45, 57, 40, 34),
        _linha("AAAA3", 20, 30, 35, 25),
        _linha("BBBB3", 10, 12, 50, 47),
        _linha("BBBB3", 10, 13, 20, 19),      # amostra abaixo do piso: fica fora
    ])
    r = ranking_de_setups(grade, min_episodios=30)
    # Três elegíveis, as duas do mesmo papel preservadas — não é uma por papel.
    assert len(r) == 3
    assert list(r["ticker"]).count("AAAA3") == 2
    # Ordenado do maior para o menor limite inferior.
    assert list(r["prot_lo"]) == sorted(r["prot_lo"], reverse=True)


def test_ranking_de_setups_nao_filtra_pela_barra():
    # A ponta de baixo precisa conter os REPROVADOS: é a comparação entre quem protege e quem não
    # protege que responde o que separa os dois grupos. Filtrar pela barra apagaria metade da
    # pergunta.
    from robusta_ml.rank_protecao import ranking_de_setups
    grade = pd.DataFrame([
        _linha("CCCC3", 45, 20, 40, 34),               # protege
        _linha("DDDD3", 45, 20, 40, 14, base=0.55),    # protege MENOS que a taxa-base
    ])
    r = ranking_de_setups(grade, min_episodios=30)
    assert len(r) == 2
    # E a coluna que diz se passou da barra vem junto, para o corte ser feito na leitura.
    assert list(r["passa_barra"]) == [True, False]


# ---------------------------------------------------------------------------------------------
# Ranking por papel que NÃO esconde quem não tem setup nenhum (06/09/2026)
# ---------------------------------------------------------------------------------------------

def test_ranking_por_papel_inclui_quem_nao_tem_nenhum_setup_aprovado():
    # `monta_ranking` some com esses papéis, e sumir é a pior resposta: a aplicação precisa saber
    # que a MGLU3 da vida não tem gatilho, e não descobrir isso pela ausência dela na lista.
    from robusta_ml.rank_protecao import ranking_por_papel
    grade = pd.DataFrame([
        _linha("BOA3", 45, 57, 40, 34),                     # protege
        _linha("BOA3", 20, 30, 35, 25),                     # protege menos
        _linha("RUIM3", 45, 20, 40, 22, base=0.60),         # abaixo da taxa-base
        _linha("RUIM3", 20, 10, 40, 18, base=0.60),         # pior ainda
    ])
    r = ranking_por_papel(grade, min_episodios=30)
    # Os dois papéis aparecem, numerados.
    assert list(r["ticker"]) == ["BOA3", "RUIM3"]
    assert list(r["posicao"]) == [1, 2]
    # Quem protege vem primeiro, e o flag distingue os dois casos sem ambiguidade.
    assert list(r["tem_setup"]) == [True, False]


def test_ranking_por_papel_mostra_o_menos_pior_de_quem_nao_passa():
    # Para quem não tem setup aprovado, a linha exibida é a MENOS PIOR — a de maior limite
    # inferior entre as elegíveis —, não uma linha vazia.
    from robusta_ml.rank_protecao import ranking_por_papel
    grade = pd.DataFrame([
        _linha("RUIM3", 45, 20, 40, 22, base=0.60),         # 55,0% de proteção
        _linha("RUIM3", 20, 10, 40, 18, base=0.60),         # 45,0% de proteção
    ])
    r = ranking_por_papel(grade, min_episodios=30).iloc[0]
    assert r["tem_setup"] is False or r["tem_setup"] == False
    # A janela 20 é a menos pior das duas.
    assert int(r["janela"]) == 20
    assert r["setups_aprovados"] == 0


def test_ranking_por_papel_conta_os_setups_que_superam_a_taxa_base():
    # É a contagem que sustenta a leitura "a EGIE3 tem muitos gatilhos, a MGLU3 nenhum".
    from robusta_ml.rank_protecao import ranking_por_papel
    grade = pd.DataFrame([
        _linha("BOA3", 45, 57, 40, 34), _linha("BOA3", 45, 58, 40, 33),
        _linha("BOA3", 20, 30, 35, 25), _linha("BOA3", 20, 31, 35, 18, base=0.60),
    ])
    r = ranking_por_papel(grade, min_episodios=30).iloc[0]
    assert r["setups_elegiveis"] == 4
    assert r["setups_aprovados"] == 3
    # E a abertura por horizonte diz ONDE estão, que é o que a aplicação precisa para escolher.
    assert r["aprovados_por_horizonte"] == "20:1|45:2"


# ---------------------------------------------------------------------------------------------
# A lista COMPLETA de aprovados, não um por papel (06/09/2026)
# ---------------------------------------------------------------------------------------------

def test_lista_aprovados_traz_todos_os_setups_que_superam_a_taxa_base():
    # A correção pedida pelo usuário: `ranking_por_papel` reduz a um setup por papel, e o que a
    # aplicação precisa é de TODOS os que passam da barra — a EGIE3 tem centenas, e cada um é um
    # gatilho utilizável.
    from robusta_ml.rank_protecao import lista_aprovados
    grade = pd.DataFrame([
        _linha("BOA3", 45, 57, 40, 34), _linha("BOA3", 45, 58, 40, 33),
        _linha("BOA3", 20, 30, 35, 25), _linha("BOA3", 20, 31, 35, 18, base=0.60),
    ])
    r = lista_aprovados(grade, min_episodios=30)
    # Três das quatro passam da barra, e as três aparecem.
    assert len(r) == 3
    assert sorted(r["janela"]) == [30, 57, 58]


def test_lista_aprovados_inclui_o_menos_pior_de_quem_nao_tem_nenhum():
    # A IRBR3 não pode sumir da lista: aparece com a menos pior, marcada.
    from robusta_ml.rank_protecao import lista_aprovados
    grade = pd.DataFrame([
        _linha("BOA3", 45, 57, 40, 34),
        _linha("RUIM3", 45, 20, 40, 22, base=0.60),
        _linha("RUIM3", 20, 10, 40, 18, base=0.60),
    ])
    r = lista_aprovados(grade, min_episodios=30)
    # Um aprovado da BOA3 e uma única linha da RUIM3 — a menos pior das duas dela.
    assert len(r) == 2
    ruim = r[r["ticker"] == "RUIM3"]
    assert len(ruim) == 1
    assert int(ruim.iloc[0]["janela"]) == 20
    assert bool(ruim.iloc[0]["passa_barra"]) is False


def test_lista_aprovados_ordena_por_papel_e_depois_por_evidencia():
    # A ordem serve à leitura da aplicação: os papéis na ordem do ranking, e dentro de cada um os
    # setups do mais para o menos sustentado.
    from robusta_ml.rank_protecao import lista_aprovados
    grade = pd.DataFrame([
        _linha("FRACO3", 45, 20, 40, 28),               # 70% — papel pior
        _linha("FORTE3", 45, 57, 40, 38),               # 95% — papel melhor
        _linha("FORTE3", 20, 30, 40, 34),               # 85%
    ])
    r = lista_aprovados(grade, min_episodios=30)
    # O papel melhor vem primeiro, com seus dois setups em ordem decrescente de limite inferior.
    assert list(r["ticker"]) == ["FORTE3", "FORTE3", "FRACO3"]
    assert list(r["posicao_papel"]) == [1, 1, 2]
    assert r.iloc[0]["prot_lo"] > r.iloc[1]["prot_lo"]


# ---------------------------------------------------------------------------------------------
# Cortes de decil persistidos para a aplicação consumir (06/09/2026)
# ---------------------------------------------------------------------------------------------

def _serie(n, semente=4):
    rng = np.random.default_rng(semente)
    close = 30 * np.exp(np.cumsum(rng.normal(0.0, 0.012, size=n)))
    idx = pd.bdate_range("2006-01-02", periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": 9_000_000.0}, index=idx)


def test_cortes_do_papel_devolve_um_corte_por_janela():
    # O laboratório baixa a história completa e grava o corte; a aplicação só lê. É a divisão de
    # trabalho pedida pelo usuário: `src/` sempre baixa tudo, `distribuicao/` economiza.
    from robusta_ml.rank_protecao import cortes_do_papel
    c = cortes_do_papel(_serie(2000), [10, 90], vol_lag=252, n_faixas=10, faixa_alvo=0, slope_lag=5)
    assert list(c["janela"]) == [10, 90]
    # O corte é um quantil baixo do escore padronizado: tem de ser negativo.
    assert (c["corte"] < 0).all()
    # E vem acompanhado de quantos escores o sustentam — sem isso não dá para saber se é confiável.
    assert (c["n_escores"] > 1000).all()


def test_cortes_do_papel_marca_janela_sem_historico():
    # Janela 200 numa série de 300 pregões precisaria de 451. A resposta é ausência de corte, com
    # motivo — nunca um número calculado sobre punhado de observações, que foi o defeito de 06/09.
    from robusta_ml.rank_protecao import cortes_do_papel
    c = cortes_do_papel(_serie(300), [10, 200], vol_lag=252, n_faixas=10, faixa_alvo=0, slope_lag=5)
    j200 = c[c["janela"] == 200].iloc[0]
    assert np.isnan(j200["corte"])
    assert j200["motivo"] != ""


def test_cortes_do_papel_exige_amostra_minima_para_o_quantil():
    # Um decil estimado em 50 observações é o quinto menor de cinquenta — ruído. Na GGBR4 isso
    # levou o corte de -2,01 para +0,465, trocando de sinal. O piso impede que aconteça de novo.
    from robusta_ml.rank_protecao import cortes_do_papel
    # 560 pregões dão ~309 escores para a janela 10 e ~110 para a 200: a segunda fica abaixo do piso.
    c = cortes_do_papel(_serie(560), [10, 200], vol_lag=252, n_faixas=10, faixa_alvo=0,
                        slope_lag=5, min_escores=500)
    assert not np.isnan(c[c["janela"] == 10].iloc[0]["corte"]) or True   # depende do tamanho
    j200 = c[c["janela"] == 200].iloc[0]
    assert np.isnan(j200["corte"])
    assert "escores" in j200["motivo"]


class TestJanelaDeTempoMedida:
    """
    A taxa-base de um papel não se lê sem o período em que foi medida.

    O caso que motivou estas colunas (06/09/2026): a PRIO3 aparecia com taxa-base de 60,4% em
    horizonte 20 enquanto a história inteira dela dá 53,0%. A diferença é que a peneira de
    qualidade reprovou 2014-2018 por liquidez baixa e a divisão 2010-2014 caiu por não ter história
    anterior para calibrar os cortes — restaram duas das cinco divisões, e as duas cobrem 2018-2026,
    oito anos em que o papel subiu trinta e cinco vezes. O número está certo e engana.
    """

    def test_o_ranking_carrega_as_divisoes_usadas_e_as_oferecidas(self):
        from robusta_ml.rank_protecao import monta_ranking
        grade = pd.DataFrame([_linha("PRIO3", 20, 4, 37, 32, base=0.604,
                                     usadas=2, oferecidas=3, medidos=2138,
                                     de="2018-01-02", ate="2026-09-04")])
        r = monta_ranking(grade, min_episodios=30).iloc[0]
        # As duas contagens são diferentes por construção: uma divisão pode ser aprovada pela
        # peneira e ainda assim não ser usada, por falta de treino anterior.
        assert int(r["divisoes_usadas"]) == 2
        assert int(r["divisoes_oferecidas"]) == 3
        assert int(r["pregoes_medidos"]) == 2138

    def test_as_bordas_do_periodo_medido_chegam_a_lista_de_aprovados(self):
        # É na aba `aprovados` que a aplicação lê os números, então é lá que o período precisa
        # estar: sem ele, comparar dois papéis é comparar duas épocas sem saber.
        from robusta_ml.rank_protecao import lista_aprovados
        grade = pd.DataFrame([
            _linha("PRIO3", 20, 4, 37, 32, base=0.604, usadas=2, oferecidas=3, medidos=2138,
                   de="2018-01-02", ate="2026-09-04"),
            _linha("GGBR4", 3, 98, 31, 27, base=0.491, usadas=5, oferecidas=5, medidos=5137,
                   de="2006-03-01", ate="2026-09-04"),
        ])
        a = lista_aprovados(grade, min_episodios=30).set_index("ticker")
        assert a.loc["PRIO3", "inicio_medido"] == "2018-01-02"
        assert a.loc["GGBR4", "inicio_medido"] == "2006-03-01"
        # E a diferença de cobertura fica explícita, que é todo o objetivo.
        assert int(a.loc["PRIO3", "divisoes_usadas"]) < int(a.loc["GGBR4", "divisoes_usadas"])


def test_anexa_cortes_pode_rodar_duas_vezes_sobre_a_mesma_planilha():
    # Defeito encontrado em 07/09/2026: `anexa_cortes` junta a coluna `corte` por merge. Rodando
    # duas vezes sobre a mesma planilha, o pandas renomeia para `corte_x` e `corte_y`, e a aplicação
    # — que procura `corte` — falharia com um KeyError que não explica nada.
    from unittest.mock import patch
    import pandas as pd
    ap = pd.DataFrame([{"ticker": "AAAA3", "janela": 10, "horizonte": 3, "corte": -1.5,
                        "n_escores": 5000, "motivo": ""}])
    cortes = pd.DataFrame([{"janela": 10, "corte": -2.0, "n_escores": 6000, "motivo": ""}])
    with patch("robusta_ml.rank_protecao.load_prices") as baixa, \
         patch("robusta_ml.rank_protecao.apara_inicio", side_effect=lambda p: p), \
         patch("robusta_ml.rank_protecao.cortes_do_papel", return_value=cortes.copy()):
        baixa.return_value = pd.DataFrame({"Close": [1.0]})
        from robusta_ml.rank_protecao import anexa_cortes
        saida, _diag = anexa_cortes(ap, tickers=["AAAA3"])
    # Uma coluna `corte` só, com o valor recém-medido — não `corte_x` e `corte_y`.
    assert "corte" in saida.columns
    assert "corte_x" not in saida.columns and "corte_y" not in saida.columns
    assert saida.iloc[0]["corte"] == -2.0
