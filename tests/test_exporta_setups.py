import pandas as pd
import pytest
from datetime import datetime

from robusta_ml.exporta_setups import COLUNAS_EXPORTADAS, monta_tabela, texto_proveniencia


def _aprovados(n=3, com_corte=True, extra=None):
    # Uma aba `aprovados` sintética, com todas as colunas que a exportação exige.
    linhas = []
    for i in range(n):
        linhas.append({
            "posicao_papel": i + 1, "ticker": f"AAA{i}", "horizonte": 3, "janela": 10 + i,
            "episodios": 40, "protecao": 0.86, "prot_lo": 0.72, "taxa_base": 0.50,
            "passa_barra": True, "corte": -1.5 if com_corte else float("nan"),
            "divisoes_usadas": 5, "divisoes_oferecidas": 5, "pregoes_medidos": 5000,
            "inicio_medido": "2006-03-01", "fim_medido": "2026-08-31",
            # Colunas que existem na planilha e NÃO devem ser exportadas.
            "ganho_pp": 0.36, "excesso": 0.01, "motivo": "", "n_escores": 6000,
        })
    d = pd.DataFrame(linhas)
    return d if extra is None else pd.concat([d, pd.DataFrame(extra)], ignore_index=True)


class TestMontaTabela:
    def test_exporta_apenas_as_colunas_fixadas_e_nesta_ordem(self):
        # A lista é fixada no módulo, e não deduzida da planilha, para que uma coluna nova no
        # laboratório não vaze para a publicação sem alguém decidir que ela deve ir.
        t, _ = monta_tabela(_aprovados())
        assert list(t.columns) == COLUNAS_EXPORTADAS
        # As colunas de trabalho do laboratório ficam de fora.
        for fora in ("ganho_pp", "excesso", "motivo", "n_escores"):
            assert fora not in t.columns

    def test_coluna_ausente_falha_aqui_e_nao_do_outro_lado(self):
        # Sem esta validação, a falta só apareceria como erro no meio de uma execução do GitHub
        # Actions, no outro repositório — o pior lugar possível para descobrir.
        d = _aprovados().drop(columns=["corte"])
        with pytest.raises(SystemExit) as erro:
            monta_tabela(d)
        assert "corte" in str(erro.value)

    def test_linhas_sem_corte_sao_descartadas_e_contadas(self):
        # Um setup sem corte não pode disparar nunca. Exportá-lo criaria a diferença invisível
        # entre "não disparou hoje" e "não pode disparar".
        d = _aprovados(2, extra=[{
            "posicao_papel": 9, "ticker": "SEM1", "horizonte": 3, "janela": 200,
            "episodios": 40, "protecao": 0.8, "prot_lo": 0.7, "taxa_base": 0.5,
            "passa_barra": True, "corte": float("nan"),
            "divisoes_usadas": 2, "divisoes_oferecidas": 3, "pregoes_medidos": 2138,
            "inicio_medido": "2018-01-02", "fim_medido": "2026-09-04",
            "ganho_pp": 0.3, "excesso": 0.01, "motivo": "escores insuficientes", "n_escores": 50,
        }])
        t, descartadas = monta_tabela(d)
        assert descartadas == 1
        assert "SEM1" not in set(t["ticker"])
        assert len(t) == 2

    def test_a_janela_de_tempo_medida_acompanha_cada_linha(self):
        # É a informação que separa uma taxa-base de oito anos de uma de vinte. Sem ela do lado de
        # lá, a página exibiria 60,4% e 53,0% como se fossem o mesmo tipo de número.
        t, _ = monta_tabela(_aprovados(1))
        for c in ("divisoes_usadas", "divisoes_oferecidas", "pregoes_medidos",
                  "inicio_medido", "fim_medido"):
            assert c in t.columns


class TestProveniencia:
    def test_registra_commit_data_e_contagens(self):
        t, descartadas = monta_tabela(_aprovados(3))
        texto = texto_proveniencia(t, descartadas, "abc1234", False,
                                   datetime(2026, 9, 7, 14, 30))
        assert "abc1234" in texto
        assert "07/09/2026" in texto
        assert "3 setups" in texto
        assert "3 papéis" in texto

    def test_avisa_quando_havia_alteracoes_nao_commitadas(self):
        # Um identificador de commit acompanhado de alterações locais NÃO identifica o código que
        # rodou. Omitir isso seria aparentar uma precisão que a proveniência não tem.
        t, d = monta_tabela(_aprovados(1))
        limpo = texto_proveniencia(t, d, "abc1234", False, datetime(2026, 9, 7))
        sujo = texto_proveniencia(t, d, "abc1234", True, datetime(2026, 9, 7))
        assert "limpa" in limpo
        assert "não commitadas" in sujo

    def test_diz_como_atualizar_o_arquivo(self):
        # A sincronização entre os dois repositórios é manual, e nada automático avisa da defasagem.
        # O arquivo precisa carregar a própria receita.
        t, d = monta_tabela(_aprovados(1))
        texto = texto_proveniencia(t, d, "abc1234", False, datetime(2026, 9, 7))
        assert "exporta_setups" in texto
        assert "rank_protecao --cortes" in texto
