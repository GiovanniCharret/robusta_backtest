"""
A exportação da quarta versão da tela: bancos e elétricas no decil 0, horizonte de 45 pregões.
"""
from datetime import datetime

from robusta_ml import config
from robusta_ml.setores_v4 import tabela_de_setores, texto_proveniencia


class TestHipoteseTravada:
    def test_sao_os_dezoito_papeis_do_teste_por_setor(self):
        # A v4 acompanha uma hipótese travada em 04/11/2026: mudar a lista depois de ver os pregões
        # seguintes desfaria o que o acompanhamento vale.
        assert len(config.SETORES_V4["Energia Elétrica"]) == 10
        assert len(config.SETORES_V4["Intermediários Financeiros"]) == 8
        assert config.SETORES_PERCENTIL == 0.10 and config.SETORES_HORIZONTE == 45

    def test_a_tabela_de_setores_tem_um_papel_por_linha(self):
        t = tabela_de_setores(config.SETORES_V4)
        assert list(t.columns) == ["ticker", "setor"]
        assert len(t) == t["ticker"].nunique() == 18
        assert t.set_index("ticker").loc["ITUB4", "setor"] == "Intermediários Financeiros"


class TestProveniencia:
    def test_diz_que_e_hipotese_em_observacao_e_de_onde_veio(self):
        # O aviso viaja junto dos números: a v4 é uma hipótese, não um achado.
        texto = texto_proveniencia(18, 162, "abc1234", False, datetime(2026, 11, 4, 20, 0))
        assert "hipótese em observação" in texto
        assert "abc1234" in texto and "04/11/2026" in texto
        assert "não sobreviveu à correção" in texto
