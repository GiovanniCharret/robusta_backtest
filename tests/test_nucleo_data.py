"""Testes da Fase 2 - configuracao e IO (`robusta.config`, `robusta.data`).

Comando: pytest
"""

import pandas as pd
import yfinance
from yfinance.exceptions import YFRateLimitError

from distribuicao.nucleo import config, data


def test_eh_primeiro_dia_util_do_mes():
    # 2026-05-01 e sexta-feira -> e o primeiro dia util de maio.
    assert config.eh_primeiro_dia_util_do_mes("2026-05-01") is True
    assert config.eh_primeiro_dia_util_do_mes("2026-05-15") is False
    # 2026-02-01 cai num domingo -> o 1o dia util e 02/02 (segunda).
    assert config.eh_primeiro_dia_util_do_mes("2026-02-01") is False
    assert config.eh_primeiro_dia_util_do_mes("2026-02-02") is True
    # Mesmo com hora no timestamp, a comparacao deve funcionar (bug do legado).
    assert config.eh_primeiro_dia_util_do_mes("2026-05-01 14:30:00") is True


def test_data_inicio_download_recua_o_historico():
    inicio = config.data_inicio_download("2026-05-19")
    assert inicio == pd.Timestamp("2024-05-19")   # config.HISTORICO_ANOS = 2


def test_ler_lista_tickers():
    tickers = data.ler_lista_tickers()
    assert isinstance(tickers, list)
    assert len(tickers) > 0
    assert all(isinstance(t, str) for t in tickers)
    assert "ABEV3" in tickers  # primeiro ticker da planilha real


def test_valida_lista_tickers_sem_duplicatas_levanta_e_lista_repetidos():
    import pytest

    with pytest.raises(ValueError) as exc:
        data._valida_lista_tickers_sem_duplicatas(
            ["ABEV3", "PRIO3", "ABEV3", "LREN3", "PRIO3"]
        )

    msg = str(exc.value)
    assert "tickers.csv tem valores repetidos. Corrija" in msg
    assert "ABEV3" in msg and "PRIO3" in msg
    assert "LREN3" not in msg  # nao-duplicado nao aparece


def test_valida_lista_tickers_sem_duplicatas_passa_em_lista_limpa():
    data._valida_lista_tickers_sem_duplicatas(["ABEV3", "PRIO3", "LREN3"])


def test_ler_fundamentos_cache():
    df = data.ler_fundamentos_cache()
    assert "Ticker" in df.columns
    assert len(df) > 0


def test_carrega_fundamentos_nao_raspa_nem_no_primeiro_dia_util(tmp_path):
    """Regra desta tela: o calendario NAO dispara raspagem.

    La no projeto irmao o 1o dia util do mes raspava sozinho, e foi isso que
    derrubou a publicacao automatica dele (o Fundamentus bloqueia faixas de
    rede de datacenter). Aqui o cache manda, em qualquer data.
    """
    cache = tmp_path / "cache.xlsx"
    pd.DataFrame({"Ticker": ["ASAI3"], "ROIC": [9.0]}).to_excel(cache, index=False)

    def raspar_proibido():
        raise AssertionError("a execucao automatica nunca pode raspar")

    df = data.carrega_fundamentos("2026-05-01", raspar_proibido, caminho_cache=cache)

    assert list(df["Ticker"]) == ["ASAI3"]


def test_carrega_fundamentos_usa_cache_fora_do_primeiro_dia(tmp_path):
    cache = tmp_path / "cache.xlsx"
    pd.DataFrame({"Ticker": ["ASAI3"], "ROIC": [9.0]}).to_excel(cache, index=False)

    def raspar_proibido():
        raise AssertionError("nao deveria raspar sem pedido explicito")

    df = data.carrega_fundamentos("2026-05-15", raspar_proibido,
                                  caminho_cache=cache)

    assert list(df["Ticker"]) == ["ASAI3"]  # devolveu o cache, sem raspar


def test_carrega_fundamentos_forcar_raspagem_e_o_unico_caminho(tmp_path):
    """`forcar_raspagem=True` raspa mesmo com cache valido: e o modo manual."""
    cache = tmp_path / "cache.xlsx"
    pd.DataFrame({"Ticker": ["ASAI3"], "ROIC": [9.0]}).to_excel(cache, index=False)

    chamadas = []

    def raspar_fake():
        chamadas.append(True)
        return pd.DataFrame({"Ticker": ["PRIO3"], "ROIC": [18.5]})

    df = data.carrega_fundamentos("2026-05-15", raspar_fake,
                                  caminho_cache=cache, forcar_raspagem=True)

    assert chamadas == [True]                # raspou por ordem explicita
    assert list(df["Ticker"]) == ["PRIO3"]   # devolveu o novo, nao o cache


def test_carrega_fundamentos_cache_ausente_falha_cedo(tmp_path):
    """Sem cache, a execucao para com mensagem - nao publica pagina sem fundamentos."""
    import pytest

    def raspar_proibido():
        raise AssertionError("nao pode tentar raspar")

    with pytest.raises(RuntimeError) as exc:
        data.carrega_fundamentos("2026-05-15", raspar_proibido,
                                 caminho_cache=tmp_path / "nao_existe.xlsx")

    assert "--refresh-fundamentos" in str(exc.value)


def test_carrega_fundamentos_cache_vazio_falha_cedo(tmp_path):
    """Cache existente mas sem linhas tambem para a execucao."""
    import pytest

    cache = tmp_path / "cache.xlsx"
    pd.DataFrame().to_excel(cache, index=False)

    with pytest.raises(RuntimeError):
        data.carrega_fundamentos("2026-05-15", lambda: None, caminho_cache=cache)


def test_baixa_cotacoes_yahoo_sucesso(monkeypatch):
    esperado = pd.DataFrame({"Close": [1.0, 2.0]})
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: esperado)
    resultado = data.baixa_cotacoes_yahoo("PRIO3.SA")
    pd.testing.assert_frame_equal(resultado, esperado)


def test_baixa_cotacoes_yahoo_rate_limit_esgota_e_devolve_vazio(monkeypatch):
    """Rate-limit em todas as tentativas: tenta `tentativas` vezes, espera
    entre elas (sem dormir de verdade no teste) e devolve DataFrame vazio."""
    chamadas = {"download": 0, "sleep": 0}

    def download_que_sempre_falha(*a, **k):
        chamadas["download"] += 1
        raise YFRateLimitError()

    monkeypatch.setattr(yfinance, "download", download_que_sempre_falha)
    monkeypatch.setattr(data.time, "sleep", lambda s: chamadas.__setitem__("sleep", chamadas["sleep"] + 1))

    resultado = data.baixa_cotacoes_yahoo("PRIO3.SA", tentativas=3)

    assert resultado.empty
    assert chamadas["download"] == 3        # tentou 3 vezes
    assert chamadas["sleep"] == 2           # esperou entre as tentativas, nao apos a ultima


def test_baixa_cotacoes_repoe_a_coluna_de_fechamento_ajustado(monkeypatch):
    """Com `auto_adjust=True` o Yahoo nao devolve `Adj Close`, e o codigo
    portado calcula os niveis de suporte e resistencia justamente nela.

    Como o `Close` ja vem ajustado, a coluna e reposta como copia dele. Sem
    isso todo papel estoura dentro do `screener`, que engole a excecao, e a
    execucao morre paginas adiante com um erro sem relacao aparente.
    """
    bruto = pd.DataFrame({"Open": [1.0], "High": [2.0], "Low": [0.5],
                          "Close": [1.5], "Volume": [100]})
    monkeypatch.setattr(yfinance, "download", lambda *a, **kw: bruto.copy())

    df = data.baixa_cotacoes_yahoo("PRIO3.SA")

    assert "Adj Close" in df.columns
    assert df["Adj Close"].tolist() == df["Close"].tolist()


def test_baixa_cotacoes_download_vazio_nao_inventa_coluna(monkeypatch):
    """Download vazio continua vazio: quem chama decide o que fazer."""
    monkeypatch.setattr(yfinance, "download", lambda *a, **kw: pd.DataFrame())

    assert data.baixa_cotacoes_yahoo("XPTO3.SA").empty
