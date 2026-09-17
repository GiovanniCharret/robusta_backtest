"""
Fixtures compartilhadas pelos testes portados do projeto irmão `robusta_market_analysis`.

Por que este arquivo existe: os testes do núcleo da tela (`tests/test_nucleo_*.py`) vieram de lá
junto com os dados sintéticos de `tests/fixtures/`, e lá esses dados eram servidos por um
`conftest.py`. Sem ele, cada arquivo de teste repetiria a leitura dos mesmos arquivos.

Os testes do laboratório (`src/robusta_ml/`) não usam nada daqui — eles constroem os próprios
dados em cada função, e continuam assim.
"""

from pathlib import Path                                    # caminhos dos arquivos de apoio

import pandas as pd                                         # leitura dos preços sintéticos
import pytest                                               # declaração das fixtures

from distribuicao.nucleo import config                       # limiares da peneira de qualidade

# Pasta com os dados sintéticos: preços, página do Fundamentus e exemplo de latest.json.
FIXTURES_DIR = Path(__file__).parent / "fixtures"

# Papéis cobertos pelos preços sintéticos (260 pregões cada, sem tocar a rede).
TICKERS_FIXTURE = ("PRIO3", "ASAI3", "LREN3")


def _carrega_ohlcv(ticker):
    """
    Lê um arquivo de preços sintéticos e devolve o DataFrame indexado por data.

    Por que existe como função separada: as duas fixtures abaixo precisam do mesmo carregamento, e
    o formato tem de ser idêntico ao que o download real entrega, senão o teste valida o formato
    errado.

    Entrada: ticker (o nome base, sem o sufixo da bolsa).
    Fase 1: montar o caminho do arquivo dentro da pasta de apoio.
    Fase 2: ler tratando a coluna de data como data e usando-a como índice.
    Saída: DataFrame com abertura, máxima, mínima, fechamento e quantidade negociada.
    """
    # Fase 1: caminho do arquivo do papel pedido.
    caminho = FIXTURES_DIR / f"ohlcv_{ticker}.csv"
    # Fase 2: leitura com a data virando índice, como o download entrega.
    return pd.read_csv(caminho, parse_dates=["Date"], index_col="Date")


@pytest.fixture
def ohlcv_fixtures():
    """Devolve {papel: DataFrame de preços} para os três papéis sintéticos."""
    return {ticker: _carrega_ohlcv(ticker) for ticker in TICKERS_FIXTURE}


@pytest.fixture
def qualidade_frouxa(monkeypatch):
    """
    Baixa a exigência de histórico da peneira de qualidade durante um teste.

    Por que existe: em produção a peneira exige 460 pregões, porque `Z_to_MMA200` precisa de 451.
    Os preços sintéticos têm 260, então todo teste que roda o caminho completo seria reprovado pela
    peneira e nunca chegaria ao que quer verificar. Abaixar só o mínimo de pregões mantém as outras
    três verificações (liquidez, preço parado e volatilidade impossível) ativas no teste.

    Entrada: nenhuma (o monkeypatch do pytest é injetado).
    Fase 1: trocar o mínimo de pregões por um valor que os dados sintéticos alcancem.
    Saída: o valor aplicado, para o teste poder conferir se quiser.
    """
    # Fase 1: 100 pregões cabe nos 260 das fixtures e ainda rejeita série curta de verdade.
    monkeypatch.setattr(config, "QUALIDADE_MIN_PREGOES", 100)
    return 100


@pytest.fixture
def fundamentus_html():
    """Devolve a página sintética do Fundamentus (papel PRIO3), como texto."""
    return (FIXTURES_DIR / "fundamentus_PRIO3.html").read_text(encoding="utf-8")
