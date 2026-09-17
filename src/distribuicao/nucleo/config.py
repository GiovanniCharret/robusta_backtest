"""Configuracao central da tela: versao, janelas, caminhos e peneira.

Portado de `robusta/config.py` do projeto irmao `robusta_market_analysis`
(ver `planning/2026-09-17-alinhamento-distribuicao.md`). Tudo que e parametro
de metodologia (janelas de media movel, de volatilidade e de padronizacao)
vive aqui como constante e **nao deve ser alterado** sem pedido explicito.

Divergencias deliberadas em relacao ao projeto irmao, todas decididas pelo
usuario em 17 de setembro de 2026:
  - Precos ajustados por dividendos e desdobramentos (`auto_adjust=True` em
    `data.baixa_cotacoes_yahoo`).
  - Universo lido de `tickers.csv` (a lista que esta tela ja usava), nao do
    Excel `lista_tickers_liquidos.xlsx`.
  - Peneira de qualidade de dados (`qualidade_dados.avalia_qualidade`) antes
    de o papel entrar na analise.
  - A raspagem do Fundamentus nunca acontece na integracao automatica; ver
    `data.carrega_fundamentos`.
"""

from pathlib import Path

import pandas as pd
from pandas.tseries.offsets import BDay, MonthBegin

# --- Versao -----------------------------------------------------------------
# Fonte unica da versao (o `main.py` legado divergia entre "12.3.1" e "13").
VERSION = "13"

# --- Parametros de analise (metodologia - nao alterar) ----------------------
# Janelas das medias moveis aritmeticas, em dias.
MMA_WINDOWS = (9, 10, 26, 50, 150, 200)
# Janela da volatilidade anualizada, em dias.
VOL_WINDOW = 30
# Janela do desvio-padrao movel que padroniza a distancia ate a media
# (Z_to_MMA{n} = %_to_MMA{n} / desvio movel), em pregoes: um ano.
Z_WINDOW = 252
# Anos de historico de cotacoes baixados da Yahoo Finance.
HISTORICO_ANOS = 2

# --- Peneira de qualidade de dados (divergencia deliberada) -----------------
# Minimo de pregoes para o papel entrar. `Z_to_MMA200` exige 200 + 252 - 1 =
# 451 pregoes; abaixo disso a coluna que alimenta o ranking sai vazia. 460
# deixa uma folga pequena e ainda cabe nos 2 anos baixados (~495 pregoes).
QUALIDADE_MIN_PREGOES = 460
# Volume financeiro diario minimo, em milhoes de reais.
QUALIDADE_MIN_VOLUME_MM = 5.0
# Fracao maxima de pregoes com preco parado (fonte com buraco fabrica padrao).
QUALIDADE_MAX_FRACAO_PARADO = 0.15
# Volatilidade anual acima disto e impossivel para acao liquida: erro de fonte.
QUALIDADE_MAX_VOLATILIDADE = 1.0

# --- Caminhos ---------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
# Entradas Excel mantidas nesta fase do rebuild.
CAMINHO_LISTA_TICKERS = RAIZ / "tickers.csv"
CAMINHO_FUNDAMENTOS_CACHE = RAIZ / "all_ticker_financial_indicators.xlsx"
# Pasta publicada pelo GitHub Pages: pagina + dados.
PASTA_SAIDA = RAIZ / "saida"
# Arquivos estaticos da pagina (copiados para PASTA_SAIDA a cada execucao).
PASTA_SITE = RAIZ / "site"

# URL base do Fundamentus; concatena-se o ticker base (ex: "PRIO3").
FUNDAMENTUS_URL_BASE = "https://www.fundamentus.com.br/detalhes.php?papel="


def data_inicio_download(referencia=None):
    """Devolve a data de inicio do download de cotacoes: `referencia` menos
    `HISTORICO_ANOS` anos. Sem argumento, usa o instante atual."""
    referencia = pd.Timestamp(referencia) if referencia is not None else pd.Timestamp.now()
    return referencia - pd.DateOffset(years=HISTORICO_ANOS)


def eh_primeiro_dia_util_do_mes(data):
    """True se `data` for o primeiro dia util do seu mes.

    Replica a intencao do `first_day_alert` legado (que usa `BDay`, ou seja,
    considera apenas sabado/domingo, sem feriados). Corrige o bug do legado de
    comparar um timestamp com hora contra uma data: aqui a hora e descartada.
    """
    data = pd.Timestamp(data).normalize()
    primeiro_do_mes = MonthBegin().rollback(data)
    primeiro_dia_util = primeiro_do_mes + BDay(0)
    return bool(data == primeiro_dia_util)
