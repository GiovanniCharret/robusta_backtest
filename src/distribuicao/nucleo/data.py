"""Camada de IO do ROBUSTA: leitura dos Excel e chamadas de rede.

Concentra todo acesso externo (disco e internet) num so lugar. As fases de
analise (tecnica e fundamentalista) recebem dados ja carregados e nao falam
diretamente com a Yahoo Finance, com o Fundamentus ou com arquivos Excel.
"""

import logging
import time

import pandas as pd
import requests
import yfinance
from yfinance.exceptions import YFRateLimitError

from . import config

logger = logging.getLogger(__name__)

# Headers de navegador realista. O User-Agent antigo (Chrome 58, 2017) era
# facilmente sinalizavel por anti-bot, especialmente combinado com IPs de
# datacenter (GitHub Actions). Atualizado pra Chrome recente + Accept/
# Accept-Language equivalentes ao que um navegador real envia.
# Motivo: cron 2026-06-01 falhou com 3 runs sequenciais (scrape retornou
# 0 linhas) - ver planning/falha_cron.md.
_HEADERS_FUNDAMENTUS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
}


def ler_lista_tickers(caminho=None):
    """Le `tickers.csv` e devolve a lista de tickers base (sem sufixo `.SA`),
    ex: `["ABEV3", "ALOS3", ...]`.

    Esta e a unica fonte do universo analisado - nao ha override embutido.
    Divergencia deliberada do projeto irmao, que le um Excel: esta tela ja
    mantinha a lista em CSV, que o git versiona e mostra em diff."""
    caminho = caminho or config.CAMINHO_LISTA_TICKERS
    df = pd.read_csv(caminho).rename(columns={"tickers": "ticker"})
    tickers = df["ticker"].dropna().astype(str).tolist()
    _valida_lista_tickers_sem_duplicatas(tickers)
    return tickers


def _valida_lista_tickers_sem_duplicatas(tickers):
    """Falha se a lista de tickers contem valores repetidos.

    Tickers duplicados na entrada propagam para baixo (raspagem dupla do
    Fundamentus, linhas duplicadas no merge) e silenciosamente distorcem
    rankings. Esta validacao para a execucao na fonte.
    """
    serie = pd.Series(tickers)
    repetidos = serie[serie.duplicated(keep=False)].unique().tolist()
    if repetidos:
        raise ValueError(
            "tickers.csv tem valores repetidos. Corrija. "
            f"Tickers duplicados: {repetidos}"
        )


def ler_fundamentos_cache(caminho=None):
    """Le o Excel de fundamentos cacheados e devolve o DataFrame."""
    caminho = caminho or config.CAMINHO_FUNDAMENTOS_CACHE
    return pd.read_excel(caminho)


def baixa_cotacoes_yahoo(ticker_yf, data_inicio=None, tentativas=5):
    """Baixa o OHLCV diario de um ticker na Yahoo Finance.

    `ticker_yf` ja deve vir no formato Yahoo (ex: `"PRIO3.SA"`).
    `auto_adjust=True` (divergencia deliberada do projeto irmao): os precos
    vem corrigidos por dividendos e desdobramentos, senao um desdobramento
    antigo vira uma queda falsa e contamina a distancia ate a media.
    Em caso de rate-limit, tenta de novo com espera exponencial (2^n s).
    Devolve o DataFrame baixado; se esgotar as tentativas, devolve vazio.
    """
    if data_inicio is None:
        data_inicio = config.data_inicio_download()

    for tentativa in range(tentativas):
        try:
            baixado = yfinance.download(
                ticker_yf,
                progress=False,
                start=data_inicio,
                auto_adjust=True,
                multi_level_index=False,
            )
            return _repoe_fechamento_ajustado(baixado)
        except YFRateLimitError:
            if tentativa == tentativas - 1:
                break  # ultima tentativa: nao adianta esperar de novo
            espera = 2 ** tentativa
            logger.warning("Rate limit da Yahoo em %s; aguardando %ss",
                           ticker_yf, espera)
            time.sleep(espera)

    logger.error("Tentativas esgotadas ao baixar %s", ticker_yf)
    return pd.DataFrame()


def _repoe_fechamento_ajustado(df):
    """Repoe a coluna `Adj Close` como copia de `Close`.

    Por que existe: com `auto_adjust=True` a Yahoo entrega o fechamento ja
    ajustado em `Close` e **nao** manda `Adj Close`. O codigo portado calcula
    os niveis de suporte e resistencia (`*_by_mslf`) lendo `Adj Close`, entao
    sem esta reposicao todo papel estoura dentro do `screener`, que engole a
    excecao papel a papel - e a execucao morre paginas adiante, na
    fundamentalista, com um erro que nao aponta para a causa.

    Entrada: df (o que a Yahoo devolveu).
    Fase 1: DataFrame vazio volta como esta - quem chamou trata a falha.
    Fase 2: copiar `Close` para `Adj Close`, porque neste modo as duas sao a
            mesma serie ajustada.
    Saida: o mesmo DataFrame, com a coluna reposta.
    """
    # Fase 1: nada baixado, nada a repor.
    if df.empty:
        return df
    # Fase 2: no modo ajustado, fechamento e fechamento ajustado sao iguais.
    df["Adj Close"] = df["Close"]
    # Saida: pronto para as fases tecnicas.
    return df


def baixa_html_fundamentus(url):
    """Baixa o HTML cru de uma pagina de detalhes do Fundamentus."""
    resposta = requests.get(url, headers=_HEADERS_FUNDAMENTUS, timeout=20)
    resposta.raise_for_status()
    return resposta.text


def carrega_fundamentos(data_execucao, raspar_fn, caminho_cache=None,
                        forcar_raspagem=False):
    """Le o cache de fundamentos; so raspa o Fundamentus se mandarem.

    **Divergencia deliberada do projeto irmao, e a mais importante delas.** La
    a raspagem dispara sozinha no 1o dia util do mes. Isso quebrou a execucao
    automatica dele em junho de 2026: o Fundamentus bloqueia faixas de rede de
    datacenter, entao a raspagem falha dentro do GitHub Actions e derruba a
    publicacao inteira (`planning/falha_cron.md` do projeto irmao).

    Aqui a regra e outra: a integracao automatica **nunca raspa**. Ela le o
    Excel de cache versionado no repositorio. A raspagem acontece so quando
    alguem passa `forcar_raspagem=True` da propria maquina, e o cache novo e
    commitado depois.

    Entrada: data_execucao (mantida na assinatura por compatibilidade com o
    projeto irmao, hoje sem efeito), raspar_fn (injetado, para o teste nao
    depender do scraper), caminho_cache, forcar_raspagem.
    Fase 1: se mandaram raspar, raspa, grava o cache e devolve.
    Fase 2: senao, exige um cache utilizavel - ausente ou vazio falha cedo,
            com mensagem, em vez de publicar uma pagina sem fundamentos.
    Fase 3: le e devolve o cache.
    Saida: DataFrame de fundamentos crus.
    """
    caminho_cache = caminho_cache or config.CAMINHO_FUNDAMENTOS_CACHE

    if forcar_raspagem:
        logger.info("Raspando fundamentos e atualizando cache (forcado via flag)")
        df = raspar_fn()
        df.to_excel(caminho_cache, index=False)
        return df

    if (not caminho_cache.exists()) or _cache_vazio(caminho_cache):
        raise RuntimeError(
            f"Cache de fundamentos ausente ou vazio: {caminho_cache}. "
            "A execucao automatica nao raspa o Fundamentus (ele bloqueia IPs "
            "de datacenter). Rode com --refresh-fundamentos na sua maquina e "
            "commite o Excel atualizado."
        )

    logger.info("Carregando fundamentos do cache: %s", caminho_cache)
    return ler_fundamentos_cache(caminho_cache)


def _cache_vazio(caminho_cache):
    """True se o Excel de cache existir mas estiver sem dados (shape (0, 0))."""
    try:
        return pd.read_excel(caminho_cache).empty
    except Exception:
        return True
