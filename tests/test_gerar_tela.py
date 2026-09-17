"""
Testes da casca de publicação (`src/distribuicao/gerar_tela.py`) e da página estática.

O cálculo é testado em `tests/test_nucleo_*.py`. Aqui se verifica só o que sobra: que a pasta
publicada sai completa, que os dados vão para onde a página os procura, e que a página em si não
perdeu nenhum dos ganchos que o JavaScript preenche.

Nada aqui toca a rede: o resultado do pregão é construído à mão.

Comando: pytest tests/test_gerar_tela.py
"""

import json                                                 # leitura do arquivo publicado
import shutil                                               # descoberta do executável do Node
import subprocess                                           # verificação de sintaxe do JavaScript
from pathlib import Path                                    # caminhos

import pandas as pd                                         # montagem do resultado sintético
import pytest                                               # marcações e captura de erro

from distribuicao import gerar_tela
from distribuicao.nucleo.pipeline import RunResult, SCHEMA_VERSION

# Pasta com os arquivos versionados da página.
SITE = Path(__file__).resolve().parent.parent / "src" / "distribuicao" / "site"


def _merged_minimo():
    """Uma linha por papel, com as colunas que a publicação lê de fato."""
    return pd.DataFrame([
        {"Ticker": "PRIO3", "Subsetor": "Exploração", "Close": 47.77,
         "MMA50": 56.27, "%_to_MMA50": -15.12, "Z_to_MMA50": -2.31,
         "%_to_MMA10": -1.96, "Z_to_MMA10": -0.42,
         "avaliacao_fundamentalista": 31, "distortion_ranking": 34},
        {"Ticker": "ASAI3", "Subsetor": "Alimentar", "Close": 9.84,
         "MMA50": 9.10, "%_to_MMA50": 8.10, "Z_to_MMA50": 1.12,
         "%_to_MMA10": 4.50, "Z_to_MMA10": 1.05,
         "avaliacao_fundamentalista": 22, "distortion_ranking": 77},
    ])


def _run_result(tickers_ok=2, tickers_failed=0):
    """Resultado de pregão sintético, no formato que `publica` espera."""
    merged = _merged_minimo()
    sinais = pd.DataFrame([
        {"Ticker": "ASAI3", "Subsetor": "Alimentar", "Major->Long": 77, "%_to_MMA10": 4.5},
        {"Ticker": "PRIO3", "Subsetor": "Exploração", "Major->Long": 34, "%_to_MMA10": -1.96},
    ])
    return RunResult(
        schema_version=SCHEMA_VERSION,
        run_id="2026-09-17T21-30-00Z",
        generated_at="2026-09-17T21:30:00+00:00",
        robusta_version="13",
        input_universe=["PRIO3", "ASAI3"],
        summary={"tickers_ok": tickers_ok, "tickers_failed": tickers_failed,
                 "vol_media": 0.29, "vol_std": 0.01},
        technical_results=merged,
        fundamental_results=merged,
        merged_results=merged,
        portfolio_signals=sinais,
    )


# --- montagem da pasta publicada -------------------------------------------

def test_copia_pagina_leva_todos_os_arquivos(tmp_path):
    """Nenhum arquivo da página pode ficar para trás: falta de um vira página quebrada."""
    gerar_tela.copia_pagina(SITE, tmp_path)

    for relativo in gerar_tela.ARQUIVOS_DA_PAGINA:
        assert (tmp_path / relativo).exists(), f"faltou {relativo} na pasta publicada"


def test_publica_monta_pagina_e_dados(tmp_path):
    """A pasta publicada tem a página na raiz e os dados em `data/`."""
    gerar_tela.publica(_run_result(), SITE, tmp_path)

    # A página tem de estar na raiz da pasta publicada, senão o site responde 404.
    assert (tmp_path / "index.html").exists()
    assert (tmp_path / "ticker.html").exists()
    # Os dados ficam onde o JavaScript os procura (`fetch("./data/latest.json")`).
    assert (tmp_path / "data" / "latest.json").exists()
    assert (tmp_path / "data" / "latest.xlsx").exists()
    assert (tmp_path / "data" / "carteira.json").exists()


def test_publica_grava_json_no_contrato(tmp_path):
    """O arquivo publicado tem as chaves do contrato e os papéis indexados por nome."""
    gerar_tela.publica(_run_result(), SITE, tmp_path)

    payload = json.loads((tmp_path / "data" / "latest.json").read_text(encoding="utf-8"))

    assert {"schema_version", "run_id", "generated_at", "robusta_version",
            "input_universe", "summary", "portfolio_signals", "tickers",
            "warnings", "failed_tickers"} <= set(payload)
    assert set(payload["tickers"]) == {"PRIO3", "ASAI3"}
    # As duas leituras que a página mostra lado a lado.
    assert payload["tickers"]["PRIO3"]["pct_to_mma50"] == pytest.approx(-15.12)
    assert payload["tickers"]["PRIO3"]["z_to_mma50"] == pytest.approx(-2.31)


def test_publica_execucao_degenerada_nao_grava_a_pagina_de_dados(tmp_path):
    """Nenhum papel válido: levanta erro e não sobrescreve os dados anteriores."""
    with pytest.raises(RuntimeError):
        gerar_tela.publica(_run_result(tickers_ok=0, tickers_failed=5), SITE, tmp_path)

    assert not (tmp_path / "data" / "latest.json").exists()
    # O diagnóstico da execução ruim fica gravado, para quem for investigar.
    assert (tmp_path / "data" / "last_failed_run.json").exists()


# --- a página estática -----------------------------------------------------

def test_index_mostra_percentual_e_padronizada():
    html = (SITE / "index.html").read_text(encoding="utf-8")
    assert "pct_to_mma50" in html
    assert "z_to_mma50" in html


def test_ticker_tem_os_ganchos_que_o_javascript_preenche():
    html = (SITE / "ticker.html").read_text(encoding="utf-8")
    for gancho in ['id="tk-name"', 'id="tk-price"', 'id="fund-score"',
                   'id="fund-pct-mma50"', 'id="fund-z-mma50"', 'id="ruler"']:
        assert gancho in html, f"falta {gancho} em ticker.html"


def test_paginas_apontam_para_os_arquivos_de_apoio():
    for pagina in ("index.html", "ticker.html"):
        html = (SITE / pagina).read_text(encoding="utf-8")
        assert 'src="assets/app.js"' in html, pagina
        assert 'href="assets/app.css"' in html, pagina


def test_javascript_tem_sintaxe_valida():
    """`node --check` valida a sintaxe sem executar o arquivo."""
    if shutil.which("node") is None:
        pytest.skip("node não está no caminho de execução; sintaxe não verificada")

    resultado = subprocess.run(["node", "--check", str(SITE / "assets" / "app.js")],
                               capture_output=True, text=True)
    assert resultado.returncode == 0, resultado.stderr


def test_carteira_versionada_e_json_valido():
    carteira = json.loads((SITE / "carteira.json").read_text(encoding="utf-8"))
    assert isinstance(carteira["tickers"], list)
