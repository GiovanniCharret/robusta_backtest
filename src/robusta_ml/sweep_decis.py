"""
Varredura do GRADIENTE DOS DECIS ao longo das janelas da média móvel aritmética.

Por que este módulo existe: a varredura anterior (`sweep_windows.py`) mediu o coeficiente de
determinação por janela e não achou nada — porque aquela métrica é cega para efeitos que vivem nas
caudas. O estudo de extremos (`extremos.py`) mostrou que o sinal está no **gradiente dos decis**: o
decil mais afastado para baixo rende acima da média do papel, e o mais afastado para cima rende
abaixo. Medindo esse gradiente em 84 combinações, 71 saíram positivas fora da amostra.

Este módulo faz com o gradiente o que `sweep_windows.py` fez com o coeficiente de determinação:
varre as janelas uma a uma e mostra **onde** o efeito é máximo e **se a curva é suave** (indício de
estrutura real) ou serrilhada (indício de ruído). Duas descobertas motivaram a varredura:
  - as janelas longas (90, 200) têm gradiente mais forte que as curtas (26, 50) — o contrário do
    que a leitura anterior sugeria, porque aquela olhava só o decil extremo isolado, onde a janela
    longa tem poucos dias e a estimativa fica ruidosa;
  - o gradiente cresce com o horizonte em todas as janelas.

O gradiente é a correlação de postos de Spearman entre o índice do decil e o retorno futuro médio,
com o sinal invertido para que **positivo signifique "decil mais negativo rende mais"**.

Mantém a mesma disciplina anti-vazamento do resto do projeto: cortes de decil calculados só no
treino, desvio-padrão móvel causal, e embargo igual ao horizonte entre treino e teste.
"""

from pathlib import Path                                    # caminhos de saída
import numpy as np                                          # arrays e NaN
import pandas as pd                                         # DataFrames do relatório
import matplotlib                                           # backend sem display
matplotlib.use("Agg")                                       # renderiza direto para arquivo
import matplotlib.pyplot as plt                             # curvas do gradiente
from scipy.stats import spearmanr                           # correlação de postos
from robusta_ml import config                               # fonte única dos parâmetros
from robusta_ml.data import load_prices                     # download (único ponto de rede)
from robusta_ml.target import add_forward_returns           # alvos ret_{h}d
from robusta_ml.features_mma import build_features          # distância até a média
from robusta_ml.ml_model import temporal_split              # split por fração
from robusta_ml.extremos import (add_dist_zscore, quantis_do_treino, atribui_faixa,
                                 divide_por_calendario)     # primitivas já testadas do estudo de caudas


def _gradiente(faixa, y, posicoes):
    """
    Gradiente dos decis numa fatia: correlação de postos entre índice do decil e retorno médio.

    Por que existe: é a estatística central deste módulo, e centralizá-la garante que treino e
    teste sejam medidos exatamente do mesmo jeito. O sinal é invertido de propósito para que
    **positivo signifique "decil mais negativo rende mais"** — a direção da hipótese.

    Entrada: faixa (Series com o decil de cada dia), y (Series de retorno futuro), posicoes
    (índices posicionais do conjunto a medir).
    Fase 1: retorno MÉDIO de cada decil dentro da fatia (é a curva que queremos resumir).
    Fase 2: com menos de três decis ocupados não há curva para medir → NaN.
    Fase 3: correlação de postos entre o índice do decil e esse retorno médio, com sinal invertido.
    Saída: float entre −1 e 1, ou NaN.
    """
    # Fase 1: média do retorno futuro por decil, dentro da fatia pedida.
    medias = y.iloc[posicoes].groupby(faixa.iloc[posicoes]).mean()
    # Fase 2: curva curta demais não tem gradiente interpretável.
    if len(medias) < 3:
        return float("nan")
    # Fase 3: correlação de postos entre decil e retorno; sinal invertido (ver docstring).
    rho, _p = spearmanr(medias.index.values, medias.values)
    # Saída: NaN vira NaN; caso contrário o gradiente com o sinal da hipótese.
    return float("nan") if np.isnan(rho) else -float(rho)


def sweep_gradiente(prices, windows, horizons, slope_lag, vol_lag, n_faixas,
                    test_frac=0.2, data_inicio_teste=None):
    """
    Varre as janelas medindo o gradiente dos decis em treino e teste, por horizonte.

    Por que existe: responder "em qual janela da média móvel o gradiente é máximo, e a curva ao
    longo das janelas é suave ou serrilhada?". Pura (sem rede nem disco), roda offline nos testes.

    Entrada: prices (OHLCV), windows (janelas a varrer), horizons, slope_lag, vol_lag (janela do
    desvio-padrão móvel que normaliza a distância), n_faixas (10 = decis), test_frac e
    data_inicio_teste (o segundo, quando dado, fixa a janela de teste por calendário).

    Fase 1: construir a distância até a média para TODAS as janelas de uma vez (uma chamada só a
            `build_features`, em vez de uma por janela — a mesma conta repetida centenas de vezes
            seria o gargalo da varredura), normalizar em escore padronizado e anexar os alvos.
    Fase 2: para cada janela e horizonte:
        2.1: limpar NaN (aquecimento da média e do desvio móvel, mais a cauda sem retorno futuro).
        2.2: dividir treino/teste com embargo igual ao horizonte (por data ou por fração).
        2.3: cortes de decil calculados SÓ no treino, aplicados aos dois conjuntos.
        2.4: medir o gradiente em treino e em teste, e o excesso do decil extremo sobre a média
             do próprio conjunto de teste (a outra métrica que vínhamos acompanhando).
    Saída: DataFrame com uma linha por (janela, horizonte).
    """
    # Fase 1: todas as janelas numa única construção de features (evita repetir a mesma conta).
    df, _feats = build_features(prices.copy(), list(windows), [0.0], [1], slope_lag)
    df = add_dist_zscore(df, list(windows), vol_lag)
    df = add_forward_returns(df, horizons)

    # Acumulador das linhas da varredura.
    linhas = []
    # Fase 2: cada janela, cada horizonte.
    for w in windows:
        # Coluna do escore padronizado desta janela.
        col_z = f"mma_dist_z_w{w}"
        for h in horizons:
            # Fase 2.1: só as duas colunas necessárias, sem NaN (aquecimento + cauda).
            d = df[[col_z, f"ret_{h}d"]].dropna().astype(float)
            # Amostra vazia (janela maior que o histórico): linha em branco, sem quebrar a varredura.
            if len(d) < 3 * n_faixas:
                linhas.append({"window": int(w), "horizonte": int(h), "grad_train": float("nan"),
                               "grad_test": float("nan"), "n_train": 0, "n_test": 0,
                               "excesso_decil0": float("nan")})
                continue
            # Fase 2.2: split com embargo = horizonte; por calendário quando comparamos papéis.
            if data_inicio_teste is not None:
                tr, te = divide_por_calendario(d.index, data_inicio_teste, embargo=h)
            else:
                tr, te = temporal_split(len(d), embargo=h, test_frac=test_frac)
            # Conjuntos vazios (corte fora do histórico do papel): linha em branco.
            if len(tr) == 0 or len(te) == 0:
                linhas.append({"window": int(w), "horizonte": int(h), "grad_train": float("nan"),
                               "grad_test": float("nan"), "n_train": len(tr), "n_test": len(te),
                               "excesso_decil0": float("nan")})
                continue
            # Fase 2.3: cortes de decil vindos SÓ do treino, aplicados a treino e teste.
            z = d[col_z]
            faixa = atribui_faixa(z, quantis_do_treino(z, tr, n_faixas))
            y = d[f"ret_{h}d"]
            # Fase 2.4: gradiente nos dois conjuntos.
            g_tr, g_te = _gradiente(faixa, y, tr), _gradiente(faixa, y, te)
            # Excesso do decil extremo sobre a média do próprio teste (a métrica anterior).
            no_extremo = te[(faixa.iloc[te] == 0).values]
            excesso = (float(y.iloc[no_extremo].mean()) - float(y.iloc[te].mean())
                       if len(no_extremo) else float("nan"))
            # Linha desta combinação.
            linhas.append({"window": int(w), "horizonte": int(h), "grad_train": g_tr,
                           "grad_test": g_te, "n_train": len(tr), "n_test": len(te),
                           "excesso_decil0": excesso})
    # Saída: uma linha por (janela, horizonte), ordenada para leitura.
    return pd.DataFrame(linhas).sort_values(["horizonte", "window"]).reset_index(drop=True)


# Legenda das colunas (convenção do projeto: documentar toda coluna de saída).
SWEEP_DECIS_DICIONARIO = [
    ("ticker", "Papel analisado. Cada um tem seus próprios cortes de decil, calculados no treino."),
    ("window", "Janela da média móvel aritmética varrida, um valor por linha."),
    ("horizonte", "Horizonte do retorno futuro, em dias (o alvo ret_{h}d)."),
    ("grad_test", "GRADIENTE DOS DECIS fora da amostra: correlação de postos entre o índice do decil "
                  "e o retorno futuro médio, com sinal invertido. POSITIVO = o decil mais afastado "
                  "para baixo rende mais, que é a direção da hipótese. É a métrica central."),
    ("grad_train", "O mesmo gradiente medido dentro da amostra (treino). Comparar com grad_test: se "
                   "o gradiente só existe no treino, é ilusão."),
    ("excesso_decil0", "Retorno médio do decil mais negativo MENOS o retorno médio de todo o teste. "
                       "É a métrica que vínhamos usando antes; mede só a ponta, não a curva inteira, "
                       "e por isso tem menos poder estatístico que o gradiente."),
    ("n_train / n_test", "Número de dias em cada conjunto, após remover aquecimento e cauda."),
]


def main() -> None:
    """
    I/O da varredura: baixa os papéis, varre as janelas e grava planilha + gráficos do gradiente.

    Por que existe: `sweep_gradiente` é pura; este invólucro isola o download e a escrita em disco.
    Roda os papéis de `config.EXTREMOS_TICKERS`, na mesma janela de calendário, para que a curva de
    um papel seja comparável à do outro.

    Fase 1: diretório de saída.
    Fase 2: por papel, baixar e varrer todas as janelas de `config.SWEEP_DECIS_WINDOWS`.
    Fase 3: empilhar, gravar a planilha e imprimir onde o gradiente é máximo.
    Fase 4: um gráfico por horizonte, com uma curva por papel — é ele que mostra se a relação com a
            janela é suave (estrutura) ou serrilhada (ruído).
    """
    # Fase 1: diretório de saída.
    out = Path(config.OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    janelas = config.SWEEP_DECIS_WINDOWS
    print(f"VARREDURA DO GRADIENTE DOS DECIS — {len(janelas)} janelas de {janelas[0]} a {janelas[-1]}")
    print(f"papéis: {', '.join(config.EXTREMOS_TICKERS)} | teste a partir de {config.EXTREMOS_INICIO_TESTE}")

    # Fase 2: varrer cada papel.
    partes = []
    for t in config.EXTREMOS_TICKERS:
        prices = load_prices(f"{t}{config.TICKER_SUFFIX}", config.EXTREMOS_PERIOD)
        tab = sweep_gradiente(prices, janelas, config.HORIZONS, config.SLOPE_LAG,
                              config.EXTREMOS_VOL_LAG, config.EXTREMOS_N_FAIXAS,
                              config.TEST_FRAC, config.EXTREMOS_INICIO_TESTE)
        tab.insert(0, "ticker", t)
        partes.append(tab)
        print(f"  {t}: {len(prices)} pregões varridos")
    # Fase 3: empilhar tudo.
    todos = pd.concat(partes, ignore_index=True)

    # Onde o gradiente é máximo, por horizonte — a pergunta que motivou a varredura.
    print(f"\n{'='*78}\nGRADIENTE MÉDIO ENTRE OS PAPÉIS, POR JANELA E HORIZONTE")
    for h in config.HORIZONS:
        s = todos[todos["horizonte"] == h]
        media = s.groupby("window")["grad_test"].mean()
        # Janela de gradiente máximo e a média em faixas largas, para ver a tendência.
        wmax = int(media.idxmax())
        print(f"\n  horizonte {h} dias — máximo em w={wmax} (gradiente {media.max():+.3f})")
        for lo, hi in ((3, 25), (26, 50), (51, 100), (101, 150), (151, 200)):
            faixa = media[(media.index >= lo) & (media.index <= hi)]
            if len(faixa):
                print(f"    janelas {lo:>3}–{hi:<3}: gradiente médio = {faixa.mean():+.3f}  "
                      f"| positivo em {int((faixa > 0).sum())}/{len(faixa)} janelas")
    # Proporção geral de gradientes positivos (o número que resume a varredura).
    val = todos["grad_test"].dropna()
    print(f"\n  no total: {int((val > 0).sum())}/{len(val)} combinações com gradiente positivo "
          f"({100 * (val > 0).mean():.1f}%)")

    # Gravar a planilha com a legenda.
    caminho = out / "sweep_decis.xlsx"
    with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
        todos.to_excel(writer, sheet_name="gradiente", index=False)
        todos.pivot_table(index="window", columns=["horizonte"], values="grad_test",
                          aggfunc="mean").to_excel(writer, sheet_name="media_por_janela")
        pd.DataFrame(SWEEP_DECIS_DICIONARIO, columns=["coluna", "descrição"]).to_excel(
            writer, sheet_name="dicionário", index=False)

    # Fase 4: um gráfico por horizonte — curva de cada papel mais a média entre eles.
    for h in config.HORIZONS:
        s = todos[todos["horizonte"] == h]
        fig, ax = plt.subplots(figsize=(12, 5))
        for t in config.EXTREMOS_TICKERS:
            st = s[s["ticker"] == t]
            ax.plot(st["window"], st["grad_test"], linewidth=0.9, alpha=0.55, label=t)
        media = s.groupby("window")["grad_test"].mean()
        ax.plot(media.index, media.values, linewidth=2.6, color="black", label="média")
        ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("janela da média móvel aritmética")
        ax.set_ylabel("gradiente dos decis (fora da amostra)")
        ax.set_title(f"Gradiente dos decis por janela — horizonte de {h} dias")
        ax.legend(ncol=4, fontsize=8)
        png = out / f"sweep_decis_{h}d.png"
        fig.savefig(png, dpi=120, bbox_inches="tight"); plt.close(fig)
        print(f"  gráfico salvo em {png}")

    # Leitura honesta da curva.
    print("\nComo ler: curva SUAVE ao longo das janelas indica estrutura (janelas vizinhas são quase "
          "a mesma informação, então devem dar resultados parecidos). Curva SERRILHADA indica ruído.")
    print(f"Planilha salva em {caminho}")


if __name__ == "__main__":
    # Executar a varredura quando chamado como script.
    main()
