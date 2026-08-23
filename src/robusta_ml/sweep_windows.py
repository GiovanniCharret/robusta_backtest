"""
Experimento didático: VARREDURA das janelas de mma (uma a uma) para checar se ALGUMA escapa do R²≈0.

Por que este módulo existe: o resultado honesto central do projeto é que a mma sozinha não cria
edge (R²_teste ≈ 0). Mas isso foi verificado só nas janelas [10,26,50,200]. A pergunta natural é:
"e se varrermos [3..200] inteiro — alguma janela dá resultado longe de zero?". Não dá para jogar
todas num modelo só (janelas vizinhas são ~99% correlacionadas; a poda de VIF colapsaria), então
a resposta cientificamente limpa é uma VARREDURA: um modelo por janela, coletando o R²_teste de
cada uma e olhando a DISTRIBUIÇÃO ao longo de w.

Por janela mede DOIS modelos sobre exatamente o mesmo split anti-vazamento:
  - OLS (linear) — obtido chamando o próprio `run_pipeline(prices, windows=[w], …)`, ou seja, o
    número sai da função canônica já testada (mesmo embargo/poda/padronização).
  - DecisionTreeRegressor raso (`viz.surrogate_tree`) — a árvore particiona a dist para prever o
    retorno contínuo; nunca tivemos o R²_teste dela medido, então é informação nova.

CUIDADO com teste múltiplo: R²_teste de ruído puro se espalha em torno de 0, então ~metade das
janelas passar de 0 é esperado por acaso. Edge real seria a MELHOR janela destoar de verdade E ser
a mesma nos vários horizontes — pico solitário num horizonte só é ruído. O resumo enquadra isso.

Roda só para GGBR4 (config.TICKER), single ticker.
"""

from pathlib import Path                                    # caminhos de saída
import numpy as np                                          # NaN e arrays
import pandas as pd                                         # DataFrames do relatório
import matplotlib                                           # backend sem display para PNG
matplotlib.use("Agg")                                       # renderiza direto para arquivo
import matplotlib.pyplot as plt                             # gráfico R²×janela
from sklearn.metrics import r2_score                        # R² não-clampado (mesma fórmula do evaluate)
from robusta_ml import config                               # fonte única dos parâmetros
from robusta_ml.data import load_prices                     # download (único ponto de rede)
from robusta_ml.target import add_forward_returns           # alvos ret_{h}d
from robusta_ml.features_mma import build_features          # features de mma (mesmas do pipeline)
from robusta_ml.ml_model import temporal_split             # split temporal (mesmo embargo do OLS)
from robusta_ml.viz import surrogate_tree                   # o DecisionTreeRegressor raso (2º modelo)
from robusta_ml.run_mma_ml import run_pipeline              # OLS canônico por janela (reuso, não reimplemento)


def _tree_r2_por_horizonte(prices, w, tols, persists, horizons, slope_lag, test_frac, tree_max_depth):
    """
    R²_teste (e treino) de uma DecisionTreeRegressor rasa, por horizonte, para a janela w.

    Por que existe: o `run_pipeline` dá o R² do OLS, mas não o da árvore; esta função reconstrói
    as features da janela e refaz o MESMO split temporal (embargo=h) para ajustar a árvore no
    treino e medir o R² fora-da-amostra — garantindo que OLS e árvore vejam o mesmo recorte.
    (Convenção do projeto: a árvore recebe TODAS as features da janela, sem poda de VIF, porque
    ela lida bem com colinearidade — igual ao surrogate do run_mma_ml.)

    Entrada: prices (OHLCV), w (janela), grades da mma, horizons, slope_lag, test_frac, profundidade.
    Fase 1: construir features SÓ da janela w + alvos ret_{h}d.
    Fase 2: por horizonte, limpar NaN, refazer o split (embargo=h), ajustar a árvore no treino e
            medir R² treino/teste com r2_score (não-clampado). Guardar NaN se não houver amostra.
    Saída: dict[h] → (tree_r2_train, tree_r2_test).
    """
    # Fase 1: features da janela w + retornos futuros (mesma construção do pipeline).
    df, feats = build_features(prices.copy(), [w], tols, persists, slope_lag)
    df = add_forward_returns(df, horizons)
    # Acumulador dos R² da árvore por horizonte.
    saida = {}
    # Fase 2: cada horizonte, isoladamente.
    for h in horizons:
        # Limpar NaN (warm-up da média + cauda sem retorno) e reindexar.
        d = df[feats + [f"ret_{h}d"]].dropna().reset_index(drop=True).astype(float)
        # Refazer o mesmo split temporal do OLS (embargo = h).
        tr, te = temporal_split(len(d), embargo=h, test_frac=test_frac)
        # Guarda: se treino ou teste ficou vazio (janela grande demais para o histórico), NaN.
        if len(tr) == 0 or len(te) == 0:
            saida[h] = (float("nan"), float("nan"))
            continue
        # Ajustar a árvore rasa no treino (todas as features da janela → retorno).
        tree = surrogate_tree(d[feats].iloc[tr], d[f"ret_{h}d"].iloc[tr], max_depth=tree_max_depth)
        # R² treino e teste com a MESMA fórmula não-clampada do evaluate (r2_score do sklearn).
        r2_tr = float(r2_score(d[f"ret_{h}d"].iloc[tr], tree.predict(d[feats].iloc[tr])))
        r2_te = float(r2_score(d[f"ret_{h}d"].iloc[te], tree.predict(d[feats].iloc[te])))
        # Guardar o par (treino, teste) deste horizonte.
        saida[h] = (r2_tr, r2_te)
    # Saída: dict por horizonte.
    return saida


def sweep_mma_windows(prices, windows, tols, persists, horizons, slope_lag,
                      min_events, test_frac, vif_threshold, standardize_dummies,
                      tree_max_depth=3):
    """
    Varre `windows` uma a uma, medindo OLS e árvore por janela, e devolve uma tabela por horizonte.

    Por que existe: responder "alguma janela de mma escapa do R²≈0?" sem cair na multicolinearidade
    de empilhar janelas vizinhas. Pura (sem rede/disco): roda offline com preços sintéticos.

    Entrada: prices (OHLCV), windows (lista de janelas a varrer), demais grades/limiares do
    run_pipeline, tree_max_depth (profundidade da árvore por janela).
    Fase 1: para cada janela w:
        1.1: rodar `run_pipeline(prices, [w], …)` → R² do OLS por horizonte (função canônica).
        1.2: medir o R² da árvore por horizonte (`_tree_r2_por_horizonte`, mesmo split).
        1.3: montar uma linha (w, R² dos dois modelos, tamanhos, nº de features) por horizonte.
             Se o pipeline falhar para a janela (amostra curta demais), linha com NaN.
    Fase 2: empilhar as linhas por horizonte em DataFrames (uma linha por janela).
    Saída: dict[int, DataFrame] — por horizonte, colunas window, ols_r2_train/test,
    tree_r2_train/test, n_train, n_test, n_features (ordenadas por janela).
    """
    # Acumulador: por horizonte, uma lista de linhas (dicts).
    linhas = {h: [] for h in horizons}
    # Fase 1: varrer cada janela.
    for w in windows:
        try:
            # 1.1: OLS canônico só com a janela w (reuso do pipeline testado).
            rep = run_pipeline(prices, [w], tols, persists, horizons, slope_lag,
                               min_events, test_frac, vif_threshold, standardize_dummies)
            # 1.2: R² da árvore por horizonte (mesmo split).
            tree = _tree_r2_por_horizonte(prices, w, tols, persists, horizons,
                                          slope_lag, test_frac, tree_max_depth)
            # 1.3: montar a linha de cada horizonte.
            for h in horizons:
                r = rep[h]
                linhas[h].append({
                    "window": w,
                    "ols_r2_train": r["r2_train"], "ols_r2_test": r["r2_test"],
                    "tree_r2_train": tree[h][0], "tree_r2_test": tree[h][1],
                    "n_train": r["n_train"], "n_test": r["n_test"],
                    "n_features": len(r["coefs"]) - 1,   # exclui a constante/intercepto
                })
        except Exception:
            # Janela problemática (ex.: amostra curta demais): registrar linha com NaN e seguir.
            for h in horizons:
                linhas[h].append({
                    "window": w, "ols_r2_train": float("nan"), "ols_r2_test": float("nan"),
                    "tree_r2_train": float("nan"), "tree_r2_test": float("nan"),
                    "n_train": 0, "n_test": 0, "n_features": 0,
                })
    # Fase 2 e Saída: um DataFrame por horizonte (ordenado por janela).
    return {h: pd.DataFrame(linhas[h]).sort_values("window").reset_index(drop=True)
            for h in horizons}


# Legenda das colunas das abas por horizonte (convenção do projeto: documentar toda coluna de saída).
SWEEP_DICIONARIO = [
    ("window", "Janela da mma testada isoladamente (um modelo por janela)."),
    ("ols_r2_train", "R² DENTRO da amostra do OLS (linear) só com as features desta janela."),
    ("ols_r2_test", "R² FORA da amostra do OLS (não-clampado). É o número honesto: 0 = empata com "
                    "a média; <0 = pior; >0 = sinal. Espalha em torno de 0 se não há edge."),
    ("tree_r2_train", "R² DENTRO da amostra da DecisionTreeRegressor rasa (particiona a dist)."),
    ("tree_r2_test", "R² FORA da amostra da árvore (não-clampado). Comparar com ols_r2_test."),
    ("n_train", "Nº de dias no treino desta janela (após dropna e embargo=h)."),
    ("n_test", "Nº de dias no teste (janela recente)."),
    ("n_features", "Nº de features do OLS desta janela (após podas de colinearidade)."),
]


def main() -> None:
    """
    I/O da varredura: baixa GGBR4 real, varre as janelas e grava xlsx + PNGs + resumo no console.

    Por que existe: `sweep_mma_windows` é pura; este shell isola o download (yfinance) e a
    escrita em disco. Roda só para config.TICKER (GGBR4).

    Fase 1: diretório de saída + download de GGBR4.
    Fase 2: rodar a varredura sobre config.SWEEP_WINDOWS.
    Fase 3: por horizonte, imprimir o resumo (com o enquadramento de teste múltiplo), gravar a
            aba da tabela + resumo + dicionário, e salvar o PNG R²_teste × janela (linha em 0).
    """
    # Fase 1: diretório de saída e download de GGBR4 (único ponto de rede).
    out = Path(config.OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    prices = load_prices(f"{config.TICKER}{config.TICKER_SUFFIX}", config.PERIOD)
    # Fase 2: varredura sobre todas as janelas configuradas.
    res = sweep_mma_windows(prices, config.SWEEP_WINDOWS, config.TOLS, config.PERSISTS,
                            config.HORIZONS, config.SLOPE_LAG, config.MIN_EVENTS,
                            config.TEST_FRAC, config.VIF_THRESHOLD, config.STANDARDIZE_DUMMIES,
                            config.SWEEP_TREE_MAX_DEPTH)

    # Cabeçalho no console.
    print(f"VARREDURA DE JANELAS mma — {config.TICKER} "
          f"({len(config.SWEEP_WINDOWS)} janelas de {config.SWEEP_WINDOWS[0]} a {config.SWEEP_WINDOWS[-1]})")
    # Acumulador das linhas do resumo (uma por horizonte).
    resumo = []
    # Fase 3: por horizonte, resumo + planilha + gráfico.
    with pd.ExcelWriter(out / f"sweep_windows_{config.TICKER}.xlsx", engine="openpyxl") as writer:
        for h in config.HORIZONS:
            df = res[h]
            # Melhor janela do OLS e da árvore (maior R²_teste), ignorando NaN.
            ols_best = df.loc[df["ols_r2_test"].idxmax()] if df["ols_r2_test"].notna().any() else None
            tree_best = df.loc[df["tree_r2_test"].idxmax()] if df["tree_r2_test"].notna().any() else None
            # Quantas janelas passam de 0 em cada modelo (para o enquadramento de teste múltiplo).
            n_val = int(df["ols_r2_test"].notna().sum())
            ols_pos = int((df["ols_r2_test"] > 0).sum())
            tree_pos = int((df["tree_r2_test"] > 0).sum())
            # Impressão do horizonte.
            print(f"\n[h={h}d] {n_val} janelas válidas")
            if ols_best is not None:
                print(f"  OLS : melhor R²_teste={ols_best['ols_r2_test']:.4f} na janela "
                      f"w={int(ols_best['window'])} | média={df['ols_r2_test'].mean():.4f} | "
                      f"{ols_pos}/{n_val} janelas com R²_teste>0")
            if tree_best is not None:
                print(f"  Árvore: melhor R²_teste={tree_best['tree_r2_test']:.4f} na janela "
                      f"w={int(tree_best['window'])} | média={df['tree_r2_test'].mean():.4f} | "
                      f"{tree_pos}/{n_val} janelas com R²_teste>0")
            # Gravar a tabela deste horizonte.
            df.to_excel(writer, sheet_name=f"h{h}d", index=False)
            # Linha do resumo agregado deste horizonte.
            resumo.append({
                "horizonte": f"{h}d", "janelas_validas": n_val,
                "ols_test_max": None if ols_best is None else ols_best["ols_r2_test"],
                "ols_test_argmax_w": None if ols_best is None else int(ols_best["window"]),
                "ols_test_media": df["ols_r2_test"].mean(), "ols_janelas_pos": ols_pos,
                "tree_test_max": None if tree_best is None else tree_best["tree_r2_test"],
                "tree_test_argmax_w": None if tree_best is None else int(tree_best["window"]),
                "tree_test_media": df["tree_r2_test"].mean(), "tree_janelas_pos": tree_pos,
            })
            # Gráfico R²_teste × janela (OLS e árvore), com a linha de referência em 0.
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(df["window"], df["ols_r2_test"], label="OLS", linewidth=1.2)
            ax.plot(df["window"], df["tree_r2_test"], label="DecisionTreeRegressor", linewidth=1.2)
            ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")   # empata com a média
            ax.set_xlabel("janela da mma (w)"); ax.set_ylabel("R²_teste (fora da amostra)")
            ax.set_title(f"{config.TICKER} — R²_teste por janela de mma (h={h}d)")
            ax.legend()
            png = out / f"sweep_windows_{config.TICKER}_{h}d.png"
            fig.savefig(png, dpi=120, bbox_inches="tight"); plt.close(fig)
            print(f"  gráfico salvo em {png}")
        # Aba resumo + dicionário (legenda das colunas das abas por horizonte).
        pd.DataFrame(resumo).to_excel(writer, sheet_name="resumo", index=False)
        pd.DataFrame(SWEEP_DICIONARIO, columns=["coluna", "descrição"]).to_excel(
            writer, sheet_name="dicionário", index=False)
    # Enquadramento do teste múltiplo (para não superinterpretar a melhor janela).
    print("\nNota: R²_teste de ruído se espalha em torno de 0, então ~metade das janelas passar de "
          "0 é esperado. Edge real = a MELHOR janela destoar E ser a mesma nos 3 horizontes.")
    print(f"Relatório salvo em {out}/sweep_windows_{config.TICKER}.xlsx")


if __name__ == "__main__":
    # Executar a varredura (download + relatório) quando chamado como script.
    main()
