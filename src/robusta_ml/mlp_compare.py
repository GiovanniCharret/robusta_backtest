"""
Experimento didático: OLS (linear) vs. rede neural (MLP) sobre as MESMAS features de mma.

Por que este módulo existe (separado de ml_model.py e run_mma_ml.py): o rebuild usa OLS por ser
interpretável; este arquivo responde à pergunta de estudo "e se, no lugar da OLS, entrasse uma
rede neural pequena?". Para a comparação ser HONESTA, os dois modelos precisam ver exatamente o
mesmo split temporal, a mesma padronização (estatísticas só do treino) e o mesmo embargo=h — por
isso aqui NÃO se reimplementa nada disso: reusam-se as funções puras já testadas de ml_model,
features_mma, target e collinearity. A única coisa que muda entre os dois números é o modelo.

Espelha `run_pipeline` (1 ticker, sem pooling): mesmas Fases de features → limpeza → split →
poda de colinearidade (só treino) → padronização (só treino). No fim de cada horizonte, ajusta
OLS e MLP no mesmo treino padronizado e mede o R² fora-da-amostra (não-clampado, pode ser
negativo) dos dois. Rodado só para GGBR4 (config.TICKER), como pedido.
"""

from pathlib import Path                                    # caminhos de saída do relatório
import numpy as np                                          # arrays e R² manual
import pandas as pd                                         # DataFrame do relatório
from sklearn.neural_network import MLPRegressor             # a rede neural (multi-layer perceptron)
from robusta_ml import config                               # fonte única dos parâmetros
from robusta_ml.data import load_prices                     # download (único ponto de rede)
from robusta_ml.target import add_forward_returns           # alvos ret_{h}d
from robusta_ml.features_mma import build_features          # features de mma (mesmas do pipeline)
from robusta_ml.collinearity import drop_near_constant, prune_by_vif   # podas (só no treino)
from robusta_ml.ml_model import temporal_split, standardize, fit_ols, evaluate  # split/padronização/OLS


def _r2(y_true, y_pred) -> float:
    """
    R² não-clampado (1 − SQ_resíduos/SQ_total), a MESMA fórmula honesta de `evaluate`.

    Por que existe: a rede (MLP) não vem de statsmodels, então precisa de um R² calculado à mão;
    para a comparação com a OLS ser justa, esse R² usa a fórmula idêntica à de `evaluate`
    (pode ser negativo: 0 = empata com prever a média; <0 = pior que a média).

    Entrada: y_true (array do retorno real), y_pred (array previsto).
    Fase 1: soma dos quadrados dos resíduos (erro do modelo).
    Fase 2: soma total dos quadrados (variância em torno da média do próprio y_true).
    Saída: float R² = 1 − SQ_res/SQ_tot, ou NaN se SQ_tot for 0 (série constante).
    """
    # Fase 1: soma dos quadrados dos resíduos (o que o modelo errou).
    ss_res = float(((y_true - y_pred) ** 2).sum())
    # Fase 2: soma total dos quadrados (dispersão do y em torno da própria média).
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    # Saída: R² não-clampado; NaN se não há variância no alvo (evita divisão por zero).
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def compare_ols_mlp(prices, windows, tols, persists, horizons, slope_lag,
                    min_events, test_frac, vif_threshold, standardize_dummies,
                    mlp_hidden=(8,), mlp_alpha=0.01, mlp_max_iter=2000, random_state=42):
    """
    Ajusta OLS e MLP sobre o MESMO pré-processamento e devolve o R² dos dois, por horizonte.

    Por que existe: isolar o efeito de trocar SÓ o modelo (linear → rede) mantendo intactas as
    features, o split temporal, o embargo e a padronização. É pura (sem rede/disco), então roda
    offline com preços sintéticos nos testes.

    Entrada: prices (DataFrame OHLCV) + as mesmas grades/limiares do run_pipeline, mais os
    hiperparâmetros do MLP (mlp_hidden, mlp_alpha, mlp_max_iter, random_state).

    Fase 1: construir features de mma e alvos ret_{h}d (cópia de prices; idêntico ao run_pipeline).
    Fase 2: por horizonte h, isoladamente:
        2.1: selecionar features + alvo, dropna (warm-up + cauda), reindexar, float64.
        2.2: split temporal com embargo=h (anti look-ahead).
        2.3: poda de colinearidade SÓ no treino (near-constant → VIF); aplicar `kept` ao teste.
        2.4: padronizar treino e teste com estatísticas do TREINO (dummies conforme flag).
        2.5: ajustar OLS (fit_ols) e medir R² treino/teste (evaluate).
        2.6: ajustar MLP no MESMO treino padronizado e medir R² treino/teste (mesma fórmula, _r2).
    Saída: dict[int, dict] por horizonte com ols_r2_train/ols_r2_test, mlp_r2_train/mlp_r2_test,
    n_train, n_test, n_features (nº de colunas que entraram nos modelos, sem intercepto).
    """
    # Fase 1: features de mma sobre cópia de prices + alvos de retorno futuro (como no pipeline).
    df, feats = build_features(prices.copy(), windows, tols, persists, slope_lag)
    df = add_forward_returns(df, horizons)

    # Dicionário de saída: um relatório por horizonte.
    reports = {}
    # Fase 2: cada horizonte é processado de forma independente.
    for h in horizons:
        # Fase 2.1: features + alvo deste h; dropna remove warm-up das médias e cauda sem retorno.
        d = df[feats + [f"ret_{h}d"]].dropna().reset_index(drop=True).astype(float)
        # Total de amostras válidas.
        n = len(d)
        # Fase 2.2: split temporal com embargo = horizonte (não vaza futuro do treino no teste).
        train_idx, test_idx = temporal_split(n, embargo=h, test_frac=test_frac)
        # Separar alvo (y) e preditores (X).
        y = d[f"ret_{h}d"]
        X = d[feats]
        # Fatia de treino usada para decidir quais colunas manter.
        X_train_full = X.iloc[train_idx]

        # Fase 2.3: poda de colinearidade SÓ no treino (near-constant, depois VIF iterativo).
        X_train_nc, _dropped_nc = drop_near_constant(X_train_full, min_events)
        X_train_vif, _dropped_vif, _vif = prune_by_vif(X_train_nc, vif_threshold)
        # Colunas sobreviventes; aplicadas também ao teste (mesmo espaço de features).
        kept = list(X_train_vif.columns)
        # Quais colunas mantidas são dummies (para o standardize respeitar a flag).
        dummy_cols = [c for c in kept if "state" in c or "signal" in c or "persist" in c]

        # Fase 2.4: padronizar treino e teste com estatísticas do TREINO (mesma disciplina do OLS).
        Xtr_std, Xte_std = standardize(
            X_train_vif, X.iloc[test_idx][kept], dummy_cols, standardize_dummies)
        # Alvos de treino/teste alinhados às mesmas linhas.
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Fase 2.5: OLS no treino padronizado + R² treino/teste (números canônicos do projeto).
        res = fit_ols(Xtr_std, y_train)
        ols = evaluate(res, Xtr_std, y_train, Xte_std, y_test)

        # Fase 2.6: MLP no MESMO treino padronizado. solver='lbfgs' converge bem em amostra pequena;
        # alpha é a regularização L2 que segura o overfit típico de rede em pouco dado.
        mlp = MLPRegressor(hidden_layer_sizes=mlp_hidden, alpha=mlp_alpha,
                           max_iter=mlp_max_iter, solver="lbfgs", random_state=random_state)
        # Treinar a rede (arrays numpy; y como float).
        mlp.fit(Xtr_std.values, y_train.values.astype(float))
        # R² da rede com a MESMA fórmula não-clampada, para comparar maçã com maçã.
        mlp_r2_train = _r2(y_train.values.astype(float), mlp.predict(Xtr_std.values))
        mlp_r2_test = _r2(y_test.values.astype(float), mlp.predict(Xte_std.values))

        # Agregar o relatório deste horizonte (R² dos dois modelos + tamanhos + nº de features).
        reports[h] = {
            "ols_r2_train": ols["r2_train"], "ols_r2_test": ols["r2_test"],
            "mlp_r2_train": mlp_r2_train, "mlp_r2_test": mlp_r2_test,
            "n_train": ols["n_train"], "n_test": ols["n_test"], "n_features": len(kept),
        }
    # Saída: dicionário por horizonte.
    return reports


def main() -> None:
    """
    I/O do experimento: baixa GGBR4 real, roda a comparação e grava o relatório em disco.

    Por que existe: `compare_ols_mlp` é pura (testável offline); este shell isola o download
    (yfinance via load_prices) e a escrita do .xlsx, igual ao padrão do resto do projeto.
    Roda apenas para config.TICKER (GGBR4) — comparação de 1 ticker, sem pooling.

    Fase 1: garantir o diretório de saída.
    Fase 2: baixar os preços de GGBR4 (único ponto de rede).
    Fase 3: rodar a comparação com os parâmetros de config (OLS e MLP).
    Fase 4: imprimir a tabela por horizonte e gravar a aba `comparacao` + `dicionário`.
    """
    # Fase 1: diretório de saída (cria se necessário).
    out = Path(config.OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    # Fase 2: baixar GGBR4 real (config.TICKER + sufixo B3), período de config.
    prices = load_prices(f"{config.TICKER}{config.TICKER_SUFFIX}", config.PERIOD)
    # Fase 3: rodar a comparação com todos os parâmetros vindos de config.
    rep = compare_ols_mlp(prices, config.WINDOWS, config.TOLS, config.PERSISTS,
                          config.HORIZONS, config.SLOPE_LAG, config.MIN_EVENTS,
                          config.TEST_FRAC, config.VIF_THRESHOLD, config.STANDARDIZE_DUMMIES,
                          config.MLP_HIDDEN, config.MLP_ALPHA, config.MLP_MAX_ITER,
                          config.MLP_RANDOM_STATE)

    # Cabeçalho da comparação no console.
    print(f"COMPARAÇÃO OLS vs. MLP — {config.TICKER} "
          f"(MLP hidden={config.MLP_HIDDEN}, alpha={config.MLP_ALPHA})")
    # Acumulador das linhas do relatório.
    linhas = []
    # Fase 4: por horizonte, imprimir e montar a linha do resumo.
    for h, r in rep.items():
        # Linha comparando o R² de teste (o número que importa) dos dois modelos.
        print(f"[h={h}d] OLS R² treino={r['ols_r2_train']:.4f} teste={r['ols_r2_test']:.4f}  |  "
              f"MLP R² treino={r['mlp_r2_train']:.4f} teste={r['mlp_r2_test']:.4f}  "
              f"(n_train={r['n_train']} n_test={r['n_test']} feats={r['n_features']})")
        # Guardar a linha para a planilha.
        linhas.append({"horizonte": f"{h}d", **r})

    # Legenda das colunas da aba `comparacao` (convenção do projeto: documentar toda coluna).
    dicionario = [
        ("horizonte", "Horizonte em dias (alvo ret_{h}d)."),
        ("ols_r2_train", "R² DENTRO da amostra da OLS (linear)."),
        ("ols_r2_test", "R² FORA da amostra da OLS (não-clampado; número honesto)."),
        ("mlp_r2_train", "R² DENTRO da amostra do MLP (rede neural) — sobe se a rede decora o treino."),
        ("mlp_r2_test", "R² FORA da amostra do MLP (não-clampado). Comparar com ols_r2_test: se o "
                        "MLP não supera aqui, a não-linearidade não agregou edge."),
        ("n_train", "Nº de dias no treino (após dropna e embargo=h)."),
        ("n_test", "Nº de dias no teste (janela recente)."),
        ("n_features", "Nº de features que entraram nos modelos (após podas de colinearidade)."),
    ]
    # Nome do relatório (por ticker, não colide com os do pipeline principal).
    report_name = f"mlp_vs_ols_{config.TICKER}.xlsx"
    # Gravar a aba de comparação + a legenda.
    with pd.ExcelWriter(out / report_name, engine="openpyxl") as writer:
        pd.DataFrame(linhas).to_excel(writer, sheet_name="comparacao", index=False)
        pd.DataFrame(dicionario, columns=["coluna", "descrição"]).to_excel(
            writer, sheet_name="dicionário", index=False)
    # Confirmar onde salvou.
    print(f"Relatório salvo em {out}/{report_name}")


if __name__ == "__main__":
    # Executar a comparação (download + relatório) quando chamado como script.
    main()
