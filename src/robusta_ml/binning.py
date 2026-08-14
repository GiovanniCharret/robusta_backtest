import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier


def fit_dist_bins(x_train, y_dir, max_leaf_nodes: int = 3, min_samples_leaf=0.05) -> list[float]:
    """
    Encontra CORTES (limiares) numa feature contínua via árvore de decisão, no TREINO.

    Por que existe: a mma_dist entra no OLS de forma linear; uma árvore rasa acha os limiares
    onde a DIREÇÃO (sobe/desce) melhor se separa — não-linearidade que o OLS não captura. Estes
    cortes viram as bordas das faixas (bins) que substituem a dist contínua. Ajustada só no treino
    para não vazar (as bordas depois são aplicadas ao teste).

    Entrada: x_train (feature contínua do treino), y_dir (direção 0/1 do treino), max_leaf_nodes
    (limita o nº de folhas → nº de cortes) e min_samples_leaf (mínimo por folha; int ou fração).
    Fase 1: montar X (1 coluna) e y; se y tem uma só classe, não há corte → retorna [].
    Fase 2: ajustar a DecisionTreeClassifier rasa.
    Fase 3: extrair os thresholds dos nós internos (feature != -2 marca folha) e ordená-los.
    Saída: lista ordenada de cortes (bordas das faixas); vazia se a árvore não dividiu.
    """
    # Fase 1: X como matriz de 1 coluna; y como vetor.
    X = np.asarray(x_train, dtype=float).reshape(-1, 1)
    y = np.asarray(y_dir)
    # Sem duas classes não há o que separar → sem cortes.
    if np.unique(y).size < 2:
        return []
    # Fase 2: árvore rasa e determinística sobre a única feature.
    clf = DecisionTreeClassifier(max_leaf_nodes=max_leaf_nodes,
                                 min_samples_leaf=min_samples_leaf, random_state=0)
    clf.fit(X, y)
    # Fase 3: threshold de cada nó; feature == -2 (TREE_UNDEFINED) marca folha (sem corte).
    thr = clf.tree_.threshold
    feat = clf.tree_.feature
    # Saída: cortes dos nós internos, ordenados ascendentemente.
    return sorted(float(t) for t, f in zip(thr, feat) if f != -2)


def apply_bins(x, edges: list[float], prefix: str) -> pd.DataFrame:
    """
    Discretiza uma feature contínua em faixas (bins) one-hot, dadas as bordas.

    Por que existe: aplica os cortes encontrados por fit_dist_bins (derivados do TREINO) tanto ao
    treino quanto ao teste, produzindo dummies de faixa que substituem a dist contínua no modelo.

    Entrada: x (série da feature, treino+teste), edges (bordas ordenadas), prefix (base do nome).
    Fase 1: mapear cada valor à sua faixa (nº de bordas à esquerda; borda pertence ao bin superior).
    Fase 2: montar uma coluna one-hot por faixa (0..len(edges)).
    Saída: DataFrame com colunas {prefix}_bin{i}, indexado como x.
    """
    # Fase 1: índice da faixa de cada valor (0..len(edges)); side='right' põe a borda no bin de cima.
    vals = np.asarray(x, dtype=float)
    idx = np.searchsorted(edges, vals, side="right")
    # Nº de faixas = nº de bordas + 1.
    n_bins = len(edges) + 1
    # Preserva o índice se for uma Series.
    index = x.index if isinstance(x, pd.Series) else None
    # Fase 2: uma coluna one-hot por faixa.
    out = pd.DataFrame(index=index)
    for b in range(n_bins):
        out[f"{prefix}_bin{b}"] = (idx == b).astype("int8")
    # Saída: dummies de faixa.
    return out


def transform_dist_bins(X, train_idx, y_dir_train, feats, max_leaf_nodes=3, min_samples_leaf=0.05):
    """
    Substitui cada coluna mma_dist_* por bins one-hot (cortes achados no TREINO).

    Por que existe: orquestra fit_dist_bins + apply_bins sobre a matriz de features, trocando as
    dist contínuas por faixas. As bordas vêm SÓ do treino (y_dir_train) e são aplicadas à coluna
    inteira (treino+teste) — mesma disciplina anti-vazamento do standardize. Colunas não-dist
    ficam intactas; dist sem corte (árvore não dividiu) permanece contínua (fallback).

    Entrada: X (features treino+teste), train_idx (índices posicionais de treino), y_dir_train
    (direção 0/1 do treino), feats (nomes das features), e a granularidade da árvore.
    Fase 1: percorrer as features; manter as que não são mma_dist_*.
    Fase 2: para cada mma_dist_*, achar cortes no treino; se houver, gerar bins e trocar a coluna.
    Saída: (X_new com dist binada, nova lista de feature names na mesma ordem).
    """
    # Cópia para não alterar o X do chamador; nova lista de nomes; e as bordas achadas por coluna.
    X_new = X.copy()
    new_feats = []
    edges_by_col = {}
    # Fase 1/2: percorrer cada feature na ordem original.
    for c in feats:
        # Colunas que não são distância passam intactas.
        if not c.startswith("mma_dist_"):
            new_feats.append(c)
            continue
        # Fase 2: cortes achados SÓ no treino desta coluna.
        edges = fit_dist_bins(X[c].iloc[train_idx].values, y_dir_train, max_leaf_nodes, min_samples_leaf)
        # Sem corte (árvore não dividiu) → mantém a dist contínua (fallback).
        if not edges:
            new_feats.append(c)
            continue
        # Registra as bordas desta coluna (para inspeção/rotulagem posterior).
        edges_by_col[c] = edges
        # Gera as dummies de faixa aplicando as bordas do treino à coluna inteira.
        bins = apply_bins(X[c], edges, prefix=c)
        # Remove a dist contínua e acrescenta os bins.
        X_new = X_new.drop(columns=[c])
        for bc in bins.columns:
            X_new[bc] = bins[bc].values
            new_feats.append(bc)
    # Saída: matriz com dist binada, a nova lista de features, e as bordas por coluna.
    return X_new[new_feats], new_feats, edges_by_col


def bin_labels(x, edges: list[float]) -> pd.Series:
    """
    Rótulo ÚNICO da faixa (0, 1, 2, …) de cada valor — versão legível do one-hot.

    Por que existe: as dummies bin0/bin1/bin2 vêm de um rótulo único por linha; esta função
    devolve esse rótulo para INSPEÇÃO (ver em que faixa cada dia caiu), sem virar feature do modelo.

    Entrada: x (série da feature), edges (bordas ordenadas do treino).
    Fase 1: mapear cada valor à faixa (nº de bordas à esquerda; borda no bin de cima).
    Fase 2: preservar NaN (warm-up) como NaN, em vez de forçar a última faixa.
    Saída: Series de rótulos de faixa (float, com NaN onde x é NaN).
    """
    # Fase 1: índice da faixa (0..len(edges)); NaN sorteia como grande, corrigimos abaixo.
    vals = np.asarray(x, dtype=float)
    idx = np.searchsorted(edges, vals, side="right").astype("float")
    # Fase 2: onde o valor original é NaN (warm-up da média), o rótulo também é NaN.
    idx[np.isnan(vals)] = np.nan
    # Saída: rótulos de faixa preservando o índice.
    return pd.Series(idx, index=x.index if isinstance(x, pd.Series) else None)
