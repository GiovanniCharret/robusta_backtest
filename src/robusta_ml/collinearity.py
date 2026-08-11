import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor


def drop_near_constant(X: pd.DataFrame, min_events: int = 5):
    """
    Remove colunas constantes e dummies binárias raras (poucos eventos).

    Problema: variáveis com nenhuma variância ou quase nenhuma não ajudam modelos;
    dummies {0,1} com muito poucos 1s (<min_events) são raras demais para estimar efeito.
    Esta função é um guarda-chuva no pipeline de ML antes de VIF/regressão.

    Entrada: X (DataFrame), min_events (int, padrão 5)
    Fase 1: iterar cada coluna, verificar variância (nunique < 2 = constante)
    Fase 2: para colunas binárias {0,1}, contar quantos 1s (sum) — se < min_events, dropa
    Fase 3: manter colunas não-binárias ou binárias com eventos suficientes, preservar ordem
    Saída: tuple (X_reduzido com colunas mantidas, lista de nomes dropados)
    """
    # Lista para manter índices/nomes de colunas a preservar
    keep = []
    # Lista para rastrear quais colunas foram removidas
    dropped = []

    # Fase 1: iterar cada coluna do DataFrame
    for c in X.columns:
        # Extrair coluna atual
        col = X[c]
        # Contar valores únicos (ignorando NaN)
        if col.nunique(dropna=True) < 2:
            # Coluna constante (0 ou 1 valor único) → dropa
            dropped.append(c)
            # Pula para próxima coluna
            continue

        # Fase 2: checar se é dummy binária {0,1}
        # Obter conjunto de valores únicos não-nulos
        vals = set(pd.unique(col.dropna()))
        # Verificar se todos os valores estão em {0, 1}
        is_dummy = vals <= {0, 1}
        # Se é dummy, contar quantos 1s existem (sum do vetor 0/1)
        if is_dummy and float(col.sum()) < min_events:
            # Dummy rara (menos de min_events 1s) → dropa
            dropped.append(c)
            # Pula para próxima coluna
            continue

        # Fase 3: coluna passou nos critérios → manter
        keep.append(c)

    # Saída: retornar DataFrame com colunas mantidas (preservando ordem) e lista de dropadas
    return X[keep], dropped


def correlation_report(X: pd.DataFrame, threshold: float = 0.8):
    """
    Diagnostica pares de colunas com correlação alta (colinearidade).

    Problema: variáveis altamente correlacionadas violam suposições de regressão
    (multicolinearidade) e dificultam interpretação. Esta função identifica pares
    problemáticos para revisão.

    Entrada: X (DataFrame), threshold (float, padrão 0.8)
    Fase 1: computar matriz de correlação do DataFrame
    Fase 2: iterar triângulo superior (evitando diagonal e duplicatas)
    Fase 3: filtrar pares com |r| > threshold
    Saída: lista de tuplas (col_a, col_b, r) com correlações acima do limiar
    """
    # Fase 1: computar matriz de correlação de Pearson entre todas as colunas
    corr = X.corr()
    # Inicializar lista para armazenar pares e valores de correlação
    pairs = []
    # Obter lista de nomes de colunas em ordem
    cols = list(corr.columns)

    # Fase 2: iterar o triângulo superior da matriz (evitar diagonal e simetria)
    for i in range(len(cols)):
        # Para cada coluna, varrer colunas à direita (índices maiores)
        for j in range(i + 1, len(cols)):
            # Extrair valor de correlação na posição (i,j)
            r = corr.iloc[i, j]
            # Fase 3: filtrar pares acima do limiar (ignorar NaN)
            if pd.notna(r) and abs(r) > threshold:
                # Adicionar tupla (col_a, col_b, correlação) à lista
                pairs.append((cols[i], cols[j], float(r)))

    # Saída: retornar lista de tuplas com pares correlacionados e seus valores
    return pairs


def _vifs(X: pd.DataFrame) -> list[float]:
    """
    Calcula VIF (Variance Inflation Factor) para cada coluna de um DataFrame.

    Problema: VIF é uma medida de multicolinearidade; precisa ser calculado
    para cada variável a cada iteração de poda. Esta função é um auxiliar
    que resgata a lógica comum.

    Entrada: X (DataFrame com colunas numéricas)
    Fase 1: converter DataFrame para array numérico (float)
    Fase 2: iterar cada coluna por índice, calcular VIF usando statsmodels
    Saída: lista de floats [vif_0, vif_1, ..., vif_n] em ordem de coluna
    """
    # Fase 1: converter para array numpy de floats para passar a variance_inflation_factor
    arr = X.values.astype(float)
    # Inicializar lista para armazenar VIF de cada coluna
    vif_list = []
    # Fase 2: iterar cada coluna (índice) e calcular seu VIF
    for i in range(arr.shape[1]):
        # Calcular VIF para a coluna i usando matriz X completa
        vif = variance_inflation_factor(arr, i)
        # Adicionar à lista
        vif_list.append(vif)
    # Saída: retornar lista com VIF de cada coluna em ordem
    return vif_list


def prune_by_vif(X: pd.DataFrame, vif_threshold: float = 10.0) -> tuple[pd.DataFrame, list[tuple[str, float]], pd.DataFrame]:
    """
    Remove iterativamente features com VIF acima do limiar, começando pela mais alta.

    Problema: multicolinearidade viola suposições de regressão linear; VIF > limiar
    indica que uma variável é muito bem explicada pelas outras (redundante).
    Esta função remove features colineares de forma iterativa até todas terem VIF <= limiar.

    Entrada: X (DataFrame), vif_threshold (float, padrão 10.0)
    Fase 1: copiar DataFrame para não modificar o original
    Fase 2: enquanto houver colunas com VIF > limiar, remover a coluna com maior VIF
    Fase 3: em cada iteração, recalcular VIF para as colunas remanescentes
    Fase 4: após poda terminar, computar VIF final das colunas que ficaram
    Saída: tupla (X_reduzido com colunas não-colineares, lista de (col_dropada, vif_dropado), DataFrame com feature|vif final)
    """
    # Fase 1: copiar DataFrame para não alterar original
    X_work = X.copy()
    # Inicializar lista para rastrear colunas removidas com seus VIFs
    dropped = []

    # Fase 2: loop de poda iterativa enquanto houver VIF acima do limiar
    while X_work.shape[1] > 1:
        # Calcular VIF para todas as colunas atuais
        vifs = _vifs(X_work)
        # Fase 3: encontrar índice da coluna com maior VIF
        max_i = int(np.argmax(vifs))
        # Obter valor do VIF máximo
        max_vif = float(vifs[max_i])
        # Se VIF máximo já está abaixo do limiar, parar a poda
        if max_vif <= vif_threshold:
            # Sair do loop (convergência atingida)
            break
        # Extrair nome da coluna a ser removida
        col_to_drop = X_work.columns[max_i]
        # Adicionar (nome, vif) da coluna removida à lista de dropadas
        dropped.append((col_to_drop, max_vif))
        # Remover coluna com maior VIF do DataFrame
        X_work = X_work.drop(columns=col_to_drop)

    # Fase 4: computar VIF final das colunas que permaneceram
    # Com <2 colunas não há regressão contra outras preditoras (VIF indefinido)
    # → 1.0 (sem inflação); evita o crash do variance_inflation_factor numa matriz de coluna única
    if X_work.shape[1] >= 2:
        final_vifs = _vifs(X_work)
    else:
        final_vifs = [1.0] * X_work.shape[1]
    # Criar DataFrame com feature|vif para saída (dicionário descritivo)
    vif_table = pd.DataFrame({"feature": list(X_work.columns), "vif": final_vifs})

    # Saída: retornar tripla (X_reduzido, lista de removidas, tabela VIF final)
    return X_work, dropped, vif_table
