import pandas as pd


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
