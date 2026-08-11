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
