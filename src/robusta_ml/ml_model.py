import numpy as np


def temporal_split(n: int, embargo: int, test_frac: float = 0.2):
    """
    Divide índices em conjuntos de treino e teste respeitando embargo (anti look-ahead).

    Problema que resolve: evitar vazamento de dados (look-ahead bias) em séries temporais.
    Cada dia de teste é separado do treino por um embargo de linhas, garantindo que
    nenhum dia de treino "enxergue" informação futura de teste.

    Entrada: n (total de amostras), embargo (dias descartados), test_frac (fração teste).

    Fases de transformação:
    - Fase 1: calcular n_test = int(round(n * test_frac)) — número de amostras em teste
    - Fase 2: calcular test_start = n - n_test — índice onde teste começa
    - Fase 3: calcular train_end = max(0, test_start - embargo) — onde treino termina
    - Fase 4: construir train = [0, train_end), teste = [test_start, n)
    - Saída: tupla (np.ndarray train_idx, np.ndarray test_idx) com índices posicionais,
             sem sobreposição, embargo = [train_end, test_start) descartado.
    """
    # Fase 1: calcular n_test com arredondamento
    n_test = int(round(n * test_frac))

    # Fase 2: índice onde o conjunto teste começa
    test_start = n - n_test

    # Fase 3: índice onde o conjunto treino termina (antes do embargo)
    train_end = max(0, test_start - embargo)

    # Fase 4 e Saída: retornar índices de treino e teste como arrays numpy
    return np.arange(0, train_end), np.arange(test_start, n)
