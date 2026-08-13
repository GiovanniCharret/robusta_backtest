import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import classification_report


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


def standardize(X_train, X_test, dummy_cols=None, standardize_dummies=True):
    """
    Padronizar (z-score) X_train e X_test usando APENAS estatísticas do treino.

    Problema que resolve: evitar vazamento de dados (data leakage) calculando média e desvio
    padrão do conjunto de teste. Ao usar estatísticas do treino para ambos os conjuntos,
    garantimos que nenhuma informação do teste influencia a transformação.

    Entrada: X_train (DataFrame), X_test (DataFrame), dummy_cols (lista de nomes de colunas
    categóricas, opcional), standardize_dummies (bool para padronizar ou não as dummies).

    Fases de transformação:
    - Fase 1: calcular média (mean) e desvio padrão (std) do X_train com ddof=0
    - Fase 2: substituir desvios iguais a 0 por 1.0 para evitar divisão por zero
    - Fase 3: se standardize_dummies=False e dummy_cols está definido, deixar aquelas
             colunas com mean=0 e std=1 (sem padronização)
    - Fase 4: aplicar (X - mean) / std em X_train e X_test usando os estatísticas do treino
    - Saída: tupla (X_train_std, X_test_std) com ambos padronizados, sem vazamento de dados
    """
    # Fase 1: calcular média e desvio padrão do treino (ddof=0 para população)
    mean = X_train.mean()
    std = X_train.std(ddof=0).replace(0, 1.0)

    # Fase 2: já feito no replace acima (desvio 0 vira 1.0)

    # Fase 3: se não padronizar dummies, deixá-las inalteradas (mean=0, std=1 → z-score = valor cru)
    if not standardize_dummies and dummy_cols:
        for c in dummy_cols:
            mean[c] = 0.0
            std[c] = 1.0

    # Fase 4 e Saída: aplicar transformação z-score a ambos os conjuntos
    return (X_train - mean) / std, (X_test - mean) / std


def fit_ols(X_train_std, y_train):
    """
    Ajustar modelo OLS (Mínimos Quadrados Ordinários) aos dados de treino padronizados.

    Problema que resolve: proporcionar um modelo de regressão linear simples e interpretável
    que capture a relação linear entre preditores padronizados e a variável resposta contínua.

    Entrada: X_train_std (DataFrame com preditores padronizados), y_train (Series com alvo).

    Fases de transformação:
    - Fase 1: adicionar coluna de constante (intercepto) ao DataFrame X_train_std usando
             statsmodels.api.add_constant com has_constant="add"
    - Fase 2: converter y_train para tipo float para garantir compatibilidade numérica
    - Fase 3: instanciar modelo OLS com a constante adicionada e a série de resposta
    - Fase 4: ajustar (fit) o modelo aos dados de treino
    - Saída: objeto resultado do statsmodels contendo coeficientes, R² treino, e estatísticas
    """
    # Fase 1: adicionar constante para o intercepto (has_constant="add" detecta colunas de 1s)
    X = sm.add_constant(X_train_std, has_constant="add")

    # Fase 2 e 3: converter y_train para float e criar modelo OLS
    # Fase 4: ajustar o modelo aos dados de treino
    return sm.OLS(y_train.astype(float), X).fit()


def evaluate(res, X_train_std, y_train, X_test_std, y_test):
    """
    Calcular métricas de desempenho (R² treino e teste) do modelo OLS ajustado.

    Problema que resolve: quantificar o desempenho do modelo em amostra (treino) e
    fora-da-amostra (teste), permitindo detectar superajuste; R² de teste pode ser negativo
    (honesto, sem recorte) sinalizando desempenho pior que a linha de base média.

    Entrada: res (resultado de fit_ols), X_train_std e y_train (treino), X_test_std e y_test (teste).

    Fases de transformação:
    - Fase 1: extrair R² de treino diretamente do objeto resultado
    - Fase 2: adicionar constante a X_test_std (compatível com modelo ajustado)
    - Fase 3: gerar predições do modelo em X_test_std
    - Fase 4: calcular soma de resíduos ao quadrado (ss_res) e soma total de desvios (ss_tot) no teste
    - Fase 5: computar R² de teste como 1 - ss_res/ss_tot (pode ser negativo, sem clamping)
    - Saída: dicionário com r2_train, r2_test, n_train (tamanho treino), n_test (tamanho teste)
    """
    # Fase 1: R² de treino vem direto do resultado do fit_ols
    r2_train = float(res.rsquared)

    # Fase 2: adicionar constante a X_test_std para compatibilidade com modelo
    Xte = sm.add_constant(X_test_std, has_constant="add")

    # Fase 3: gerar predições no conjunto de teste
    pred = res.predict(Xte)

    # Fase 4: calcular ss_res = soma de (y_actual - y_pred)² e ss_tot = soma de (y - y_mean)²
    ss_res = float(((y_test.values - pred.values) ** 2).sum())
    ss_tot = float(((y_test.values - y_test.values.mean()) ** 2).sum())

    # Fase 5: calcular R² de teste; se ss_tot é 0, retornar NaN (evitar divisão por zero)
    r2_test = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # Saída: dicionário com métricas de desempenho
    return {
        "r2_train": r2_train,
        "r2_test": r2_test,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }


def directional_report(res, X_test_std, y_test):
    """
    Relatório de classificação DIRECIONAL (sobe/desce) do modelo no conjunto de teste.

    Por que existe: o modelo é uma regressão de retorno contínuo, mas uma pergunta prática é
    "ele acerta a DIREÇÃO?". Binarizamos previsto e real em sobe (>=0) / desce (<0) e usamos o
    classification_report do sklearn (precisão/recall/f1/acurácia) — diagnóstico OOS que
    complementa o R² de teste. (classification_report é do sklearn, NÃO do statsmodels.)

    Entrada: res (OLS ajustado), X_test_std (features padronizadas do teste), y_test (retorno real).
    Fase 1: adicionar a constante ao X do teste (mesmo formato do ajuste) e prever.
    Fase 2: binarizar previsto e real pelo sinal (>=0 = sobe, <0 = desce).
    Fase 3: montar o relatório de classificação como dict (precisão/recall/f1 por classe + acurácia).
    Saída: dict do classification_report (chaves: 'desce', 'sobe', 'accuracy', 'macro avg', ...).
    """
    # Fase 1: adicionar constante e prever no teste.
    Xte = sm.add_constant(X_test_std, has_constant="add")
    pred = res.predict(Xte)
    # Fase 2: binarizar em sobe (1, retorno >= 0) e desce (0, retorno < 0).
    true_sign = (y_test.values >= 0).astype(int)
    pred_sign = (pred.values >= 0).astype(int)
    # Fase 3: relatório de classificação direcional como dicionário (à prova de classe ausente).
    return classification_report(true_sign, pred_sign, labels=[0, 1],
                                 target_names=["desce", "sobe"], output_dict=True, zero_division=0)
