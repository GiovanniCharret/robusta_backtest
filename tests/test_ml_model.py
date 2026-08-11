import numpy as np
import pandas as pd
from robusta_ml.ml_model import temporal_split, standardize


def test_temporal_split_embargo_and_no_overlap():
    train, test = temporal_split(n=100, embargo=20, test_frac=0.2)
    assert train.tolist() == list(range(0, 60))     # 80 - 20
    assert test.tolist() == list(range(80, 100))     # últimos 20
    assert set(train).isdisjoint(set(test))          # sem sobreposição
    # a fronteira [60,80) é o embargo (descartada)
    assert 70 not in train and 70 not in test


def test_standardize_uses_train_stats_only():
    # Teste: padronização usa APENAS estatísticas do treino, sem vazar info do teste
    X_train = pd.DataFrame({"a": [0.0, 2.0, 4.0, 6.0]})   # média 3, desvio(ddof=0)=~2.236
    X_test = pd.DataFrame({"a": [3.0, 3.0]})               # = média do treino → vira 0
    Xtr, Xte = standardize(X_train, X_test)
    assert abs(Xtr["a"].mean()) < 1e-9                     # treino centrado em 0
    assert (Xte["a"].abs() < 1e-9).all()                   # teste padronizado c/ stats do treino
