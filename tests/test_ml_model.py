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


def test_standardize_test_uses_train_stats_not_its_own():
    # Teste mais forte: X_test constante mas DIFERENTE da média do treino → z-score não-zero prova o uso das stats do TREINO
    X_train = pd.DataFrame({"a": [0.0, 2.0, 4.0, 6.0]})   # média 3, desvio(ddof=0)=sqrt(5)≈2.23607
    X_test = pd.DataFrame({"a": [5.0, 5.0]})               # diferente da média do treino
    _, Xte = standardize(X_train, X_test)
    # z = (5-3)/sqrt(5) ≈ 0.894427; uma impl que usasse as stats do próprio teste daria 0
    assert np.isclose(Xte["a"].iloc[0], (5.0 - 3.0) / (5.0 ** 0.5))


def test_standardize_leaves_dummies_unscaled_when_disabled():
    # Teste: quando standardize_dummies=False, colunas em dummy_cols ficam cruas (não padronizadas)
    X_train = pd.DataFrame({"cont": [0.0, 10.0, 20.0], "dum": [0.0, 1.0, 1.0]})
    X_test = pd.DataFrame({"cont": [10.0], "dum": [1.0]})
    Xtr, Xte = standardize(X_train, X_test, dummy_cols=["dum"], standardize_dummies=False)
    # Dummy fica crua (valores originais) em ambos os conjuntos
    assert Xtr["dum"].tolist() == [0.0, 1.0, 1.0]          # dummy no treino fica crua
    assert Xte["dum"].iloc[0] == 1.0                        # dummy no teste fica crua também
    # Coluna contínua é padronizada (10 era a média do treino → vira 0)
    assert np.isclose(Xtr["cont"].iloc[1], 0.0)             # contínua padronizada (valor = média → 0)


def test_fit_ols_recovers_planted_relationship():
    from robusta_ml.ml_model import fit_ols, evaluate
    rng = np.random.default_rng(1)
    x = rng.normal(size=400)
    y = 2.0 * x + rng.normal(scale=0.01, size=400)
    X = pd.DataFrame({"x": x})
    Xtr, ytr = X.iloc[:300], pd.Series(y[:300])
    Xte, yte = X.iloc[300:], pd.Series(y[300:])
    res = fit_ols(Xtr, ytr)
    assert abs(res.params["x"] - 2.0) < 0.05          # coef recuperado
    m = evaluate(res, Xtr, ytr, Xte, yte)
    assert m["r2_test"] > 0.9 and m["n_test"] == 100


def test_directional_report_scores_sign_agreement():
    # Relatório direcional (sklearn): binariza previsto vs real em sobe/desce e mede acerto no teste.
    from robusta_ml.ml_model import fit_ols, directional_report
    rng = np.random.default_rng(3)
    x = rng.normal(size=300)
    y = 2.0 * x + rng.normal(scale=0.01, size=300)  # sinal do previsto ≈ sinal do real
    X = pd.DataFrame({"x": x})
    res = fit_ols(X.iloc[:200], pd.Series(y[:200]))
    rep = directional_report(res, X.iloc[200:], pd.Series(y[200:]))
    # com y≈2x, o sinal do previsto acompanha o real → acurácia direcional alta.
    assert rep["accuracy"] > 0.9
    assert "sobe" in rep and "desce" in rep
