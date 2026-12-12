"""Cinco modelos sobre o Ibovespa contra os decis 0, 1 e 2 da média de 90. Estudo de 02/12/2026.
X: distâncias das médias de 20, 50, 90 e 200 do Ibovespa. y: retorno do Ibovespa em h pregões acima de zero ("não caiu").
Uso: ibov.py tempo | ibov.py roda"""
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from robusta_ml import config
from robusta_ml.data import load_prices
from robusta_ml.painel_classificacao import escores, sorteia_direcao
from robusta_ml.sweep_decis import divide_por_janela_calendario

warnings.filterwarnings("ignore")
AQUI = os.path.dirname(os.path.abspath(__file__))
JAN, HS, DIV = [20, 50, 90, 200], [20, 45], [tuple(d) for d in config.SETUP_DIVISOES]
REGUAS = ["d0", "d1", "d2", "zona"]
SEM, N_SIM = 35000, int(os.environ.get("NSIM", 500))
MOD = {"logistica": lambda: LogisticRegression(random_state=0), "knn": lambda: KNeighborsClassifier(5),
       "bayes": lambda: GaussianNB(), "arvore": lambda: DecisionTreeClassifier(criterion="entropy", random_state=0),
       "floresta": lambda: RandomForestClassifier(10, criterion="entropy", random_state=0)}


def nota(m, X):
    """Nota contínua de "não cai": probabilidade, ou a distância à fronteira nas máquinas de vetores."""
    return m.decision_function(X) if isinstance(m, SVC) else m.predict_proba(X)[:, -1]


def mede(close, detalhe=False):
    """Para cada horizonte, divisão e modelo: o que a regra e o modelo avisam nos dias de teste."""
    z = escores(close, JAN, config.EXTREMOS_VOL_LAG)
    Z = pd.concat([z[w] for w in JAN], axis=1).to_numpy()
    v = close.to_numpy()
    out = {}
    for h in HS:
        r = np.full(len(v), np.nan)
        r[:-h] = v[h:] / v[:-h] - 1
        ok = ~np.isnan(Z).any(1) & ~np.isnan(r)
        idx, X, y, rr = close.index[ok], Z[ok], r[ok] > 0, r[ok]
        for i, d in enumerate(DIV):
            tr, te = divide_por_janela_calendario(idx, d[0], d[1], embargo=h)
            if len(tr) < 300 or len(te) == 0:
                continue
            # Os decis da média de 90, com cortes do treino.
            cortes = np.quantile(X[tr, 2], np.arange(1, 10) / 10)
            dec_tr, dec_te = np.searchsorted(cortes, X[tr, 2], "right"), np.searchsorted(cortes, X[te, 2], "right")
            # As quatro réguas: decil 0, decil 1, decil 2 e a zona dos três.
            REG = {"d0": (dec_tr == 0, dec_te == 0), "d1": (dec_tr == 1, dec_te == 1), "d2": (dec_tr == 2, dec_te == 2), "zona": (dec_tr <= 2, dec_te <= 2)}
            mu, sd = X[tr].mean(0), X[tr].std(0)
            A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
            R = {"y": y[te], "ret": rr[te], "data": idx[te].values, **{g: v[1] for g, v in REG.items()}, "dec": dec_te, "X": X[te], "mod": {}}
            for n, f in MOD.items():
                m = f().fit(A, y[tr])
                s_tr, s_te = nota(m, A), nota(m, B)
                # O sinal do modelo fala tanto quanto cada régua falou no treino: os dias de nota mais alta.
                R["mod"][n] = {"pred": m.predict(B).astype(bool), "nota": s_te,
                               **{g: s_te >= np.quantile(s_tr, 1 - v[0].mean()) for g, v in REG.items()}}
            out[h, i] = R
    return out


def leituras(out):
    """Vetor: por horizonte, modelo e régua, a diferença com peso igual por divisão; e as réguas sozinhas."""
    L = {}
    for h in HS:
        divs = [i for i in range(len(DIV)) if (h, i) in out]
        f = lambda a, m: a[m].mean() if m.any() else np.nan
        base = [out[h, i]["y"].mean() for i in divs]
        for g in REGUAS:
            L[h, "regua", g] = np.nanmean([f(out[h, i]["y"], out[h, i][g]) - b for i, b in zip(divs, base)])
        for n in MOD:
            # Frequência de "não caiu" nos avisos do modelo menos a da régua (positivo: modelo melhor).
            for g in REGUAS:
                L[h, n, g] = np.nanmean([f(out[h, i]["y"], out[h, i]["mod"][n][g]) - f(out[h, i]["y"], out[h, i][g]) for i in divs])
            # Acurácia do predict menos a de "sempre não cai".
            L[h, n, "acu"] = np.nanmean([(out[h, i]["mod"][n]["pred"] == out[h, i]["y"]).mean() - out[h, i]["y"].mean() for i in divs])
    return L


if __name__ == "__main__":
    arq = os.path.join(AQUI, "bvsp.pkl")
    if not os.path.exists(arq):
        pickle.dump(load_prices("^BVSP", "max")["Close"].dropna(), open(arq, "wb"))
    close = pickle.load(open(arq, "rb"))
    if sys.argv[1] == "tempo":
        print("Ibovespa de", close.index[0].date(), "a", close.index[-1].date(), len(close), "pregões")
        for s in (99001, 99002):
            t0 = time.time()
            o = mede(sorteia_direcao(close, s))
            print(f"semente {s}: {time.time() - t0:.1f}s", {k: len(v["y"]) for k, v in o.items()})
        t0 = time.time()
        z = escores(close, JAN, config.EXTREMOS_VOL_LAG)
        for n, f in MOD.items():
            t0 = time.time()
            o = mede.__wrapped__ if hasattr(mede, "__wrapped__") else None
        sys.exit()
    S = []
    t0 = time.time()
    pasta = os.path.join(AQUI, "ibov_blocos")
    os.makedirs(pasta, exist_ok=True)
    for ini in range(0, N_SIM, 25):
        a = os.path.join(pasta, f"{ini}.pkl")
        if not os.path.exists(a):
            bl = [leituras(mede(sorteia_direcao(close, SEM + s))) for s in range(ini, min(ini + 25, N_SIM))]
            pickle.dump(bl, open(a + ".tmp", "wb"))
            os.replace(a + ".tmp", a)
            print("gravadas", min(ini + 25, N_SIM), f"{time.time() - t0:.0f}s", flush=True)
        S += pickle.load(open(a, "rb"))
    real = mede(close, True)
    pickle.dump({"S": S, "real": real, "L": leituras(real), "close": close}, open(os.path.join(AQUI, "ibov_out.pkl"), "wb"))
    print("FIM", f"{time.time() - t0:.0f}s")
