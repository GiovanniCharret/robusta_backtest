"""Grade do KNN, uma distância, 78 papéis, 630 combinações — pré-registro de 01/12/2026. 2022+ TRANCADO."""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from grade import AQUI, DIV, JAN, QS, falsos, votos
from robusta_ml import config
from robusta_ml.painel_classificacao import escores
from robusta_ml.sweep_decis import agrupa_episodios, divide_por_janela_calendario

HS, KS = [10, 15, 20, 30, 45], [5, 11, 21, 51, 101, 201, 501]
N_SIM, SEM = int(os.environ.get("NSIM", 500)), 33000
G = np.linspace(0, 1, 21)
COMB = [(h, q, w, k) for h in HS for q in QS for w in JAN for k in KS]
ND = len(DIV)


def roda(closes, aprov, detalhe=False):
    """Por (h, q, w): alta, votos por k, papel, data, divisão, distância, percentil e taxa-base dos dias da cauda."""
    Zs = {}
    for t, c in closes.items():
        z = escores(c, JAN, config.EXTREMOS_VOL_LAG)
        Zs[t] = pd.concat([z[w] for w in JAN], axis=1).to_numpy()
    out = {}
    for h in HS:
        L = {i: [] for i in range(ND)}
        for j, (t, c) in enumerate(closes.items()):
            v = c.to_numpy()
            r = np.full(len(v), np.nan)
            r[:-h] = v[h:] / v[:-h] - 1
            m = ~np.isnan(Zs[t]).any(1) & ~np.isnan(r)
            idx, Z, rr = c.index[m], Zs[t][m], r[m]
            for i, d in enumerate(DIV):
                if d not in aprov[t]:
                    continue
                tr, te = divide_por_janela_calendario(idx, d[0], d[1], embargo=h)
                if len(tr) < 300 or len(te) == 0:
                    continue
                ord_ = np.sort(Z[tr], axis=0)
                pos = np.array(QS) * (len(tr) - 1)
                b = np.floor(pos).astype(int)
                cortes = ord_[b] + (pos - b)[:, None] * (ord_[np.minimum(b + 1, len(tr) - 1)] - ord_[b])
                L[i].append((j, Z[tr], rr[tr] > 0, Z[te], rr[te], idx[te].values, cortes, ord_, (rr[te] > 0).mean()))
        for iq, q in enumerate(QS):
            for w in range(9):
                P = {n: [] for n in ("y", "ret", "j", "d", "i", "z", "nota", "base")}
                V = {k: [] for k in KS}
                inf = []
                for i in range(ND):
                    if not L[i]:
                        continue
                    ks = [x[1][:, w] <= x[6][iq, w] for x in L[i]]
                    a = np.concatenate([x[1][:, w][f] for x, f in zip(L[i], ks)])
                    b = np.concatenate([x[2][f] for x, f in zip(L[i], ks)])
                    o = np.argsort(a, kind="stable")
                    a, ac = a[o], np.r_[0, np.cumsum(b[o])]
                    ms = [x[3][:, w] <= x[6][iq, w] for x in L[i]]
                    X = np.concatenate([x[3][:, w][f] for x, f in zip(L[i], ms)])
                    if detalhe:
                        inf.append({"div": i, "papeis": len(L[i]), "treino_cauda": len(a), "alta_treino": float(b.mean()),
                                    "base_todos": float(np.concatenate([x[4] > 0 for x in L[i]]).mean())})
                    if not len(X):
                        continue
                    P["z"].append(X)
                    P["i"].append(np.full(len(X), i))
                    P["ret"].append(np.concatenate([x[4][f] for x, f in zip(L[i], ms)]))
                    P["j"].append(np.concatenate([np.full(f.sum(), x[0]) for x, f in zip(L[i], ms)]))
                    P["d"].append(np.concatenate([x[5][f] for x, f in zip(L[i], ms)]))
                    P["base"].append(np.concatenate([np.full(f.sum(), x[8]) for x, f in zip(L[i], ms)]))
                    P["nota"].append(np.concatenate([np.searchsorted(x[7][:, w], x[3][:, w][f], side="right") / len(x[7]) for x, f in zip(L[i], ms)]))
                    for k in KS:
                        v = votos(a, ac, X, k)
                        V[k].append(v)
                        if detalhe:
                            kk = min(k, len(a))
                            s = KNeighborsClassifier(kk).fit(a[:, None], b[o]).predict_proba(X[:, None])
                            s = s[:, -1] if s.shape[1] == 2 else np.full(len(X), float(b[0]))
                            CONF.append((float(np.abs(s - v).max()), float(((s > .5) == (v > .5)).mean()), h, q, JAN[w], k, i))
                R = {n: np.concatenate(v) for n, v in P.items() if v}
                R["y"], R["V"], R["inf"] = R["ret"] > 0, {k: np.concatenate(v) for k, v in V.items()}, inf
                out[h, q, JAN[w]] = R
    return out


def cap(nota, y):
    """Curva CAP em 21 pontos e razão da CAP (dois vezes a área sob a curva ROC menos um)."""
    if y.all() or not y.any():
        return np.full(21, np.nan), np.nan
    _u, inv = np.unique(-nota, return_inverse=True)
    n, s = np.bincount(inv), np.bincount(inv, weights=y)
    tp, fp = np.r_[0, np.cumsum(s)] / s.sum(), np.r_[0, np.cumsum(n - s)] / (n - s).sum()
    return np.interp(G, np.r_[0, np.cumsum(n)] / len(y), tp), 2 * np.trapezoid(tp, fp) - 1


def mede(out):
    """Vetor por combinação: diferença, fala, excessos, razões, CAPs e a diferença por divisão."""
    M = {n: [] for n in ("dif", "fala", "kexc", "vexc", "kraz", "vraz", "acu", "capk", "capv", "difdiv")}
    for h in HS:
        for q in QS:
            for w in JAN:
                R = out[h, q, w]
                y, i = R["y"].astype(float), R["i"]
                n = np.bincount(i, minlength=ND)
                v3 = np.bincount(i, weights=y, minlength=ND) / np.maximum(n, 1)
                e = y - R["base"]
                ve = np.bincount(i, weights=e, minlength=ND) / np.maximum(n, 1)
                cv, rv = cap(-R["nota"], R["y"])
                for k in KS:
                    m = R["V"][k] > .5
                    nm = np.bincount(i[m], minlength=ND)
                    d = np.where(nm > 0, np.bincount(i[m], weights=y[m], minlength=ND) / np.maximum(nm, 1) - v3, 0.0)
                    ke = np.where(nm > 0, np.bincount(i[m], weights=e[m], minlength=ND) / np.maximum(nm, 1), 0.0)
                    ck, rk = cap(R["V"][k], R["y"])
                    ac = np.bincount(i, weights=(m == R["y"]).astype(float), minlength=ND) / np.maximum(n, 1) - v3
                    for nome, val in zip(M, (d.mean(), (nm / np.maximum(n, 1)).mean(), ke.mean(), ve.mean(), rk, rv, ac.mean(), ck, cv, d)):
                        M[nome].append(val)
    return {n: np.array(v, dtype=np.float32 if n.startswith("cap") else float) for n, v in M.items()}


CONF = []
if __name__ == "__main__":
    b = pickle.load(open(os.path.join(AQUI, "cem_ate2021.pkl"), "rb"))
    closes = {t: v[0] for t, v in b.items()}
    aprov = {t: {tuple(x) for x in v[1]} for t, v in b.items()}
    CAL = pd.DatetimeIndex(sorted(set().union(*[c.index for c in closes.values()])))
    assert CAL[-1] <= pd.Timestamp("2021-12-31")
    # Simulações primeiro; o real só é medido no fim.
    S, t0 = {}, time.time()
    for s in range(N_SIM):
        m = mede(roda(falsos(closes, CAL, SEM + s), aprov))
        for n, v in m.items():
            if n != "difdiv":
                S.setdefault(n, []).append(v)
        if s % 25 == 0:
            print("sim", s, f"{time.time() - t0:.0f}s", flush=True)
    S = {n: np.array(v) for n, v in S.items()}
    real = roda(closes, aprov, True)
    assert max(R["d"].max() for R in real.values()) <= np.datetime64("2021-12-31")
    pickle.dump({"S": S, "real": real, "M": mede(real), "CONF": CONF, "papeis": list(closes), "CAL": CAL, "comb": COMB},
                open(os.path.join(AQUI, "grade_out.pkl"), "wb"))
    print("sklearn: maior diferença de voto", max(c[0] for c in CONF), "menor igualdade de previsão", min(c[1] for c in CONF), "ajustes", len(CONF))
    print("FIM", f"{time.time() - t0:.0f}s")
