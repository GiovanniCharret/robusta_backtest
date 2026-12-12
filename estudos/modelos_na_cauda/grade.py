"""Motor da grade: KNN com UMA distância, todos os papéis, janela x horizonte x corte x k. 2022+ TRANCADO."""
import os, pickle, sys, time
import numpy as np, pandas as pd
from robusta_ml import config
from robusta_ml.painel_classificacao import escores
from robusta_ml.sweep_decis import divide_por_janela_calendario
AQUI = os.path.dirname(os.path.abspath(__file__))
JAN, QS, HS, KS = config.FAIXA_EXTREMA_JANELAS, config.FAIXA_EXTREMA_PERCENTIS, [10, 15, 20, 30, 45], [5, 11, 21, 51, 101]
DIV = [tuple(d) for d in config.SETUP_DIVISOES[:4]]

def votos(a, acum, x, k):
    """Os k vizinhos em uma dimensão são um trecho contíguo da lista ordenada: busca binária do início."""
    k = min(k, len(a)); lo = np.zeros(len(x), int); hi = np.full(len(x), len(a) - k)
    while True:
        ab = lo < hi
        if not ab.any(): break
        m = (lo + hi) // 2
        d = ab & (x - a[m] > a[np.minimum(m + k, len(a) - 1)] - x)
        lo, hi = np.where(d, m + 1, lo), np.where(ab & ~d, m, hi)
    return (acum[lo + k] - acum[lo]) / k

def roda(closes, aprov):
    """Devolve, por (horizonte, corte, janela): alta, votos por k, papel, data e divisão dos dias da cauda."""
    Zs = {}
    for t, c in closes.items():
        z = escores(c, JAN, config.EXTREMOS_VOL_LAG); Zs[t] = pd.concat([z[w] for w in JAN], axis=1).to_numpy()
    out = {}
    for h in HS:
        tr_l = {i: [] for i in range(len(DIV))}
        for j, (t, c) in enumerate(closes.items()):
            v = c.to_numpy(); r = np.full(len(v), np.nan); r[:-h] = v[h:] / v[:-h] - 1
            m = ~np.isnan(Zs[t]).any(1) & ~np.isnan(r); idx, Z, y = c.index[m], Zs[t][m], r[m] > 0
            for i, d in enumerate(DIV):
                if d not in aprov[t]: continue
                tr, te = divide_por_janela_calendario(idx, d[0], d[1], embargo=h)
                if len(tr) < 300 or len(te) == 0: continue
                tr_l[i].append((j, idx, Z[tr], y[tr], Z[te], y[te], idx[te].values, np.quantile(Z[tr], QS, axis=0)))
        for iq, q in enumerate(QS):
            for w in range(len(JAN)):
                P = {"y": [], "j": [], "d": [], "i": [], "z": [], **{k: [] for k in KS}}
                for i, L in tr_l.items():
                    if not L: continue
                    a = np.concatenate([x[2][:, w][x[2][:, w] <= x[7][iq, w]] for x in L])
                    b = np.concatenate([x[3][x[2][:, w] <= x[7][iq, w]] for x in L])
                    o = np.argsort(a, kind="stable"); a = a[o]; acum = np.r_[0, np.cumsum(b[o])]
                    ms = [x[4][:, w] <= x[7][iq, w] for x in L]
                    X = np.concatenate([x[4][:, w][m] for x, m in zip(L, ms)])
                    if not len(X): continue
                    P["y"].append(np.concatenate([x[5][m] for x, m in zip(L, ms)])); P["z"].append(X)
                    P["j"].append(np.concatenate([np.full(m.sum(), x[0]) for x, m in zip(L, ms)]))
                    P["d"].append(np.concatenate([x[6][m] for x, m in zip(L, ms)])); P["i"].append(np.full(len(X), i))
                    for k in KS: P[k].append(votos(a, acum, X, k))
                    P.setdefault("ntr", []).append(len(a))
                out[h, q, JAN[w]] = {n: (v if n == "ntr" else np.concatenate(v)) for n, v in P.items() if v}
    return out

def falsos(closes, cal, sem):
    moeda = pd.Series(np.random.default_rng(sem).choice([-1.0, 1.0], size=len(cal)), index=cal); f = {}
    for t, c in closes.items():
        r = c.pct_change().dropna(); mu = r.mean()
        n = np.clip(mu + (r - mu).to_numpy() * moeda.reindex(r.index).to_numpy(), -0.95, None)
        f[t] = pd.Series(c.iloc[0] * np.cumprod(np.r_[1.0, 1 + n]), index=c.index)
    return f

if __name__ == "__main__" and sys.argv[1] == "tempo":
    import ctypes
    b = pickle.load(open(os.path.join(AQUI, "cem_ate2021.pkl"), "rb")); closes = {t: v[0] for t, v in b.items()}; aprov = {t: {tuple(x) for x in v[1]} for t, v in b.items()}
    cal = pd.DatetimeIndex(sorted(set().union(*[c.index for c in closes.values()]))); assert cal[-1] <= pd.Timestamp("2021-12-31")
    from sklearn.neighbors import KNeighborsClassifier
    rng = np.random.default_rng(0); a = np.sort(rng.normal(size=800)); y = rng.random(800) < .6; x = rng.normal(size=300)
    print("iguais ao scikit-learn:", [(k, float(np.abs(votos(a, np.r_[0, np.cumsum(y)], x, k) - KNeighborsClassifier(k).fit(a[:, None], y).predict_proba(x[:, None])[:, 1]).max())) for k in KS])
    for s in (99001, 99002, 99003):  # sementes fora da faixa do estudo; nada do real é medido aqui
        t0 = time.time(); f = falsos(closes, cal, s); t1 = time.time(); o = roda(f, aprov); t2 = time.time()
        print(f"semente {s}: sorteio {t1-t0:.1f}s, 450 combinações {t2-t1:.1f}s")
    n = [len(v["y"]) for v in o.values()]; print("conjuntos", len(o), "dias de teste na cauda: mín", min(n), "máx", max(n), "soma", sum(n))
    print("cauda de treino por divisão, 45/2,5%/90:", o[45, .025, 90]["ntr"], "e 5%:", o[45, .05, 90]["ntr"])
