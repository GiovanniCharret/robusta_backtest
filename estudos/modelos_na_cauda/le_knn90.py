"""Lê o teste do KNN de k = 5 só com a média de 90: leituras principais com desconto, secundárias e detalhe por divisão."""
import os, pickle
import numpy as np
import pandas as pd
from robusta_ml.sweep_decis import agrupa_episodios
A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "knn90_out.pkl"), "rb"))
S, L, real, close = d["S"], d["L"], d["real"], d["close"]
CAL = close.index
P = [(h, n) for h in (20, 45) for n in ("so", "fora")]
V = np.array([[s[k] for k in P] for s in S]); r = np.array([L[k] for k in P])
mu, sd = np.nanmean(V, 0), np.nanstd(V, 0, ddof=1)
mx = np.nanmax((V - mu) / sd, 1); z = (r - mu) / sd
print("séries", len(S))
for j, k in enumerate(P):
    print(k, f"obs {100*r[j]:+.1f} acaso {100*mu[j]:+.1f} (5% a 95%: {100*np.nanpercentile(V[:,j],5):+.1f} a {100*np.nanpercentile(V[:,j],95):+.1f})",
          f"p {(1+(V[:,j]>=r[j]).sum())/(1+len(V)):.3f} desconto {(1+(mx>=z[j]).sum())/(1+len(mx)):.3f}")
for h in (20, 45):
    for n in ("contra_d0", "d0", "cob", "acu"):
        s = np.array([x[h, n] for x in S])
        print(h, n, f"obs {100*L[h,n]:+.1f} acaso {100*np.nanmean(s):+.1f} p {(1+(s>=L[h,n]).sum())/(1+len(s)):.3f}")
ep = lambda m, dt, h: len(agrupa_episodios(np.unique(CAL.get_indexer(pd.DatetimeIndex(dt[m]))), h)) if m.any() else 0
for h in (20, 45):
    print(f"--- {h} pregões, por divisão: base | avisou% (treino%) | sozinho | fora do decil 0 (dias, episódios) | decil 0")
    for i in range(5):
        o = real[h, i]; y = o["y"]; fo = o["av"] & ~o["d0"]
        print(i, f"{100*y.mean():.1f} | {100*o['av'].mean():.0f} ({100*o['cob_tr']:.0f}) | {100*(y[o['av']].mean()-y.mean()):+.1f} |",
              f"{100*(y[fo].mean()-y[~o['d0']].mean()):+.1f} ({fo.sum()}, {ep(fo,o['data'],h)}) |",
              f"{100*(y[o['d0']].mean()-y.mean()):+.1f}" if o["d0"].any() else "—")
