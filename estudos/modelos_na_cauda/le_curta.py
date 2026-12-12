"""Lê a ponta short: ranking contra o decil 9 e a zona 7 a 9, com desconto pelas 112 tentativas, e o critério de indício."""
import os, pickle
import numpy as np
from curta import COMBOS, KS, HS, REGUAS
A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "curta_out.pkl"), "rb"))
S, L, real = d["S"], d["L"], d["real"]
nome = lambda c: "+".join(map(str, c))
T = [(h, c, k, g) for h in HS for c in COMBOS for k in KS for g in REGUAS]
V = np.array([[s[t] for t in T] for s in S]); r = np.array([L[t] for t in T])
mu, sd = np.nanmean(V, 0), np.nanstd(V, 0, ddof=1)
z = (r - mu) / sd; mx = np.nanmax((V - mu) / sd, 1)
p = np.array([(1 + (V[:, j] >= r[j]).sum()) / (1 + len(V)) for j in range(len(T))])
pd_ = np.array([(1 + (mx >= z[j]).sum()) / (1 + len(mx)) for j in range(len(T))])
pv = lambda o, s: (1 + (np.asarray(s) >= o).sum()) / (1 + len(s))
print("séries", len(S), "| menor valor-p cru", round(p.min(), 3), "| menor com desconto", round(pd_.min(), 3))
for h in HS:
    for g in REGUAS:
        s = [x[h, "regua", g] for x in S]; s2 = [-x[h, "regua_ret", g] for x in S]
        print(f"régua sozinha {h} {g}: caiu menos taxa {100*L[h,'regua',g]:+.1f} (acaso {100*np.mean(s):+.1f}, p {pv(L[h,'regua',g], s):.3f}) |"
              f" retorno menos média {100*L[h,'regua_ret',g]:+.2f} (p de ganhar menos {pv(-L[h,'regua_ret',g], s2):.3f})")
print("\nos 15 melhores:")
for j in np.argsort(-z)[:15]:
    h, c, k, g = T[j]
    dv = []
    for i in range(5):
        o = real[h, i]; a = o["av"][c, k, g]
        dv.append(o["y"][a].mean() - o["y"][o[g]].mean() if a.any() and o[g].any() else np.nan)
    pos = sum(x > 0 for x in dv)
    print(f"{h:>2} {nome(c):<12} k{k:<3} {g:<4}: {100*r[j]:+6.1f} (acaso {100*mu[j]:+5.1f}) p {p[j]:.3f} desc {pd_[j]:.3f} | ret {100*L[h,c,k,g,'ret']:+.2f}"
          f" | sozinho {100*L[h,c,k,g,'so']:+5.1f} cob {100*L[h,c,k,g,'cob']:.0f}% | divisões {' '.join(f'{100*x:+.0f}' for x in dv)} ({pos}/5 positivas)")
ind = [T[j] for j in range(len(T)) if p[j] < 0.05]
print("\nvalor-p cru abaixo de 0,05:", len(ind))
