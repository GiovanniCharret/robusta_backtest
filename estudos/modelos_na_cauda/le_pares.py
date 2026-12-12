"""Lê o estudo das médias duas a duas: ranking contra os decis 1 e 2, com desconto pelas 112 tentativas."""
import os, pickle
import numpy as np
A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "pares_out.pkl"), "rb"))
S, L = d["S"], d["L"]
from pares import COMBOS, KS, HS
nome = lambda c: "+".join(map(str, c))
T = [(h, c, k, g) for h in HS for c in COMBOS for k in KS for g in (1, 2)]
V = np.array([[s[t] for t in T] for s in S]); r = np.array([L[t] for t in T])
mu, sd = np.nanmean(V, 0), np.nanstd(V, 0, ddof=1)
z = (r - mu) / sd; mx = np.nanmax((V - mu) / sd, 1)
p = np.array([(1 + (V[:, j] >= r[j]).sum()) / (1 + len(V)) for j in range(len(T))])
pd_ = np.array([(1 + (mx >= z[j]).sum()) / (1 + len(mx)) for j in range(len(T))])
print("séries", len(S), "| réguas sozinhas:", {(h, g): round(100 * L[h, "regua", g], 1) for h in HS for g in (1, 2)})
print("menor valor-p cru", p.min(), "| menor com desconto", pd_.min())
print("\nos 15 melhores por nota padronizada:")
for j in np.argsort(-z)[:15]:
    h, c, k, g = T[j]
    print(f"{h:>2} {nome(c):<12} k{k:<3} decil {g}: {100*r[j]:+6.1f} (acaso {100*mu[j]:+5.1f}) p {p[j]:.3f} desc {pd_[j]:.3f} | sozinho {100*L[h,c,k,'so']:+5.1f} cob {100*L[h,c,k,'cob']:.0f}%")
print("\nreferência, quatro médias:")
for j, (h, c, k, g) in enumerate(T):
    if c == (20, 50, 90, 200):
        print(f"{h:>2} k{k:<3} decil {g}: {100*r[j]:+6.1f} p {p[j]:.3f} desc {pd_[j]:.3f}")
print("\nmatriz contra o decil 1 (valor-p cru), por combinação × k:")
for h in HS:
    print(h, "pregões")
    for c in COMBOS:
        print(f"  {nome(c):<12}", " ".join(f"{100*L[h,c,k,1]:+5.1f}({p[T.index((h,c,k,1))]:.2f})" for k in KS))
