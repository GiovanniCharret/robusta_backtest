"""Lê o estudo do KNN com outros k: quadro 1 (modelo contra régua), quadro 2 (modelo sozinho) e o predict."""
import os, pickle
import numpy as np
A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "ibov_k_out.pkl"), "rb"))
S, L, real, KS = d["S"], d["L"], d["real"], d["ks"]
ks = list(L); col = {k: i for i, k in enumerate(ks)}
V = np.array([[s[k] for k in ks] for s in S]); r = np.array([L[k] for k in ks])
mu, sd = np.nanmean(V, 0), np.nanstd(V, 0, ddof=1)
Z, z = (V - mu) / sd, (r - mu) / sd
REG, HS = ["d0", "d1", "d2", "zona"], [20, 45]
pv = lambda o, s: (1 + (s[~np.isnan(s)] >= o).sum()) / (1 + (~np.isnan(s)).sum())
# Quadro 1: 48 tentativas, desconto pelo máximo padronizado.
t1 = [col[h, f"knn{k}", g] for h in HS for k in KS for g in REG]
mx1 = np.nanmax(Z[:, t1], 1)
# Quadro 2: modelo sozinho = (modelo − régua) + (régua − taxa-base).
SO = {}
for h in HS:
    for k in KS:
        for g in REG:
            i, ir = col[h, f"knn{k}", g], col[h, "regua", g]
            SO[h, k, g] = (r[i] + r[ir], V[:, i] + V[:, ir])
Zs = np.array([(v[1] - np.nanmean(v[1])) / np.nanstd(v[1], ddof=1) for v in SO.values()]).T
mx2 = np.nanmax(Zs, 1)
print("n séries", len(S))
for h in HS:
    print(f"\n=== {h} pregões ===  régua sozinha:", {g: round(100 * r[col[h, 'regua', g]], 1) for g in REG})
    print("k    régua | contra régua: obs acaso p pdesc | sozinho: obs acaso p pdesc")
    for k in KS:
        for g in REG:
            i = col[h, f"knn{k}", g]; o, s = SO[h, k, g]
            zs = (o - np.nanmean(s)) / np.nanstd(s, ddof=1)
            print(f"{k:<4} {g:<5} | {100*r[i]:+6.1f} {100*mu[i]:+6.1f} {pv(r[i], V[:, i]):.3f} {(1+(mx1>=z[i]).sum())/(1+len(mx1)):.3f}"
                  f" | {100*o:+6.1f} {100*np.nanmean(s):+6.1f} {pv(o, s):.3f} {(1+(mx2>=zs).sum())/(1+len(mx2)):.3f}")
    print("predict: k | avisou% | acurácia menos sempre (obs, acaso, p)")
    for k in KS:
        i = col[h, f"knn{k}", "acu"]
        av = np.mean([real[h, j]["mod"][f"knn{k}"]["pred"].mean() for j in range(5) if (h, j) in real])
        print(f"  {k:<4} {100*av:5.1f} | {100*r[i]:+5.1f} {100*mu[i]:+5.1f} {pv(r[i], V[:, i]):.3f}")
