"""Lê a varredura dos papéis colados: os 16 principais com desconto, o critério de indício e as secundárias."""
import os, pickle
import numpy as np
from robusta_ml.sweep_decis import agrupa_episodios
from colados import REFS, CASOS, QS, HS, DIV

A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "saida.pkl"), "rb"))
S, L, x = d["S"], d["L"], d["extra"]
pv = lambda o, s: (1 + (np.asarray(s) >= o).sum()) / (1 + len(s))  # valor-p unilateral: igual ou maior


def bloco(reg, desconto):
    T = [((ref, reg, c), q, h) for ref in REFS for c in CASOS for q in QS for h in HS]
    r = np.array([L[g, q, h, "dif"] for g, q, h in T])
    V = np.array([[s[g, q, h, "dif"] for g, q, h in T] for s in S])
    mu, sd = np.nanmean(V, 0), np.nanstd(V, 0, ddof=1)
    p = np.array([pv(r[j], V[:, j][~np.isnan(V[:, j])]) if not np.isnan(r[j]) else np.nan for j in range(len(T))])
    if desconto:
        mx = np.nanmax((V - mu) / sd, 1)
        pdsc = np.array([pv((r[j] - mu[j]) / sd[j], mx) for j in range(len(T))])
    print(f"\n=== forte = {reg} ({'principal, com desconto' if desconto else 'secundária, sem desconto'}); séries {len(S)}")
    for j, (g, q, h) in enumerate(T):
        if np.isnan(r[j]):
            print(f"{g[0]:<5} caso {g[2]} corte {q:.3f} h{h}: sem papel no grupo"); continue
        dv = L[g, q, h, "difdiv"]
        sinal = int(np.sum(np.sign(dv[~np.isnan(dv)]) == np.sign(r[j])))
        extra = f" desc {pdsc[j]:.3f}" if desconto else ""
        print(f"{g[0]:<5} caso {g[2]} corte {q:.3f} h{h}: grupo {100*L[g,q,h]:+5.1f} v3 {100*L['v3',q,h]:+5.1f} | dif {100*r[j]:+5.1f}"
              f" (acaso {100*mu[j]:+5.1f}) p {p[j]:.3f}{extra} | divisões {' '.join('  .  ' if np.isnan(v) else f'{100*v:+5.1f}' for v in dv)}"
              f" ({sinal} com o mesmo sinal)")
    ind = [T[j] for j in range(len(T)) if p[j] < 0.05 and np.sum(np.sign(L[T[j][0], T[j][1], T[j][2], "difdiv"]) == np.sign(r[j])) >= 4]
    print("indício pelo critério (cru < 0,05 e 4 de 5 divisões com o mesmo sinal):", ind or "nenhum")


bloco("terco", True)
bloco("07", False)
bloco("085", False)
print("\npapéis no grupo forte por divisão:", {(ref, reg): [int(x['forte'][ref, reg, k].sum()) for k in range(len(DIV))]
                                              for ref in REFS for reg in ("terco", "07", "085")})
print("\ndias e episódios de mercado (média de 90):")
for q in QS:
    for h in HS:
        for g in ["v3"] + [(ref, "terco", c) for ref in REFS for c in CASOS]:
            dd = x["dias"].get((g, q, h), [])
            u = np.unique(dd)
            print(f"  corte {q:.3f} h{h} {str(g):<26}: {len(dd):5d} dias-papel, {len(u):4d} datas, {len(agrupa_episodios(u, h)) if len(u) else 0:3d} episódios")
# Quem é forte na divisão mais recente, com a correlação do treino
k = len(DIV) - 1
for ref in REFS:
    c = x["corr"][k][ref]; f = x["forte"][ref, "terco", k]
    top = sorted([(c[j], d["tick"][j]) for j in np.flatnonzero(f)], reverse=True)
    print(f"\nterço forte, {ref}, divisão {DIV[k][0][:4]}:", ", ".join(f"{t} {v:.2f}" for v, t in top))
