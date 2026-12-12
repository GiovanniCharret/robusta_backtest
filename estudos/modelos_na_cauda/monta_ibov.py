"""Página do estudo do Ibovespa: cinco modelos contra os decis 0, 1 e 2 da média de 90."""
import json
import os
import pickle
import re
from datetime import datetime

import numpy as np
import pandas as pd

from robusta_ml.sweep_decis import agrupa_episodios

A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "ibov_out.pkl"), "rb"))
S, L, real, close = d["S"], d["L"], d["real"], d["close"]
CAL = close.index
HS, DV = [20, 45], ["2006 a 2009", "2010 a 2013", "2014 a 2017", "2018 a 2021", "2022 a 2026"]
MODS, REG = ["logistica", "knn", "bayes", "arvore", "floresta"], ["d0", "d1", "d2", "zona"]
ks = list(L)
V = np.array([[s[k] for k in ks] for s in S])
r = np.array([L[k] for k in ks])
col = {k: i for i, k in enumerate(ks)}
mu, sd = np.nanmean(V, 0), np.nanstd(V, 0, ddof=1)
Z = (V - mu) / sd
z = (r - mu) / sd
tent = [col[h, n, g] for h in HS for n in MODS for g in REG]
mx = np.nanmax(Z[:, tent], 1)


def pv(obs, sim):
    sim = sim[~np.isnan(sim)]
    return round(float((1 + (sim >= obs).sum()) / (1 + len(sim))), 4)


def ep(datas, h):
    return len(agrupa_episodios(np.unique(CAL.get_indexer(pd.DatetimeIndex(datas))), h)) if len(datas) else 0


def r4(x):
    return None if x is None or np.isnan(x) else round(float(x), 4)


# Leituras principais: modelo contra régua, régua sozinha e modelo sozinho (modelo menos taxa-base = soma das duas).
T = {}
for h in HS:
    for g in REG:
        ir = col[h, "regua", g]
        T[f"{h}_regua_{g}"] = {"obs": r4(r[ir]), "ac": r4(mu[ir]), "dp": r4(sd[ir]), "p": pv(r[ir], V[:, ir]), "s": [r4(x) for x in V[:, ir]]}
        for n in MODS:
            i = col[h, n, g]
            sozinho = V[:, i] + V[:, ir]
            T[f"{h}_{n}_{g}"] = {"obs": r4(r[i]), "ac": r4(mu[i]), "dp": r4(sd[i]), "z": r4(z[i]), "p": pv(r[i], V[:, i]),
                                 "pd": round(float((1 + (mx >= z[i]).sum()) / (1 + len(mx))), 4), "s": [r4(x) for x in V[:, i]],
                                 "so": r4(r[i] + r[ir]), "so_ac": r4(np.nanmean(sozinho)), "so_p": pv(r[i] + r[ir], sozinho)}
    for n in MODS:
        i = col[h, n, "acu"]
        T[f"{h}_{n}_acu"] = {"obs": r4(r[i]), "ac": r4(mu[i]), "p": pv(r[i], V[:, i])}
# Detalhe por divisão, por horizonte.
DIV, DEC, DIA = {}, {}, {}
for h in HS:
    linhas, dec_tab, dias = [], [], []
    for i in range(5):
        R = real[h, i]
        y, dt = R["y"], R["data"]
        L1 = {"div": i, "dias": int(len(y)), "base": r4(y.mean()), "ep": ep(dt, h), "regua": {}, "mod": {}}
        for g in REG:
            m = R[g]
            L1["regua"][g] = {"n": int(m.sum()), "f": r4(y[m].mean()) if m.any() else None, "ep": ep(dt[m], h)}
        for n in MODS:
            M = R["mod"][n]
            p = M["pred"]
            L1["mod"][n] = {"mat": [int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum()), int((~p & ~y).sum())],
                            **{g: {"n": int(M[g].sum()), "f": r4(y[M[g]].mean()) if M[g].any() else None, "ep": ep(dt[M[g]], h),
                                   "dec": np.bincount(R["dec"][M[g]], minlength=10).tolist()} for g in REG}}
        linhas.append(L1)
        dec_tab.append([[int((R["dec"] == k).sum()), int((y & (R["dec"] == k)).sum()), ep(dt[R["dec"] == k], h)] for k in range(10)])
        for j in range(len(y)):
            dias.append([int((pd.Timestamp(dt[j]) - pd.Timestamp("1970-01-01")).days), i, int(R["dec"][j]), *[round(float(x), 2) for x in R["X"][j]],
                         *[round(float(R["mod"][n]["nota"][j]), 3) for n in MODS], "".join("1" if R["mod"][n]["d0"][j] else "0" for n in MODS),
                         "".join("1" if R["mod"][n]["zona"][j] else "0" for n in MODS), round(100 * float(R["ret"][j]), 1), int(y[j])])
    DIV[h], DEC[h], DIA[h] = linhas, dec_tab, dias
D = {"gerado": f"{datetime.now():%d/%m/%Y %H:%M}", "ini": str(close.index[0].date()), "fim": str(close.index[-1].date()), "T": T,
     "div": DIV, "dec": DEC, "dia": DIA, "mx": [round(float(x), 2) for x in mx], "n_sim": len(S)}
t = open(os.path.join(A, "knn_tpl.html"), encoding="utf-8").read()
cab = re.search(r'<link rel="stylesheet"[^>]+>', t).group(0) + "\n" + t[t.index("<style>"):t.index("</style>")]
cab += ".neg{background:color-mix(in srgb,var(--v3) var(--p),transparent)}.pos{background:color-mix(in srgb,var(--knn) var(--p),transparent)}</style>"
pag = open(os.path.join(A, "ibov_tpl.html"), encoding="utf-8").read().replace("{{CAB}}", cab)
js = json.dumps(D, separators=(",", ":"), allow_nan=False)
open("planning/html/modelos_ibovespa_decis.html", "w", encoding="utf-8", newline="\n").write(pag.replace("//VARRE", "").replace("{{DADOS}}", js))
VAR = "let e=0,n=0;for(const h of [20,45])for(const m of MO)for(const g of RG){E={h,m,g};tudo();n++;if(/undefined|NaN|>null</.test(document.querySelector('.env').innerHTML))e++}document.title='ERROS '+e+' de '+n;"
open(os.path.join(A, "varre_ibov.html"), "w", encoding="utf-8").write(pag.replace("//VARRE", VAR).replace("{{DADOS}}", js))
print("MB", round(len(js) / 1e6, 2))
