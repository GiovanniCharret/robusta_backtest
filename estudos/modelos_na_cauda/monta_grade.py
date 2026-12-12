"""Página da grade do KNN."""
import json
import os
import pickle
import re
from datetime import datetime

import numpy as np
import pandas as pd

from robusta_ml.sweep_decis import agrupa_episodios

A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "grade_out.pkl"), "rb"))
S, M, C, real, CAL = d["S"], d["M"], d["comb"], d["real"], d["CAL"]
EPOCA, ND = pd.Timestamp("1970-01-01"), 4
mu, sd = S["dif"].mean(0), S["dif"].std(0, ddof=1)
z, Z = (M["dif"] - mu) / sd, (S["dif"] - mu) / sd
P = {n: (1 + (S[n] >= M[n]).sum(0)) / (1 + (~np.isnan(S[n])).sum(0)) for n in ("dif", "acu", "kexc", "vexc", "kraz", "vraz")}
ok = M["fala"] >= .5
mx = {"e": np.where(S["fala"] >= .5, Z, -99).max(1), "l": Z.max(1)}
pdes = {a: [(1 + int((m >= v).sum())) / 501 for v in z] for a, m in mx.items()}


def ep(dt, h):
    return len(agrupa_episodios(np.unique(CAL.get_indexer(pd.DatetimeIndex(dt))), h)) if len(dt) else 0


def f(a, n=4):
    return [None if np.isnan(v) else round(float(v), n) for v in a]


ordem = {"l": [int(x) for x in np.argsort(-z)], "e": [int(x) for x in np.argsort(-z) if ok[x]]}
T = []
for c, (h, q, w, k) in enumerate(C):
    R = real[h, q, w]
    y, i, m = R["y"], R["i"], R["V"][k] > .5

    def mat(s):
        return [int((m & y & s).sum()), int((m & ~y & s).sum()), int((~m & y & s).sum()), int((~m & ~y & s).sum())]
    dv = []
    for g in range(ND):
        s = i == g
        a = mat(s)
        dv.append({"m": a, "ep": ep(R["d"][s], h), "epk": ep(R["d"][s & m], h), "dif": round(float(M["difdiv"][c][g]), 4)})
        # Conferência independente da diferença de cada divisão.
        e = a[0] / (a[0] + a[1]) - (a[0] + a[2]) / sum(a) if a[0] + a[1] else 0
        assert abs(e - M["difdiv"][c][g]) < 1e-9
    r4 = {n: round(float(M[n][c]), 4) for n in ("dif", "fala", "acu", "kexc", "vexc", "kraz", "vraz")}
    T.append({"c": [h, q, w, k], "z": round(float(z[c]), 3), "ac": round(float(mu[c]), 4), "sd": round(float(sd[c]), 4), **r4,
              "p": {n: round(float(P[n][c]), 4) for n in P}, "pe": round(pdes["e"][c], 4) if ok[c] else None, "pl": round(pdes["l"][c], 4),
              "m": mat(np.ones(len(y), bool)), "ep": ep(R["d"], h), "epk": ep(R["d"][m], h), "div": dv,
              "s": [round(100 * float(v), 1) for v in S["dif"][:, c]], "ck": f(M["capk"][c], 3), "cv": f(M["capv"][c], 3),
              "bk": [f(np.nanpercentile(S["capk"][:, c], x, axis=0), 3) for x in (5, 95)],
              "bv": [f(np.nanpercentile(S["capv"][:, c], x, axis=0), 3) for x in (5, 95)]})
INF = {f"{h}_{q}_{w}": [[x["papeis"], x["treino_cauda"], round(x["alta_treino"], 4), round(x["base_todos"], 4)] for x in R["inf"]] for (h, q, w), R in real.items()}
dez = sorted(set(ordem["l"][:10]) | set(ordem["e"][:10]), key=lambda c: -z[c])
DIA = {}
for c in dez:
    h, q, w, k = C[c]
    R = real[h, q, w]
    o = np.lexsort((R["j"], R["d"]))
    DIA[c] = {"t": [int(x) for x in (pd.DatetimeIndex(R["d"][o]) - EPOCA).days], "j": R["j"][o].tolist(), "i": "".join(map(str, R["i"][o])),
              "z": np.round(R["z"][o], 2).tolist(), "n": np.round(100 * R["nota"][o], 2).tolist(), "v": np.round(R["V"][k][o], 3).tolist(),
              "r": np.round(100 * R["ret"][o], 1).tolist(), "y": "".join("1" if a else "0" for a in R["y"][o]),
              "k": "".join("1" if a else "0" for a in R["V"][k][o] > .5)}
D = {"gerado": f"{datetime.now():%d/%m/%Y %H:%M}", "papeis": d["papeis"], "T": T, "ordem": ordem, "inf": INF, "dia": DIA,
     "mx": {a: f(m, 2) for a, m in mx.items()}, "iguais": ordem["l"] == ordem["e"]}
t = open(os.path.join(A, "knn_tpl.html"), encoding="utf-8").read()
cab = re.search(r'<link rel="stylesheet"[^>]+>', t).group(0) + "\n" + t[t.index("<style>"):t.index("</style>")]
cab += ".neg{background:color-mix(in srgb,var(--v3) var(--p),transparent)}.pos{background:color-mix(in srgb,var(--knn) var(--p),transparent)}</style>"
pag = open(os.path.join(A, "grade_tpl.html"), encoding="utf-8").read().replace("{{CAB}}", cab)
js = json.dumps(D, separators=(",", ":"), allow_nan=False)
open("planning/html/knn_grade_uma_media.html", "w", encoding="utf-8", newline="\n").write(pag.replace("//VARRE", "").replace("{{DADOS}}", js))
VAR = "let e=0;for(let i=0;i<D.T.length;i++){S=i;tudo();if(/undefined|NaN|>null</.test(document.querySelector('.env').innerHTML))e++}document.title='ERROS '+e+' de '+D.T.length;"
open(os.path.join(A, "varre.html"), "w", encoding="utf-8").write(pag.replace("//VARRE", VAR).replace("{{DADOS}}", js))
print("MB", len(js) / 1e6, "iguais", D["iguais"], "fala mín", M["fala"].min(), "dia a dia", [len(x["t"]) for x in DIA.values()])
sp = (500 - np.argsort(np.argsort(S["dif"], 0), 0)) / 500
cont = (sp < .05).sum(1)
print("p<5% real", (P["dif"] < .05).sum(), "p mín", P["dif"].min(), "séries com zero:", (cont == 0).mean(), "séries com máximo abaixo do real", (mx["l"] < z.max()).sum())
for w in (5, 10, 20, 30, 45, 60, 90, 130, 200):
    a = T[C.index((45, .025, w, 5))]
    print(w, "dif", round(100 * a["dif"], 1), "p", a["p"]["dif"], "divs", [round(100 * x["dif"], 1) for x in a["div"]], "v3 exc", round(100 * a["vexc"], 1), "p", a["p"]["vexc"], "dias", sum(a["m"]), "ep", a["ep"])
