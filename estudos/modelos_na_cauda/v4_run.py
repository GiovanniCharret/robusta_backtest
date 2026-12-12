"""KNN no decil 0 da v4 (18 bancos e elétricas), 45 pregões — estudo de 01/12/2026. Preços até 31/12/2021.
Uso: v4_run.py baixa | v4_run.py roda"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

import grade_run as g
from robusta_ml import config
from robusta_ml.data import load_prices
from robusta_ml.qualidade_dados import apara_inicio, avalia_qualidade_por_divisao

TRAVA = pd.Timestamp("2021-12-31")
ARQ = os.path.join(g.AQUI, "v4_ate2021.pkl")
PAP = [t for s in config.SETORES_V4.values() for t in s]
g.HS, g.QS = [config.SETORES_HORIZONTE], [config.SETORES_PERCENTIL]
g.COMB = [(h, q, w, k) for h in g.HS for q in g.QS for w in g.JAN for k in g.KS]
SEM, N_SIM = 34000, 500

if sys.argv[1] == "baixa":
    out, fora = {}, []
    for t in PAP:
        px = load_prices(f"{t}.SA", "max")
        px = px[px.index <= TRAVA]
        z = (px["Volume"] <= 0).astype(int)
        n = z.groupby((z != z.shift()).cumsum()).transform("sum") * z
        lg = px.index[n >= 20]
        px = apara_inicio(px[px.index > lg[-1]] if len(lg) else px)
        d = {(r["inicio"], r["fim"]) for r in avalia_qualidade_por_divisao(px, list(map(list, g.DIV)))} if len(px) > 600 else set()
        d = {(r["inicio"], r["fim"]) for r in avalia_qualidade_por_divisao(px, list(map(list, g.DIV))) if r["aprovado"]} if d else set()
        (out.__setitem__(t, (px["Close"], d)) if d else fora.append(t))
    pickle.dump(out, open(ARQ, "wb"))
    print(len(out), "com divisão aprovada; fora:", fora)
else:
    b = pickle.load(open(ARQ, "rb"))
    closes = {t: v[0] for t, v in b.items()}
    aprov = {t: {tuple(x) for x in v[1]} for t, v in b.items()}
    CAL = pd.DatetimeIndex(sorted(set().union(*[c.index for c in closes.values()])))
    assert CAL[-1] <= TRAVA
    S, t0 = {}, time.time()
    for s in range(N_SIM):
        for n, v in g.mede(g.roda(g.falsos(closes, CAL, SEM + s), aprov)).items():
            if n != "difdiv":
                S.setdefault(n, []).append(v)
        if s % 100 == 0:
            print("sim", s, f"{time.time() - t0:.0f}s", flush=True)
    S = {n: np.array(v) for n, v in S.items()}
    real = g.roda(closes, aprov, True)
    assert max(R["d"].max() for R in real.values()) <= np.datetime64("2021-12-31")
    pickle.dump({"S": S, "real": real, "M": g.mede(real), "CONF": g.CONF, "papeis": list(closes), "CAL": CAL, "comb": g.COMB},
                open(os.path.join(g.AQUI, "v4_out.pkl"), "wb"))
    print("sklearn: maior diferença", max(c[0] for c in g.CONF), "ajustes", len(g.CONF), "FIM", f"{time.time() - t0:.0f}s")
