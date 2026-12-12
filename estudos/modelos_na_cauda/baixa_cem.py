"""Baixa a lista e guarda SÓ preços até 31/12/2021 (2022+ trancado)."""
import os, pickle
import pandas as pd
from robusta_ml import config
from robusta_ml.data import load_prices
from robusta_ml.qualidade_dados import apara_inicio, avalia_qualidade_por_divisao
AQUI = os.path.dirname(os.path.abspath(__file__)); TRAVA = pd.Timestamp("2021-12-31"); DIV = config.SETUP_DIVISOES[:4]
def parado(px):
    z = (px["Volume"] <= 0).astype(int); n = z.groupby((z != z.shift()).cumsum()).transform("sum") * z
    l = px.index[n >= 20]
    return px[px.index > l[-1]] if len(l) else px
lista = pd.read_excel("scripts legados/src/entrada/tickers_liquidos.xlsx")["ticker"].str.upper().str.replace(".SA", "", regex=False)
out, nao = {}, []
for t in dict.fromkeys(lista):
    if t in {"BOVA11", "SMAL11", "IBOV11"}: continue
    try:
        px = load_prices(f"{t}.SA", "max"); px = px[px.index <= TRAVA]
        px = apara_inicio(parado(px)) if len(px) else px
        d = {(r["inicio"], r["fim"]) for r in avalia_qualidade_por_divisao(px, DIV) if r["aprovado"]} if len(px) > 600 else set()
        if d: out[t] = (px["Close"], d)
        else: nao.append(t)
    except Exception as e: nao.append(f"{t} {type(e).__name__}: {e}"[:80])
pickle.dump(out, open(os.path.join(AQUI, "cem_ate2021.pkl"), "wb"))
print(len(lista), "na lista |", len(out), "com divisão aprovada até 2021 | fora:", nao)
print({d[0][:4]: sum(tuple(d) in v[1] or d in v[1] for v in out.values()) for d in map(tuple, DIV)}, [t for t in ("VALE3","PETR4","BBDC3","LREN3","KLBN11") if t in out])
