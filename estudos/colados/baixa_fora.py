"""Baixa os papéis FORA da lista (liquidez de R$ 1 milhão por dia ou mais, uma classe por empresa), limpa e peneira.
Setores da mesma fonte pública da liquidez. Registro de 13/12/2026 em planning/PLAN.md. Uso: baixa_fora.py <setores_fora.csv>"""
import os, pickle, sys
import pandas as pd
from robusta_ml.data import load_prices
from robusta_ml.qualidade_dados import apara_inicio, avalia_qualidade_por_divisao
from robusta_ml import config

AQUI = os.path.dirname(os.path.abspath(__file__))
DIV = [tuple(d) for d in config.SETUP_DIVISOES]  # as cinco divisões


def parado(px):
    """A mesma limpeza de baixa.py (copiada: importar baixa.py baixaria a lista de novo)."""
    z = (px["Volume"] <= 0).astype(int)
    n = z.groupby((z != z.shift()).cumsum()).transform("sum") * z
    l = px.index[n >= 20]
    return px[px.index > l[-1]] if len(l) else px

AJUSTE = {"Serv.Méd.Hospit. Análises e Diagnósticos": "ServMédHospit Análises e Diagnósticos00"}  # o nome que a lista usa
st = pd.read_csv(sys.argv[1])  # ticker, Setor, Subsetor
st["Setor"] = st["Setor"].replace(AJUSTE)
out, nao = {}, []
for t in st["ticker"]:
    try:
        px = load_prices(f"{t}.SA", "max")  # preços frescos, período máximo
        px = apara_inicio(parado(px)) if len(px) else px
        ok = {(r["inicio"], r["fim"]) for r in avalia_qualidade_por_divisao(px, DIV) if r["aprovado"]} if len(px) > 600 else set()
        if ok:
            out[t] = (px["Close"], ok)
        else:
            nao.append(t)
    except Exception as e:
        nao.append(f"{t} {type(e).__name__}"[:40])
pickle.dump({"papeis": out, "setor": st.set_index("ticker")["Setor"].to_dict()}, open(os.path.join(AQUI, "dados_fora.pkl"), "wb"))
print(len(out), "de", len(st), "com divisão aprovada | fora:", nao)
print({d[0][:4]: sum(d in v[1] for v in out.values()) for d in DIV})
