"""Baixa a lista nova (src/entrada/tickers_liquidos_pro.xlsx, 13/12/2026), limpa e peneira por divisão, e grava
dados_pro.pkl com o grupo e a controladora de cada papel. Os fundos de índice ficam de fora (não têm grupo)."""
import os, pickle
import pandas as pd
from robusta_ml import config
from robusta_ml.data import load_prices
from robusta_ml.qualidade_dados import apara_inicio, avalia_qualidade_por_divisao

AQUI = os.path.dirname(os.path.abspath(__file__))
DIV = [tuple(d) for d in config.SETUP_DIVISOES]  # as cinco divisões
LISTA = "src/entrada/tickers_liquidos_pro.xlsx"


def parado(px):
    """Corta tudo até o último trecho de 20 pregões ou mais sem volume (a limpeza de baixa.py)."""
    z = (px["Volume"] <= 0).astype(int)
    n = z.groupby((z != z.shift()).cumsum()).transform("sum") * z
    l = px.index[n >= 20]
    return px[px.index > l[-1]] if len(l) else px


def main():
    lista = pd.read_excel(LISTA, sheet_name="tickers")
    lista = lista[lista["grupo"] != "etf"]
    out, nao = {}, []
    for t in lista["ticker"]:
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
    ibov = load_prices("^BVSP", "max")["Close"].dropna()
    info = lista.set_index("ticker")[["grupo", "controladora"]].fillna("").to_dict("index")
    pickle.dump({"papeis": out, "ibov": ibov, "info": info}, open(os.path.join(AQUI, "dados_pro.pkl"), "wb"))
    print(len(out), "de", len(lista), "com divisão aprovada | fora:", nao)
    print({d[0][:4]: sum(d in v[1] for v in out.values()) for d in DIV})


if __name__ == "__main__":
    main()
