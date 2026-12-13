"""Baixa a lista líquida e o Ibovespa de novo (período máximo), limpa e peneira por divisão.
Registro de 13/12/2026 em planning/PLAN.md ("os papéis colados no setor e no Ibovespa")."""
import os, pickle
import pandas as pd
from robusta_ml import config
from robusta_ml.data import load_prices
from robusta_ml.qualidade_dados import apara_inicio, avalia_qualidade_por_divisao

AQUI = os.path.dirname(os.path.abspath(__file__))
DIV = [tuple(d) for d in config.SETUP_DIVISOES]  # as cinco divisões da validação encadeada


def parado(px):
    """Corta tudo até o último trecho de 20 pregões ou mais sem volume (papel parado)."""
    z = (px["Volume"] <= 0).astype(int)  # 1 nos dias sem negócio
    n = z.groupby((z != z.shift()).cumsum()).transform("sum") * z  # tamanho do trecho parado de cada dia
    l = px.index[n >= 20]  # dias dentro de trechos longos
    return px[px.index > l[-1]] if len(l) else px  # recomeça depois do último trecho longo


lista = pd.read_excel("scripts legados/src/entrada/tickers_liquidos.xlsx")["ticker"].str.upper().str.replace(".SA", "", regex=False)
out, nao = {}, []
for t in dict.fromkeys(lista):  # sem repetidos, na ordem da lista
    if t in {"BOVA11", "SMAL11", "IBOV11"}:  # fundos de índice não têm setor
        continue
    try:
        px = load_prices(f"{t}.SA", "max")  # preços frescos, período máximo
        px = apara_inicio(parado(px)) if len(px) else px  # a limpeza de sempre
        ok = {(r["inicio"], r["fim"]) for r in avalia_qualidade_por_divisao(px, DIV) if r["aprovado"]} if len(px) > 600 else set()
        if ok:
            out[t] = (px["Close"], ok)  # fechamento e as divisões aprovadas
        else:
            nao.append(t)
    except Exception as e:
        nao.append(f"{t} {type(e).__name__}: {e}"[:80])
ibov = load_prices("^BVSP", "max")["Close"].dropna()  # o Ibovespa
setor = pd.read_csv("src/output/setores.csv").set_index("ticker")["Setor"].to_dict()  # classificação de hoje
pickle.dump({"papeis": out, "ibov": ibov, "setor": setor}, open(os.path.join(AQUI, "dados.pkl"), "wb"))
print(len(out), "papéis com divisão aprovada | fora:", nao)
print("Ibovespa de", ibov.index[0].date(), "a", ibov.index[-1].date())
print({d[0][:4]: sum(d in v[1] for v in out.values()) for d in DIV})
print("sem setor:", [t for t in out if t not in setor])
