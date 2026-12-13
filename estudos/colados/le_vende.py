"""Lê o aprofundamento do caso (b): proteção com desconto, escada, venda, divisões; grava a planilha dos episódios."""
import os, pickle
import numpy as np
import pandas as pd
from colados import REFS, QS, HS, DIV
from vende import SUF

A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "saida_vende" + SUF + ".pkl"), "rb"))
S, L, x, tick, datas = d["S"], d["L"], d["extra"], d["tick"], d["datas"]
pv = lambda o, s: (1 + (np.asarray(s) >= o).sum()) / (1 + len(s))  # igual ou maior
NOME = {"ibov": "Ibovespa", "setor": "setor"}

# Principal: proteção do terço mais colado, 8 testes, desconto pelo máximo padronizado.
T = [((ref, 2), q, h) for ref in REFS for q in QS for h in HS]
r = np.array([L[g, q, h, "prot"] for g, q, h in T])
V = np.array([[s[g, q, h, "prot"] for g, q, h in T] for s in S])
mu, sd = V.mean(0), V.std(0, ddof=1)
mx = ((V - mu) / sd).max(1)
p = np.array([pv(r[j], V[:, j]) for j in range(len(T))])
pdsc = np.array([pv((r[j] - mu[j]) / sd[j], mx) for j in range(len(T))])
linhas = []
print("séries", len(S))
for j, (g, q, h) in enumerate(T):
    dv = L[g, q, h, "div"]; pos = int(np.sum(dv[~np.isnan(dv)] > 0))
    esc = L[g, q, h, "escada"]; pesc = pv(esc, [s[g, q, h, "escada"] for s in S])
    rel = L[g, q, h, "rel"]; prel = pv(-rel, [-s[g, q, h, "rel"] for s in S])  # lado de baixo
    lv = [L[(g[0], v), q, h, "prot"] for v in (0, 1, 2)]
    passa = pdsc[j] < 0.05 and pos >= 4
    venda = passa and L[g, q, h, "ret"] < 0 and L[g, q, h, "caiu"] > 0.5
    linhas.append({"referência": NOME[g[0]], "corte": q, "horizonte": h, "proteção (pontos)": 100 * r[j],
                   "acaso (pontos)": 100 * mu[j], "valor-p cru": p[j], "valor-p com desconto": pdsc[j],
                   "divisões positivas": pos, **{f"divisão {DIV[k][0][:4]}": 100 * dv[k] for k in range(len(DIV))},
                   "terço menos colado": 100 * lv[0], "terço do meio": 100 * lv[1], "terço mais colado": 100 * lv[2],
                   "escada (pontos)": 100 * esc, "valor-p da escada": pesc,
                   "retorno menos o do papel (%)": 100 * rel, "valor-p do retorno": prel,
                   "retorno médio (%)": 100 * L[g, q, h, "ret"], "caiu (%)": 100 * L[g, q, h, "caiu"],
                   "dias-papel (mediana das janelas)": L[g, q, h, "dias"], "passa": passa, "serve para vender": venda})
    print(f"{NOME[g[0]]:<8} {q:.3f} h{h}: proteção {100*r[j]:+5.1f} (acaso {100*mu[j]:+4.1f}) p {p[j]:.3f} desc {pdsc[j]:.3f}"
          f" | div {' '.join('  .  ' if np.isnan(v) else f'{100*v:+5.1f}' for v in dv)} ({pos}/5)"
          f" | terços {' '.join(f'{100*v:+5.1f}' for v in lv)} escada p {pesc:.3f}"
          f" | ret {100*L[g,q,h,'ret']:+5.2f}% rel {100*rel:+5.2f} (p {prel:.3f}) caiu {100*L[g,q,h,'caiu']:.0f}%"
          f" | passa {passa} venda {venda}")
print("v3 inteira, para comparar:", {(q, h): (round(100 * L['v3', q, h, 'prot'], 1), round(100 * L['v3', q, h, 'caiu'])) for q in QS for h in HS})

# Episódios do terço mais colado, média de 90: dias do mesmo papel separados por até h pregões juntam.
setor = pickle.load(open(os.path.join(A, "dados.pkl"), "rb"))["setor"]
ep = []
df = pd.DataFrame(x["lista"], columns=["ref", "q", "h", "j", "t", "r"]).sort_values(["ref", "q", "h", "j", "t"])
for (ref, q, h, j), g in df.groupby(["ref", "q", "h", "j"]):
    t, rr = g["t"].to_numpy(), g["r"].to_numpy()
    corte = np.flatnonzero(np.diff(t) > h) + 1
    for a, b in zip(np.r_[0, corte], np.r_[corte, len(t)]):
        ep.append({"referência": NOME[ref], "corte": q, "horizonte": h, "papel": tick[j], "setor": setor[tick[j]],
                   "início": datas[t[a]].date(), "fim": datas[t[b - 1]].date(), "dias": b - a,
                   "retorno médio (%)": 100 * rr[a:b].mean(), "caiu (%)": 100 * (rr[a:b] <= 0).mean()})
ep = pd.DataFrame(ep).sort_values(["referência", "corte", "horizonte", "início"])
print("\nepisódios (papel a papel), média de 90:", ep.groupby(["referência", "corte", "horizonte"]).size().to_dict())
dic = pd.DataFrame([
    ("proteção (pontos)", "frequência de 'caiu' (retorno em h pregões menor ou igual a zero) nos dias do grupo, menos a taxa de queda do próprio papel na divisão; média das nove janelas"),
    ("acaso (pontos)", "a mesma medida, média das 200 séries sorteadas (direção sorteada, uma moeda por data)"),
    ("valor-p cru / com desconto", "fração das séries sorteadas com valor igual ou maior; com desconto: contra o maior dos 8 testes em cada série"),
    ("divisão AAAA", "proteção só na divisão que começa naquele ano"),
    ("terço menos colado / do meio / mais colado", "proteção do caso (b) em cada terço da correlação com a referência, medida no treino"),
    ("escada", "terço mais colado menos o menos colado, com o valor-p de ser igual ou maior no acaso"),
    ("retorno menos o do papel", "retorno médio em h pregões nos dias do grupo menos o retorno médio do papel na divisão; valor-p do lado de baixo"),
    ("retorno médio / caiu (%)", "valores absolutos nos dias do grupo; vender a descoberto exige retorno negativo e 'caiu' acima de 50%"),
    ("passa / serve para vender", "critério registrado: desconto abaixo de 0,05 e 4 de 5 divisões positivas; venda: além disso, retorno negativo e caiu acima de 50%"),
    ("aba episodios", "dias do terço mais colado na média de 90, juntados por papel quando separados por até h pregões"),
], columns=["coluna", "o que é"])
with pd.ExcelWriter(os.path.join("src", "output", "colado_descolado" + SUF + "_resultado.xlsx")) as w:
    pd.DataFrame(linhas).to_excel(w, sheet_name="principais", index=False)
    ep.to_excel(w, sheet_name="episodios", index=False)
    dic.to_excel(w, sheet_name="dicionario", index=False)
print("planilha: src/output/colado_descolado_resultado.xlsx")
