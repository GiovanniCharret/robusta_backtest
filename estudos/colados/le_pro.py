"""Lê o teste com os grupos do usuário e a lista pro: o teste único, a descrição e os episódios; grava a planilha."""
import os, pickle
import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from colados import QS, HS, DIV

A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "saida_pro.pkl"), "rb"))
S, L, datas, info = d["S"], d["L"], d["datas"], d["info"]
pv = lambda o, s: (1 + (np.asarray(s) >= o).sum()) / (1 + len(s))
linhas = []
print("séries", len(S))
for q in QS:
    for h in HS:
        g = (2, q, h)
        r, sim = L[2, q, h, "prot"], [s[2, q, h, "prot"] for s in S]
        dv = L[2, q, h, "div"]; com = dv[~np.isnan(dv)]
        unico = (q, h) == (0.025, 45)
        passa = pv(r, sim) < 0.05 and (com > 0).sum() >= 4
        venda = passa and L[2, q, h, "ret"] < 0 and L[2, q, h, "caiu"] > 0.5
        prel = pv(-L[2, q, h, "rel"], [-s[2, q, h, "rel"] for s in S])
        terc = [L[v, q, h, "prot"] for v in (0, 1, 2)]
        linhas.append({"corte": q, "horizonte": h, "teste": "ÚNICO" if unico else "descrição",
                       "proteção (pontos)": 100 * r, "acaso (pontos)": 100 * np.mean(sim), "valor-p": pv(r, sim),
                       **{f"divisão {DIV[k][0][:4]}": 100 * dv[k] for k in range(len(DIV))},
                       "terço menos colado": 100 * terc[0], "terço do meio": 100 * terc[1], "terço mais colado": 100 * terc[2],
                       "retorno médio (%)": 100 * L[2, q, h, "ret"], "caiu (%)": 100 * L[2, q, h, "caiu"],
                       "retorno menos o do papel (%)": 100 * L[2, q, h, "rel"], "valor-p do retorno": prel,
                       "dias-papel (mediana das janelas)": L[2, q, h, "dias"], "passa": passa if unico else "",
                       "serve para vender": venda if unico else ""})
        print(f"{'>>' if unico else '  '} {q:.3f} h{h}: proteção {100*r:+5.1f} (acaso {100*np.mean(sim):+4.1f}) p {pv(r, sim):.3f}"
              f" | div {' '.join('  .  ' if np.isnan(v) else f'{100*v:+5.1f}' for v in dv)}"
              f" | terços {' '.join(f'{100*v:+5.1f}' for v in terc)} | ret {100*L[2,q,h,'ret']:+6.2f}% caiu {100*L[2,q,h,'caiu']:.0f}%"
              f" rel {100*L[2,q,h,'rel']:+5.2f} (p {prel:.3f}) dias {L[2,q,h,'dias']:.0f}" + (f" | passa {passa} venda {venda}" if unico else ""))
ep = []
df = pd.DataFrame(d["lista"], columns=["q", "h", "t", "pos", "r"]).sort_values(["q", "h", "t", "pos"])
for (q, h, t), g in df.groupby(["q", "h", "t"]):
    p, rr = g["pos"].to_numpy(), g["r"].to_numpy()
    corte = np.flatnonzero(np.diff(p) > h) + 1
    for a, b in zip(np.r_[0, corte], np.r_[corte, len(p)]):
        ep.append({"corte": q, "horizonte": h, "papel": t, "grupo": info[t]["grupo"], "início": datas[p[a]].date(),
                   "fim": datas[p[b - 1]].date(), "dias": b - a, "retorno médio (%)": round(100 * rr[a:b].mean(), 1),
                   "caiu (%)": round(100 * (rr[a:b] <= 0).mean())})
ep = pd.DataFrame(ep).sort_values(["corte", "horizonte", "início"])
print("\nepisódios (média de 90): curtos (até 9 dias) e longos (10 ou mais), e quantos caíram (caiu acima de 50%)")
for (q, h), g in ep.groupby(["corte", "horizonte"]):
    c, l_ = g[g["dias"] < 10], g[g["dias"] >= 10]
    print(f"  {q:.3f} h{h}: {len(g)} episódios | curtos {len(c)} (caíram {int((c['caiu (%)'] > 50).sum())}) | longos {len(l_)} (caíram {int((l_['caiu (%)'] > 50).sum())})")
x0 = ep[(ep["corte"] == 0.025) & (ep["horizonte"] == 45)]
print("\nepisódios do teste único:\n" + x0.drop(columns=["corte", "horizonte"]).to_string(index=False))
dic = pd.DataFrame([
    ("teste", "ÚNICO: o teste registrado (corte de 2,5%, 45 pregões, terço mais colado ao grupo); o resto é descrição."),
    ("proteção (pontos)", "'caiu' (retorno em h pregões menor ou igual a zero) nos dias da regra, menos a taxa de queda do papel na divisão; média das nove janelas."),
    ("acaso / valor-p", "Média nas 200 séries sorteadas; fração delas com valor igual ou maior."),
    ("divisão AAAA", "Proteção só naquela divisão."),
    ("terços", "A mesma medida nos terços menos colado, do meio e mais colado ao grupo (correlação do treino)."),
    ("retorno médio / caiu (%)", "Valores absolutos nos dias da regra; vender exige retorno negativo e caiu acima de 50%."),
    ("retorno menos o do papel", "Retorno médio nos dias da regra menos o retorno médio do papel na divisão; valor-p do lado de baixo."),
    ("aba episodios", "Dias do terço mais colado na média de 90, juntados por papel quando separados por até h pregões; 'dias' é a duração."),
], columns=["coluna", "o que é"])
with pd.ExcelWriter(os.path.join("src", "output", "colado_grupos_pro_resultado.xlsx"), engine="openpyxl") as w:
    for nome, t in (("principais", pd.DataFrame(linhas)), ("episodios", ep), ("dicionario", dic)):
        t.to_excel(w, sheet_name=nome, index=False); ws = w.sheets[nome]
        for i, col in enumerate(t.columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = min(70, max(10, len(str(col)) + 2))
print("planilha: src/output/colado_grupos_pro_resultado.xlsx")
