"""Lê a réplica nos papéis de fora: o teste único, a descrição (lista, juntos, terços) e os episódios; grava a planilha."""
import os, pickle
import numpy as np
import pandas as pd
from colados import QS, HS, DIV

A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "saida_fora.pkl"), "rb"))
S, L, x, tick, datas = d["S"], d["L"], d["extra"], d["tick"], d["datas"]
pv = lambda o, s: (1 + (np.asarray(s) >= o).sum()) / (1 + len(s))
st = {**pickle.load(open(os.path.join(A, "dados.pkl"), "rb"))["setor"], **pickle.load(open(os.path.join(A, "dados_fora.pkl"), "rb"))["setor"]}

linhas = []
for u in ["fora", "lista", "juntos"]:
    for q in QS:
        for h in HS:
            g = (u, 2)
            r = L[g, q, h, "prot"]; sim = [s[g, q, h, "prot"] for s in S]
            dv = L[g, q, h, "div"]; com = dv[~np.isnan(dv)]
            terc = [L[(u, v), q, h, "prot"] for v in (0, 1, 2)]
            principal = (u, q, h) == ("fora", 0.025, 45)
            passa = pv(r, sim) < 0.05 and (com > 0).sum() >= len(com) / 2
            linhas.append({"universo": u, "corte": q, "horizonte": h, "teste": "ÚNICO" if principal else "descrição",
                           "proteção (pontos)": 100 * r, "acaso (pontos)": 100 * np.nanmean(sim), "valor-p": pv(r, sim),
                           **{f"divisão {DIV[k][0][:4]}": 100 * dv[k] for k in range(len(DIV))},
                           "terço menos colado": 100 * terc[0], "terço do meio": 100 * terc[1], "terço mais colado": 100 * terc[2],
                           "retorno médio (%)": 100 * L[g, q, h, "ret"], "caiu (%)": 100 * L[g, q, h, "caiu"],
                           "retorno menos o do papel (%)": 100 * L[g, q, h, "rel"],
                           "dias-papel (mediana das janelas)": L[g, q, h, "dias"],
                           "passa": passa, "serve para vender": passa and L[g, q, h, "ret"] < 0 and L[g, q, h, "caiu"] > 0.5})
            print(f"{'>>' if principal else '  '} {u:<6} {q:.3f} h{h}: proteção {100*r:+5.1f} (acaso {100*np.nanmean(sim):+4.1f}) p {pv(r, sim):.3f}"
                  f" | div {' '.join('  .  ' if np.isnan(v) else f'{100*v:+5.1f}' for v in dv)}"
                  f" | terços {' '.join(f'{100*v:+5.1f}' for v in terc)} | ret {100*L[g,q,h,'ret']:+6.2f}% caiu {100*L[g,q,h,'caiu']:.0f}%"
                  f" dias {L[g,q,h,'dias']:.0f}")

ep = []
df = pd.DataFrame(x["lista"], columns=["u", "q", "h", "j", "t", "r"]).sort_values(["u", "q", "h", "j", "t"])
for (u, q, h, j), g in df.groupby(["u", "q", "h", "j"]):
    t, rr = g["t"].to_numpy(), g["r"].to_numpy()
    corte = np.flatnonzero(np.diff(t) > h) + 1
    for a, b in zip(np.r_[0, corte], np.r_[corte, len(t)]):
        ep.append({"universo": u, "corte": q, "horizonte": h, "papel": tick[j], "setor": st[tick[j]],
                   "início": datas[t[a]].date(), "fim": datas[t[b - 1]].date(), "dias": b - a,
                   "retorno médio (%)": 100 * rr[a:b].mean(), "caiu (%)": 100 * (rr[a:b] <= 0).mean()})
ep = pd.DataFrame(ep).sort_values(["universo", "corte", "horizonte", "início"])
print("\nepisódios, média de 90 — curtos (até 9 dias) e longos (10 ou mais): quantos e quantos caíram (caiu > 50%)")
for (u, q, h), g in ep.groupby(["universo", "corte", "horizonte"]):
    c, l_ = g[g["dias"] < 10], g[g["dias"] >= 10]
    print(f"  {u:<6} {q:.3f} h{h}: curtos {len(c):3d} (caíram {int((c['caiu (%)'] > 50).sum())}), longos {len(l_):3d} (caíram {int((l_['caiu (%)'] > 50).sum())})")
x0 = ep[(ep["universo"] == "fora") & (ep["corte"] == 0.025) & (ep["horizonte"] == 45)]
print("\nepisódios do teste único:\n", x0[["papel", "setor", "início", "fim", "dias", "retorno médio (%)", "caiu (%)"]].round(1).to_string(index=False))
dic = pd.DataFrame([
    ("universo", "fora: os 57 papéis fora da lista (réplica); lista: os 95; juntos: soma dos dois. O terço é escolhido dentro de cada universo"),
    ("teste", "ÚNICO: o teste registrado (fora, 2,5%, 45 pregões); o resto é descrição"),
    ("proteção (pontos)", "'caiu' (retorno em h pregões menor ou igual a zero) nos dias do caso (b), menos a taxa de queda do papel na divisão; média das nove janelas"),
    ("acaso / valor-p", "média nas 200 séries sorteadas; fração delas com valor igual ou maior"),
    ("divisão AAAA", "proteção só naquela divisão"),
    ("terços", "a mesma medida nos terços menos colado, do meio e mais colado ao setor"),
    ("retorno médio / caiu (%)", "valores absolutos nos dias; vender exige retorno negativo e caiu acima de 50%"),
    ("passa", "valor-p abaixo de 0,05 e positiva em pelo menos metade das divisões com dias"),
    ("aba episodios", "dias do terço mais colado na média de 90, juntados por papel quando separados por até h pregões; 'dias' é a duração"),
], columns=["coluna", "o que é"])
with pd.ExcelWriter(os.path.join("src", "output", "colado_descolado_fora_resultado.xlsx")) as w:
    pd.DataFrame(linhas).to_excel(w, sheet_name="principais", index=False)
    ep.to_excel(w, sheet_name="episodios", index=False)
    dic.to_excel(w, sheet_name="dicionario", index=False)
print("planilha: src/output/colado_descolado_fora_resultado.xlsx")
