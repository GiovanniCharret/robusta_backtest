"""Lê o formato da queda: as famílias com valor-p bilateral e desconto dentro de cada uma; a correlação descritiva;
grava src/output/formato_da_queda_resultado.xlsx."""
import os, pickle
import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from colados import QS, HS, DIV
from formato import FAMILIAS

A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "saida.pkl"), "rb"))
S, L = d["S"], d["L"]
GRUPOS = {"forma": ["forma"], "duracao": ["duracao"], "velocidade": ["velocidade"], "pares": [f for f in FAMILIAS if f.startswith("par_")]}
LADOS = {"forma": ("nova", "velha"), "duracao": ("curta", "longa"), "velocidade": ("rápida", "lenta")}
linhas = []
print("séries", len(S))
for g, fams in GRUPOS.items():
    T = [(f, q, h) for f in fams for q in QS for h in HS]
    r = np.array([L[t] for t in T]); V = np.array([[s[t] for t in T] for s in S])
    mu, sd = np.nanmean(V, 0), np.nanstd(V, 0, ddof=1)
    mx = np.nanmax(np.abs((V - mu) / sd), 1)
    print(f"\n=== {g} ({len(T)} testes, desconto entre eles)")
    for j, (f, q, h) in enumerate(T):
        p = (1 + (np.abs(V[:, j] - mu[j]) >= abs(r[j] - mu[j])).sum()) / (1 + len(V))
        pdsc = (1 + (mx >= abs((r[j] - mu[j]) / sd[j])).sum()) / (1 + len(mx))
        dv = L[f, q, h, "div"]; com = dv[~np.isnan(dv)]
        mesmo = int((np.sign(com) == np.sign(r[j])).sum())
        la, lb = LADOS.get(f, ("curta mais funda", "longa mais funda"))
        indicio = p < 0.05 and mesmo >= 4
        linhas.append({"família": g, "medida": f, "corte": q, "horizonte": h, f"lado A": la, "excesso A": 100 * L[f, q, h, "a"],
                       "lado B": lb, "excesso B": 100 * L[f, q, h, "b"], "A menos B": 100 * r[j], "acaso": 100 * mu[j],
                       "valor-p": p, "valor-p com desconto": pdsc,
                       **{f"divisão {DIV[k][0][:4]}": 100 * dv[k] for k in range(len(DIV))},
                       "divisões com o mesmo sinal": mesmo, "dias A": L[f, q, h, "dias"][0], "dias B": L[f, q, h, "dias"][1],
                       "passa": pdsc < 0.05, "indício": indicio})
        print(f"{f:<12} {q:.3f} h{h}: {la} {100*L[f,q,h,'a']:+5.1f} {lb} {100*L[f,q,h,'b']:+5.1f} | dif {100*r[j]:+5.1f} (acaso {100*mu[j]:+4.1f})"
              f" p {p:.3f} desc {pdsc:.3f} | div {' '.join('  .  ' if np.isnan(v) else f'{100*v:+5.1f}' for v in dv)} ({mesmo})"
              + (" INDÍCIO" if indicio else "") + (" PASSA" if pdsc < 0.05 else ""))
am = pd.DataFrame(d["amostra"], columns=["forma", "duracao", "velocidade"]).dropna()
cor = am.corr(method="spearman").round(2)
print("\ncorrelação de postos nos dias de faixa (janela 90, 2,5%, 45 pregões),", len(am), "dias:\n", cor.to_string())
dic = pd.DataFrame([
    ("forma", "Índice D = média dos escores nas janelas 5, 10, 20 e 30 menos a média nas janelas 90, 130 e 200. 'nova' = D abaixo da mediana dos dias de faixa do treino (curtas bem mais fundas que as longas); 'velha' = acima."),
    ("duracao", "Pregões seguidos na faixa, naquela janela, até o dia. 'curta' = até a mediana do treino; 'longa' = acima."),
    ("velocidade", "Retorno dos últimos 10 pregões. 'rápida' = abaixo da mediana do treino (caiu mais); 'lenta' = acima."),
    ("par_a_b", "Escore da janela a menos o da janela b. Lado A = abaixo da mediana do treino (a curta bem mais funda)."),
    ("excesso", "'Não caiu' (retorno em h pregões positivo) por dia, menos a taxa-base do papel na divisão; média das nove janelas, em pontos."),
    ("valor-p", "Bilateral: fração das 200 séries sorteadas com afastamento da média do acaso igual ou maior, em valor absoluto. Com desconto: contra o maior afastamento padronizado da família em cada série."),
    ("indício", "Valor-p cru abaixo de 0,05 com o mesmo sinal em pelo menos quatro das cinco divisões."),
], columns=["coluna", "o que é"])
with pd.ExcelWriter("src/output/formato_da_queda_resultado.xlsx", engine="openpyxl") as w:
    for nome, t in (("resultados", pd.DataFrame(linhas).round(4)), ("correlacao", cor.reset_index()), ("dicionario", dic)):
        t.to_excel(w, sheet_name=nome, index=False); ws = w.sheets[nome]
        for i, c in enumerate(t.columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = min(90, max(10, len(str(c)) + 2))
print("planilha: src/output/formato_da_queda_resultado.xlsx")
