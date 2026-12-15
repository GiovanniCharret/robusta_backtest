"""Fase 3, etapa descritiva: as empresas dolarizadas aparecem nos preços? Registro de 13/12/2026 em planning/PLAN.md
("fase 3, etapa descritiva"). Sem placebo e sem valor-p. Grava src/output/dolar_descritivo.xlsx.
Uso: $env:PYTHONPATH="src;estudos/colados;estudos/dolar"; uv run python estudos/dolar/dolar.py"""
import os, pickle
import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from robusta_ml.data import load_prices
from correlacoes_pro import carrega_pro

AQUI = os.path.dirname(os.path.abspath(__file__))
LISTA = "src/entrada/tickers_liquidos_pro.xlsx"
EPOCAS = [("2004", "2007"), ("2008", "2009"), ("2010", "2014"), ("2015", "2016"), ("2017", "2019"), ("2020", "2021"), ("2022", "2026")]


def semanais(P):
    """Retornos semanais, de sexta a sexta, a partir de preços diários (DataFrame ou Series)."""
    return P.resample("W-FRI").last().pct_change(fill_method=None)


def sensibilidade(y, ibov, usd):
    """Coeficiente do dólar na regressão y = a + b1·Ibovespa + b2·dólar (semanas com os três); NaN com menos de 52 semanas."""
    m = y.notna() & ibov.notna() & usd.notna()
    if m.sum() < 52:
        return np.nan
    X = np.column_stack([np.ones(m.sum()), ibov[m], usd[m]])
    return float(np.linalg.lstsq(X, y[m].to_numpy(), rcond=None)[0][2])


def indice(R, membros):
    """Índice semanal de peso igual: média dos retornos semanais dos membros com dado na semana (dois ou mais)."""
    sub = R[membros]
    return sub.mean(axis=1).where(sub.notna().sum(axis=1) >= 2)


def main():
    C, ibov, d, tick = carrega_pro()
    usd = load_prices("BRL=X", "max")["Close"].dropna()  # reais por dólar: sobe quando o real perde valor
    pickle.dump(usd, open(os.path.join(AQUI, "brl_20261213.pkl"), "wb"))
    lista = pd.read_excel(LISTA, sheet_name="tickers").set_index("ticker")
    classe = {t: lista.loc[t, "receita_dolarizada"] for t in tick}
    info = d["info"]
    R, Ri, Ru = semanais(C), semanais(ibov), semanais(usd)
    Ru = Ru.reindex(R.index)
    recente = R.index >= "2022-01-01"
    # Fase 1: por papel.
    linhas = []
    for t in tick:
        linhas.append({"ticker": t, "grupo": info[t]["grupo"], "receita_dolarizada": classe[t],
                       "corr_dolar": R[t].corr(Ru), "sens_dolar": sensibilidade(R[t], Ri, Ru),
                       "corr_dolar_2022": R[t][recente].corr(Ru[recente]),
                       "sens_dolar_2022": sensibilidade(R[t][recente], Ri[recente], Ru[recente]),
                       "semanas": int(R[t].notna().sum())})
    pp = pd.DataFrame(linhas)
    # Fase 2: colado à classe (sem o papel, sem classes irmãs, sem a controladora).
    col = []
    for t in tick:
        ligados = {info[t]["controladora"]} | {x for x in tick if info[x]["controladora"] == t}
        membros = [x for x in tick if classe[x] == classe[t] and x[:4] != t[:4] and x not in ligados]
        col.append(R[t].corr(indice(R, membros)) if len(membros) >= 2 else np.nan)
    pp["colado_classe"] = col
    # Fase 3: por classe, e quem destoa.
    ordem = ["sim", "parcial", "não"]
    pc = pp.groupby("receita_dolarizada")[["corr_dolar", "sens_dolar", "corr_dolar_2022", "sens_dolar_2022", "colado_classe"]].median().reindex(ordem)
    pc["papeis"] = pp.groupby("receita_dolarizada").size().reindex(ordem)
    med_sim = pc.loc["sim", "sens_dolar"]
    pp["destoa"] = np.where((pp.receita_dolarizada == "sim") & (pp.sens_dolar <= 0), "sim com sensibilidade negativa",
                   np.where((pp.receita_dolarizada == "não") & (pp.sens_dolar >= med_sim), "não acima da mediana dos sim", ""))
    # Fase 4: os dois índices, por época.
    dol, dom = indice(R, [t for t in tick if classe[t] == "sim"]), indice(R, [t for t in tick if classe[t] == "não"])
    ep = []
    for a, b in EPOCAS + [("2004", "2026")]:
        m = (R.index >= f"{a}-01-01") & (R.index <= f"{b}-12-31")
        ep.append({"época": f"{a}–{b}", "corr_dolarizadas_domesticas": dol[m].corr(dom[m]),
                   "corr_dolarizadas_dolar": dol[m].corr(Ru[m]), "corr_domesticas_dolar": dom[m].corr(Ru[m]),
                   "sens_diferenca_dolar": sensibilidade((dol - dom)[m], Ri[m], Ru[m]),
                   "dolar_na_epoca_pct": 100 * (usd[(usd.index >= f"{a}-01-01") & (usd.index <= f"{b}-12-31")].iloc[[0, -1]].pct_change().iloc[-1])})
    pe = pd.DataFrame(ep)
    print(pc.round(3).to_string()); print()
    print(pe.round(3).to_string(index=False)); print()
    for k in ("sim", "parcial", "não"):
        x = pp[pp.receita_dolarizada == k].sort_values("sens_dolar", ascending=False)
        print(f"{k}: " + ", ".join(f"{t} {v:+.2f}" for t, v in zip(x.ticker, x.sens_dolar)))
    print("\ndestoam:", pp.loc[pp.destoa != "", ["ticker", "destoa", "sens_dolar"]].round(2).to_string(index=False))
    dic = pd.DataFrame([
        ("receita_dolarizada", "Classificação do usuário na lista pro: sim, parcial ou não."),
        ("corr_dolar", "Correlação dos retornos SEMANAIS do papel com os do dólar em reais (BRL=X), na história toda."),
        ("sens_dolar", "Sensibilidade ao dólar além do mercado: o coeficiente do dólar na regressão do retorno semanal do papel no do Ibovespa e no do dólar. +0,5 quer dizer: numa semana em que o dólar sobe 1% e o Ibovespa fica parado, o papel tende a subir 0,5%."),
        ("_2022", "A mesma medida só de 2022 em diante."),
        ("colado_classe", "Correlação semanal do papel com o índice de peso igual da própria classe, sem ele, sem classes irmãs e sem a controladora."),
        ("destoa", "Um 'sim' com sensibilidade negativa, ou um 'não' com sensibilidade acima da mediana dos 'sim'."),
        ("aba epocas", "Índices de peso igual das dolarizadas ('sim') e das domésticas ('não'): correlação entre eles e com o dólar, sensibilidade da diferença entre eles ao dólar, e quanto o dólar variou na época."),
    ], columns=["coluna", "o que é"])
    with pd.ExcelWriter("src/output/dolar_descritivo.xlsx", engine="openpyxl") as w:
        for nome, t in (("por_papel", pp.sort_values(["receita_dolarizada", "sens_dolar"], ascending=[True, False]).round(3)),
                        ("por_classe", pc.round(3).reset_index()), ("epocas", pe.round(3)), ("dicionario", dic)):
            t.to_excel(w, sheet_name=nome, index=False); ws = w.sheets[nome]
            for i, c in enumerate(t.columns, 1):
                ws.column_dimensions[get_column_letter(i)].width = min(80, max(12, len(str(c)) + 2))
    print("planilha: src/output/dolar_descritivo.xlsx")


if __name__ == "__main__":
    main()
