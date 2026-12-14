"""Correlação de cada papel com o índice das outras empresas do seu GRUPO (lista pro, 13/12/2026) e grava a coluna
correlacao_setor em src/entrada/tickers_liquidos_pro.xlsx. O índice exclui o próprio papel, as classes da mesma empresa
(quatro primeiros caracteres) e a controladora (nos dois sentidos); exige duas outras empresas no dia; grupo com menos
de três empresas fica sem índice. Uso: correlacoes_pro.py (depois de baixa_pro.py)"""
import os, pickle
import numpy as np
import pandas as pd
from openpyxl import load_workbook

AQUI = os.path.dirname(os.path.abspath(__file__))
LISTA = "src/entrada/tickers_liquidos_pro.xlsx"


def carrega_pro():
    """Fechamentos no calendário do Ibovespa (lacunas internas preenchidas), divisões aprovadas e informações."""
    d = pickle.load(open(os.path.join(AQUI, "dados_pro.pkl"), "rb"))
    tick = sorted(d["papeis"])
    C = pd.DataFrame({t: d["papeis"][t][0] for t in tick}).reindex(d["ibov"].index)
    ini, fim = C.apply(pd.Series.first_valid_index), C.apply(pd.Series.last_valid_index)
    C = C.ffill()
    for t in tick:  # nada antes da listagem nem depois do último pregão
        C.loc[: ini[t] - pd.Timedelta(days=1), t] = np.nan
        C.loc[fim[t] + pd.Timedelta(days=1):, t] = np.nan
    return C, d["ibov"], d, tick


def pares_de(t, tick, info):
    """As outras empresas do grupo de t: sem t, sem as classes da mesma empresa e sem a controladora (nos dois sentidos)."""
    g = info[t]["grupo"]
    ligados = {info[t]["controladora"]} | {x for x in tick if info[x]["controladora"] == t}
    return [x for x in tick if info[x]["grupo"] == g and x[:4] != t[:4] and x not in ligados]


def indice_pares(R, pares):
    """Nível do índice de peso igual dos retornos das pares, com duas ou mais no dia; None sem duas pares."""
    if len(pares) < 2:
        return None
    sub = R[pares]
    r = sub.mean(axis=1).where(sub.notna().sum(axis=1) >= 2)
    return (1 + r.fillna(0)).cumprod().where(r.notna().cummax())


def main():
    C, ibov, d, tick = carrega_pro()
    info = d["info"]
    R = C.pct_change()
    corr = {}
    for t in tick:
        idx = indice_pares(R, pares_de(t, tick, info))
        corr[t] = round(float(R[t].corr(idx.pct_change())), 2) if idx is not None else None
    # Grava só a coluna da correlação, preservando o resto da planilha do usuário.
    wb = load_workbook(LISTA)
    ws = wb["tickers"]
    cab = [c.value for c in ws[1]]
    ct, cc = cab.index("ticker") + 1, cab.index("correlacao_setor") + 1
    for linha in range(2, ws.max_row + 1):
        t = ws.cell(linha, ct).value
        ws.cell(linha, cc).value = corr.get(t)
    wb.save(LISTA)
    s = pd.Series(corr, dtype=float)
    print(f"{s.notna().sum()} papéis com correlação; terço mais alto a partir de {s.quantile(2 / 3):.2f}")
    df = pd.DataFrame({"grupo": [info[t]["grupo"] for t in s.index], "c": s.values}, index=s.index)
    for g, x in df.groupby("grupo"):
        print(f"  {g:<14} " + ", ".join(f"{t} {v:.2f}" if pd.notna(v) else f"{t} —" for t, v in x.c.sort_values(ascending=False).items()))


if __name__ == "__main__":
    main()
