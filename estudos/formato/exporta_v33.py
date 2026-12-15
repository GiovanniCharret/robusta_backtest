"""Exporta para o repositório irmão o que a v3.3 lê (queda velha ou nova). Registro em planning/PLAN.md, "RESULTADO —
o formato da queda" (14/12/2026). Grava em ../charretia_previsor_movimentos_b3/estudo/:
- formato_medianas.csv: por papel e corte, a mediana do formato (média dos escores nas janelas 5 a 30 menos a média nas
  janelas 90 a 200) nos dias de faixa da história completa, com os cortes da v3 (faixa_extrema_cortes.csv de lá);
- formato_deslocamentos.csv: por corte e horizonte, o excesso de todos os dias da faixa, da queda nova e da velha, como
  medidos no laboratório (saida.pkl do formato e saida_saida.pkl da saída da faixa).
Uso, da raiz: $env:PYTHONPATH="src;estudos/colados;estudos/formato"; uv run python estudos/formato/exporta_v33.py"""
import os, pickle, subprocess, datetime
import numpy as np
import pandas as pd
from colados import JAN, QS, HS, escore
from correlacoes_pro import carrega_pro
from formato import CURTAS, LONGAS

AQUI = os.path.dirname(os.path.abspath(__file__))
IRMAO = os.path.join(AQUI, "..", "..", "..", "charretia_previsor_movimentos_b3", "estudo")


def main():
    C, ibov, d, tick = carrega_pro()
    cortes = pd.read_csv(os.path.join(IRMAO, "faixa_extrema_cortes.csv"))
    Z = {w: escore(C, w) for w in JAN}
    D = pd.concat([Z[w] for w in CURTAS]).groupby(level=0).mean() - pd.concat([Z[w] for w in LONGAS]).groupby(level=0).mean()
    linhas = []
    for t in tick:
        for q in QS:
            ct = cortes[(cortes.ticker == t) & np.isclose(cortes.percentil, q)].set_index("janela")["corte"]
            if ct.empty:
                continue
            # Dias de faixa: em qualquer das nove médias, no corte da v3 (história completa).
            na = pd.concat([Z[w][t] <= ct.get(w, -np.inf) for w in JAN], axis=1).any(axis=1)
            x = D[t][na].dropna()
            if len(x) >= 10:
                linhas.append({"ticker": t, "percentil": q, "mediana_formato": round(float(x.median()), 4), "dias": len(x)})
    pd.DataFrame(linhas).to_csv(os.path.join(IRMAO, "formato_medianas.csv"), index=False, lineterminator="\n")
    Lf = pickle.load(open(os.path.join(AQUI, "saida.pkl"), "rb"))["L"]
    Ls = pickle.load(open(os.path.join(AQUI, "saida_saida.pkl"), "rb"))["L"]
    desl = [{"percentil": q, "horizonte": h, "excesso_faixa": round(float(Ls["faixa", q, h]), 4),
             "excesso_nova": round(float(Lf["forma", q, h, "a"]), 4), "excesso_velha": round(float(Lf["forma", q, h, "b"]), 4)}
            for q in QS for h in HS]
    pd.DataFrame(desl).to_csv(os.path.join(IRMAO, "formato_deslocamentos.csv"), index=False, lineterminator="\n")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    sujo = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    open(os.path.join(IRMAO, "PROVENIENCIA_FORMATO.md"), "w", encoding="utf-8", newline="\n").write(
        "# Proveniência da v3.3 (queda velha ou nova)\n\n| campo | valor |\n|---|---|\n"
        f"| exportado em | {datetime.date.today():%d/%m/%Y} |\n| último pregão nos dados | {C.index[-1]:%d/%m/%Y} |\n"
        f"| roteiro | `estudos/formato/exporta_v33.py` do laboratório |\n| commit do laboratório | `{commit}` |\n"
        f"| alterações não commitadas | {'sim' if sujo else 'não'} |\n| medianas | {len(linhas)} (papel e corte) |\n"
        "| registro | `planning/PLAN.md`, \"RESULTADO — o formato da queda\" e \"RESULTADO — sair da faixa como gatilho\" (14/12/2026) |\n")
    print(len(linhas), "medianas;", pd.DataFrame(desl).to_string(index=False))


if __name__ == "__main__":
    main()
