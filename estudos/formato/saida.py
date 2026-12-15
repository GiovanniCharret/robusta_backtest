"""Sair da faixa como gatilho. Registro de 14/12/2026 em planning/PLAN.md ("sair da faixa como gatilho"). Uso, da raiz:
    $env:PYTHONPATH="src;estudos/colados;estudos/formato"; uv run python estudos/formato/saida.py tempo | roda [blocos]"""
import os, pickle, sys, time
import numpy as np
import pandas as pd
from colados import JAN, QS, HS, DIV, MIN_TREINO, sorteia, escore
from correlacoes_pro import carrega_pro
from formato import corrida

AQUI = os.path.dirname(os.path.abspath(__file__))
SEM, N_SIM, BLOCO = 48000, 200, 20
ZONA = 5  # a zona de saída: os 5 pregões a partir da saída, fora da faixa
GRUPOS = ["faixa", "saida", "zona", "saida_longa", "saida_curta"]


def mede(C, aprov):
    """Somas [excesso, dias] por (grupo, corte, horizonte), janela e divisão."""
    datas, n = C.index, C.shape[1]
    out = {(g, q, h): np.zeros((len(JAN), len(DIV), 2)) for g in GRUPOS for q in QS for h in HS}
    for a, w in enumerate(JAN):
        Z = escore(C, w).to_numpy()
        for h in HS:
            F = (C.shift(-h) / C - 1).to_numpy()
            for k, (ini, fim) in enumerate(DIV):
                lo, hi = datas.searchsorted(pd.Timestamp(ini)), datas.searchsorted(pd.Timestamp(fim))
                for j in range(n):
                    if not aprov[j, k]:
                        continue
                    z = Z[:, j]
                    v = np.flatnonzero(~np.isnan(z) & ~np.isnan(F[:, j]))
                    tr, te = v[v < lo][:-h], v[(v >= lo) & (v < hi)]
                    if len(tr) < MIN_TREINO or len(te) == 0:
                        continue
                    y = (F[te, j] > 0).astype(float)
                    ex = y - y.mean()  # não caiu menos a taxa-base do papel na divisão
                    pos = np.arange(len(z))
                    for q in QS:
                        corte = np.quantile(z[tr], q)
                        na = ~np.isnan(z) & (z <= corte)
                        ontem = np.r_[False, na[:-1]]
                        saida = ~na & ~np.isnan(z) & ontem  # estava na faixa ontem, saiu hoje
                        estadia = np.r_[0, corrida(na)[:-1]]  # pregões seguidos na faixa até a véspera
                        ultima = np.maximum.accumulate(np.where(saida, pos, -10 ** 9))
                        zona = ~na & ~np.isnan(z) & (pos - ultima < ZONA)
                        # A mediana da estadia, nos dias de saída do treino.
                        et = estadia[tr][saida[tr]]
                        med = np.median(et) if len(et) >= 10 else np.nan
                        mm = {"faixa": na[te], "saida": saida[te], "zona": zona[te]}
                        if not np.isnan(med):
                            mm["saida_longa"] = saida[te] & (estadia[te] > med)
                            mm["saida_curta"] = saida[te] & (estadia[te] <= med)
                        for g, m in mm.items():
                            out[g, q, h][a, k] += (ex[m].sum(), m.sum())
    return out


def leituras(out):
    """Excesso por grupo (média das janelas) e as estatísticas: saída − faixa, saída, zona − faixa, longa − curta."""
    L = {}
    rz = lambda s, c: np.where(c > 0, s / np.maximum(c, 1), np.nan)
    for (g, q, h), A in out.items():
        T = A.sum(1)
        L[g, q, h] = np.nanmean(rz(T[:, 0], T[:, 1]))
        L[g, q, h, "div"] = np.nanmean(rz(A[:, :, 0], A[:, :, 1]), 0)
        L[g, q, h, "dias"] = np.median(T[:, 1])
    for q in QS:
        for h in HS:
            for s, (a, b) in {"saida_menos_faixa": ("saida", "faixa"), "zona_menos_faixa": ("zona", "faixa"),
                              "longa_menos_curta": ("saida_longa", "saida_curta")}.items():
                L[s, q, h] = L[a, q, h] - L[b, q, h]
                L[s, q, h, "div"] = L[a, q, h, "div"] - L[b, q, h, "div"]
            L["saida_sozinha", q, h], L["saida_sozinha", q, h, "div"] = L["saida", q, h], L["saida", q, h, "div"]
    return L


if __name__ == "__main__":
    C, ibov, d, tick = carrega_pro()
    aprov = np.array([[dv in d["papeis"][t][1] for dv in DIV] for t in tick])
    if sys.argv[1] == "tempo":
        t0 = time.time(); leituras(mede(sorteia(C, ibov, 99001)[0], aprov))
        print(f"{time.time() - t0:.1f}s por série"); sys.exit()
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 6
    pasta = os.path.join(AQUI, "blocos_saida"); os.makedirs(pasta, exist_ok=True)
    Sm, t0, feitos = [], time.time(), 0
    for ini in range(0, N_SIM, BLOCO):
        arq = os.path.join(pasta, f"{ini}.pkl")
        if not os.path.exists(arq):
            if feitos >= lim:
                print("parou; faltam blocos a partir de", ini); sys.exit()
            bl = [leituras(mede(sorteia(C, ibov, SEM + s)[0], aprov)) for s in range(ini, min(ini + BLOCO, N_SIM))]
            pickle.dump(bl, open(arq + ".tmp", "wb")); os.replace(arq + ".tmp", arq)
            feitos += 1
            print("gravadas", min(ini + BLOCO, N_SIM), f"{time.time() - t0:.0f}s", flush=True)
        Sm += pickle.load(open(arq, "rb"))
    pickle.dump({"S": Sm, "L": leituras(mede(C, aprov))}, open(os.path.join(AQUI, "saida_saida.pkl"), "wb"))
    print("FIM", f"{time.time() - t0:.0f}s")
