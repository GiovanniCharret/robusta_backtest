"""Fase 3, teste: o dólar disparando muda a leitura da v3? Registro de 13/12/2026 em planning/PLAN.md.
Uso: $env:PYTHONPATH="src;estudos/colados;estudos/dolar"; uv run python estudos/dolar/dolar_v3.py tempo | roda [blocos]"""
import os, pickle, sys, time
import numpy as np
import pandas as pd
from colados import JAN, QS, HS, DIV, MIN_TREINO, sorteia, escore
from correlacoes_pro import carrega_pro

AQUI = os.path.dirname(os.path.abspath(__file__))
SEM, N_SIM, BLOCO = 46000, 200, 20
TOPO = 0.80  # dólar disparando: acima do corte de 80% do próprio treino
CLASSES, ESTADOS = ["sim", "parcial", "não"], ["topo", "resto"]


def mede(C, usd, classe, aprov):
    """Somas [excesso, dias] por (classe, estado do dólar, corte, horizonte), janela e divisão."""
    datas = C.index
    out = {(c, e, q, h): np.zeros((len(JAN), len(DIV), 2)) for c in CLASSES for e in ESTADOS for q in QS for h in HS}
    cl = np.array([classe[t] for t in C.columns])
    for a, w in enumerate(JAN):
        Z, Zu = escore(C, w).to_numpy(), escore(usd, w).to_numpy()
        for h in HS:
            F = (C.shift(-h) / C - 1).to_numpy()
            vu = np.flatnonzero(~np.isnan(Zu))
            for k, (ini, fim) in enumerate(DIV):
                lo, hi = datas.searchsorted(pd.Timestamp(ini)), datas.searchsorted(pd.Timestamp(fim))
                tru = vu[vu < lo][:-h]
                if len(tru) < MIN_TREINO:
                    continue
                topo_u = Zu > np.quantile(Zu[tru], TOPO)  # o dólar disparando, pelo próprio treino
                for j in range(C.shape[1]):
                    if not aprov[j, k] or cl[j] not in CLASSES:
                        continue
                    v = np.flatnonzero(~np.isnan(Z[:, j]) & ~np.isnan(F[:, j]))
                    tr, te = v[v < lo][:-h], v[(v >= lo) & (v < hi)]
                    if len(tr) < MIN_TREINO or len(te) == 0:
                        continue
                    y = (F[te, j] > 0).astype(float)
                    ex = y - y.mean()  # não caiu menos a taxa-base do papel na divisão
                    tp = topo_u[te]
                    for q in QS:
                        m = Z[te, j] <= np.quantile(Z[tr, j], q)  # na faixa da v3
                        for e, mm in (("topo", m & tp), ("resto", m & ~tp)):
                            out[cl[j], e, q, h][a, k] += (ex[mm].sum(), mm.sum())
    return out


def leituras(out):
    """Excesso por grupo (média das janelas) e as estatísticas S1 (não) e S2 (sim): topo menos resto, no total e por divisão."""
    L = {}
    rz = lambda s, c: np.where(c > 0, s / np.maximum(c, 1), np.nan)
    for (c, e, q, h), A in out.items():
        T = A.sum(1)
        L[c, e, q, h] = np.nanmean(rz(T[:, 0], T[:, 1]))
        L[c, e, q, h, "div"] = np.nanmean(rz(A[:, :, 0], A[:, :, 1]), 0)
        L[c, e, q, h, "dias"] = np.median(T[:, 1])
    for c, s in (("não", "S1"), ("sim", "S2")):
        for q in QS:
            for h in HS:
                L[s, q, h] = L[c, "topo", q, h] - L[c, "resto", q, h]
                L[s, q, h, "div"] = L[c, "topo", q, h, "div"] - L[c, "resto", q, h, "div"]
    return L


def prepara():
    C, ibov, d, tick = carrega_pro()
    usd = pickle.load(open(os.path.join(AQUI, "brl_20261213.pkl"), "rb"))
    usd = usd.reindex(C.index).ffill()  # no calendário da bolsa
    lista = pd.read_excel("src/entrada/tickers_liquidos_pro.xlsx", sheet_name="tickers").set_index("ticker")
    classe = {t: lista.loc[t, "receita_dolarizada"] for t in tick}
    aprov = np.array([[dv in d["papeis"][t][1] for dv in DIV] for t in tick])
    return C.assign(USD=usd), ibov, classe, aprov


def separa(CU):
    """O dólar viaja junto dos papéis no sorteio (mesma moeda por data); aqui ele volta a ser série própria."""
    return CU.drop(columns="USD"), CU["USD"]


if __name__ == "__main__":
    CU, ibov, classe, aprov = prepara()
    if sys.argv[1] == "tempo":
        t0 = time.time(); leituras(mede(*separa(sorteia(CU, ibov, 99001)[0]), classe, aprov))
        print(f"{time.time() - t0:.1f}s por série"); sys.exit()
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 6
    pasta = os.path.join(AQUI, "blocos"); os.makedirs(pasta, exist_ok=True)
    Sm, t0, feitos = [], time.time(), 0
    for ini in range(0, N_SIM, BLOCO):
        arq = os.path.join(pasta, f"{ini}.pkl")
        if not os.path.exists(arq):
            if feitos >= lim:
                print("parou; faltam blocos a partir de", ini); sys.exit()
            bl = [leituras(mede(*separa(sorteia(CU, ibov, SEM + s)[0]), classe, aprov)) for s in range(ini, min(ini + BLOCO, N_SIM))]
            pickle.dump(bl, open(arq + ".tmp", "wb")); os.replace(arq + ".tmp", arq)
            feitos += 1
            print("gravadas", min(ini + BLOCO, N_SIM), f"{time.time() - t0:.0f}s", flush=True)
        Sm += pickle.load(open(arq, "rb"))
    pickle.dump({"S": Sm, "L": leituras(mede(*separa(CU), classe, aprov))}, open(os.path.join(AQUI, "saida_v3.pkl"), "wb"))
    print("FIM", f"{time.time() - t0:.0f}s")
