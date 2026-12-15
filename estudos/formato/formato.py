"""O formato da queda: médias curtas contra longas, duração e velocidade, dentro da faixa extrema da v3.
Registro de 14/12/2026 em planning/PLAN.md ("o formato da queda"). Uso, da raiz:
    $env:PYTHONPATH="src;estudos/colados;estudos/formato"; uv run python estudos/formato/formato.py tempo | roda [blocos]"""
import os, pickle, sys, time
import numpy as np
import pandas as pd
from colados import JAN, QS, HS, DIV, MIN_TREINO, sorteia, escore
from correlacoes_pro import carrega_pro

AQUI = os.path.dirname(os.path.abspath(__file__))
SEM, N_SIM, BLOCO = 47000, 200, 20
CURTAS, LONGAS = [5, 10, 20, 30], [90, 130, 200]  # os blocos, fixados pela lógica
PARES = [(20, 50), (20, 90), (20, 200), (50, 90), (50, 200), (90, 200)]
VELOC = 10  # velocidade: retorno dos últimos 10 pregões
FAMILIAS = ["forma", "duracao", "velocidade"] + [f"par_{a}_{b}" for a, b in PARES]


def corrida(b):
    """Para cada posição, quantos verdadeiros seguidos terminam ali (0 quando é falso)."""
    n = np.arange(len(b))
    ultimo_falso = np.maximum.accumulate(np.where(~b, n, -1))
    return np.where(b, n - ultimo_falso, 0)


def mede(C, aprov, guarda=False):
    """Somas [excesso, dias] por (família, corte, horizonte), janela, divisão e lado (A = nova, curta, rápida; B = o oposto)."""
    datas, n = C.index, C.shape[1]
    Z = {w: escore(C, w).to_numpy() for w in sorted(set(JAN) | {50})}  # a de 50 só entra nos pares
    traco = {"forma": np.mean([Z[w] for w in CURTAS], 0) - np.mean([Z[w] for w in LONGAS], 0),
             "velocidade": (C / C.shift(VELOC) - 1).to_numpy()}
    for a_, b_ in PARES:
        traco[f"par_{a_}_{b_}"] = Z[a_] - Z[b_]
    out = {(f, q, h): np.zeros((len(JAN), len(DIV), 2, 2)) for f in FAMILIAS for q in QS for h in HS}
    amostra = []  # nos dias de faixa (janela 90, 2,5%, 45 pregões): forma, duração e velocidade, para a correlação
    for a, w in enumerate(JAN):
        for h in HS:
            F = (C.shift(-h) / C - 1).to_numpy()
            for k, (ini, fim) in enumerate(DIV):
                lo, hi = datas.searchsorted(pd.Timestamp(ini)), datas.searchsorted(pd.Timestamp(fim))
                for j in range(n):
                    if not aprov[j, k]:
                        continue
                    z = Z[w][:, j]
                    v = np.flatnonzero(~np.isnan(z) & ~np.isnan(F[:, j]))
                    tr, te = v[v < lo][:-h], v[(v >= lo) & (v < hi)]
                    if len(tr) < MIN_TREINO or len(te) == 0:
                        continue
                    y = (F[te, j] > 0).astype(float)
                    ex = y - y.mean()  # não caiu menos a taxa-base do papel na divisão
                    for q in QS:
                        corte = np.quantile(z[tr], q)
                        na = ~np.isnan(z) & (z <= corte)  # na faixa, na série inteira, com o corte deste treino
                        mt, me = na[tr], na[te]
                        if mt.sum() < 10 or not me.any():
                            continue
                        dur = corrida(na).astype(float)
                        for f in FAMILIAS:
                            x = dur if f == "duracao" else traco[f][:, j]
                            xt = x[tr][mt]
                            xt = xt[~np.isnan(xt)]
                            if len(xt) < 10:
                                continue
                            med = np.median(xt)  # a mediana nos dias de faixa do treino
                            xe = x[te]
                            ok = me & ~np.isnan(xe)
                            lado_a = ok & (xe < med) if f != "duracao" else ok & (xe <= med)  # nova, rápida, curta
                            lado_b = ok & ~lado_a
                            out[f, q, h][a, k, 0] += (ex[lado_a].sum(), lado_a.sum())
                            out[f, q, h][a, k, 1] += (ex[lado_b].sum(), lado_b.sum())
                        if guarda and w == 90 and q == 0.025 and h == 45:
                            idx = te[me]
                            amostra += list(zip(traco["forma"][idx, j], dur[idx], traco["velocidade"][idx, j]))
    return out, amostra


def leituras(out):
    """Por família, corte e horizonte: excesso de cada lado, a diferença A − B, no total e por divisão."""
    L = {}
    rz = lambda s, c: np.where(c > 0, s / np.maximum(c, 1), np.nan)
    for (f, q, h), A in out.items():
        T = A.sum(1)  # janela × lado × [soma, dias]
        ea, eb = np.nanmean(rz(T[:, 0, 0], T[:, 0, 1])), np.nanmean(rz(T[:, 1, 0], T[:, 1, 1]))
        L[f, q, h] = ea - eb
        L[f, q, h, "a"], L[f, q, h, "b"] = ea, eb
        L[f, q, h, "div"] = np.nanmean(rz(A[:, :, 0, 0], A[:, :, 0, 1]), 0) - np.nanmean(rz(A[:, :, 1, 0], A[:, :, 1, 1]), 0)
        L[f, q, h, "dias"] = (np.median(T[:, 0, 1]), np.median(T[:, 1, 1]))
    return L


if __name__ == "__main__":
    C, ibov, d, tick = carrega_pro()
    aprov = np.array([[dv in d["papeis"][t][1] for dv in DIV] for t in tick])
    if sys.argv[1] == "tempo":
        t0 = time.time(); leituras(mede(sorteia(C, ibov, 99001)[0], aprov)[0])
        print(f"{time.time() - t0:.1f}s por série; {len(tick)} papéis"); sys.exit()
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 6
    pasta = os.path.join(AQUI, "blocos"); os.makedirs(pasta, exist_ok=True)
    Sm, t0, feitos = [], time.time(), 0
    for ini in range(0, N_SIM, BLOCO):
        arq = os.path.join(pasta, f"{ini}.pkl")
        if not os.path.exists(arq):
            if feitos >= lim:
                print("parou; faltam blocos a partir de", ini); sys.exit()
            bl = [leituras(mede(sorteia(C, ibov, SEM + s)[0], aprov)[0]) for s in range(ini, min(ini + BLOCO, N_SIM))]
            pickle.dump(bl, open(arq + ".tmp", "wb")); os.replace(arq + ".tmp", arq)
            feitos += 1
            print("gravadas", min(ini + BLOCO, N_SIM), f"{time.time() - t0:.0f}s", flush=True)
        Sm += pickle.load(open(arq, "rb"))
    o, amostra = mede(C, aprov, guarda=True)
    pickle.dump({"S": Sm, "L": leituras(o), "amostra": amostra}, open(os.path.join(AQUI, "saida.pkl"), "wb"))
    print("FIM", f"{time.time() - t0:.0f}s")
