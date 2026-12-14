"""O colado que caiu sozinho com os grupos do usuário e a lista pro. Registro de 13/12/2026 em planning/PLAN.md
("o colado que caiu sozinho, com os grupos do usuário e a lista pro"). Uso: vende_pro.py tempo | vende_pro.py roda [blocos]"""
import os, pickle, sys, time
import numpy as np
import pandas as pd
from colados import JAN, QS, HS, DIV, MIN_TREINO, FUNDO_REF, sorteia, escore
from correlacoes_pro import AQUI, carrega_pro, pares_de

SEM, N_SIM, BLOCO = 45000, 200, 20
CAMPOS = 5  # [caiu menos a taxa de queda, dias, retorno, retorno menos a média do papel, caiu]


def indices(C, pares):
    """Nível do índice das pares de cada papel (NaN quando há menos de duas pares)."""
    R = C.pct_change()
    S = pd.DataFrame(np.nan, index=C.index, columns=C.columns)
    for t, p in pares.items():
        if len(p) < 2:
            continue
        sub = R[p]
        r = sub.mean(axis=1).where(sub.notna().sum(axis=1) >= 2)
        S[t] = (1 + r.fillna(0)).cumprod().where(r.notna().cummax())
    return S


def mede(C, aprov, pares, tick, guarda=False):
    """Somas por (terço, corte, horizonte), janela e divisão, nos dias da regra (papel no corte, grupo fora do fundo)."""
    datas, n = C.index, C.shape[1]
    S = indices(C, pares)
    R, Rs = C.pct_change(), S.pct_change()
    nivel = {}
    for k, (ini, _) in enumerate(DIV):
        tr = datas < pd.Timestamp(ini)  # correlação só no treino
        cs = np.array([R[tr].iloc[:, j].corr(Rs[tr].iloc[:, j]) for j in range(n)])
        elig = aprov[:, k] & ~np.isnan(cs)
        lv = np.full(n, -1)
        if elig.sum() >= 3:
            a, b = np.quantile(cs[elig], [1 / 3, 2 / 3])
            lv[elig] = np.where(cs[elig] >= b, 2, np.where(cs[elig] >= a, 1, 0))
        nivel[k] = lv
    out = {(v, q, h): np.zeros((len(JAN), len(DIV), CAMPOS)) for v in (0, 1, 2) for q in QS for h in HS}
    lista = []
    for a, w in enumerate(JAN):
        Z, Zs = escore(C, w).to_numpy(), escore(S, w).to_numpy()
        for h in HS:
            F = (C.shift(-h) / C - 1).to_numpy()
            for k, (ini, fim) in enumerate(DIV):
                lo, hi = datas.searchsorted(pd.Timestamp(ini)), datas.searchsorted(pd.Timestamp(fim))
                for j in range(n):
                    if not aprov[j, k] or nivel[k][j] < 0:
                        continue
                    v = np.flatnonzero(~np.isnan(Z[:, j]) & ~np.isnan(F[:, j]))
                    tr, te = v[v < lo][:-h], v[(v >= lo) & (v < hi)]
                    vs = np.flatnonzero(~np.isnan(Zs[:, j]))
                    trs = vs[vs < lo][:-h]
                    if len(tr) < MIN_TREINO or len(te) == 0 or len(trs) < MIN_TREINO:
                        continue
                    ret = F[te, j]
                    caiu = (ret <= 0).astype(float)
                    bc, br = caiu.mean(), ret.mean()
                    fora = (Zs[te, j] > np.quantile(Zs[trs, j], FUNDO_REF)) & ~np.isnan(Zs[te, j])  # grupo fora do fundo
                    for q in QS:
                        mm = (Z[te, j] <= np.quantile(Z[tr, j], q)) & fora
                        if not mm.any():
                            continue
                        out[nivel[k][j], q, h][a, k] += ((caiu[mm] - bc).sum(), mm.sum(), ret[mm].sum(),
                                                         (ret[mm] - br).sum(), caiu[mm].sum())
                        if guarda and w == 90 and nivel[k][j] == 2:
                            lista += [(q, h, tick[j], t, r) for t, r in zip(te[mm], ret[mm])]
    return out, lista


def leituras(out):
    """Média das janelas: proteção, retorno, retorno relativo, caiu; proteção por divisão; dias."""
    L = {}
    rz = lambda s, c: np.where(c > 0, s / np.maximum(c, 1), np.nan)
    for (v, q, h), A in out.items():
        T = A.sum(1)
        for i, nome in ((0, "prot"), (2, "ret"), (3, "rel"), (4, "caiu")):
            L[v, q, h, nome] = np.nanmean(rz(T[:, i], T[:, 1]))
        L[v, q, h, "div"] = np.nanmean(rz(A[:, :, 0], A[:, :, 1]), 0)
        L[v, q, h, "dias"] = np.median(T[:, 1])
    return L


if __name__ == "__main__":
    C, ibov, d, tick = carrega_pro()
    aprov = np.array([[dv in d["papeis"][t][1] for dv in DIV] for t in tick])
    pares = {t: pares_de(t, tick, d["info"]) for t in tick}
    if sys.argv[1] == "tempo":
        t0 = time.time(); Cs, _ = sorteia(C, ibov, 99001); leituras(mede(Cs, aprov, pares, tick)[0])
        print(f"{time.time() - t0:.1f}s por série; {len(tick)} papéis"); sys.exit()
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 6
    pasta = os.path.join(AQUI, "blocos_pro"); os.makedirs(pasta, exist_ok=True)
    Sm, t0, feitos = [], time.time(), 0
    for ini in range(0, N_SIM, BLOCO):
        arq = os.path.join(pasta, f"{ini}.pkl")
        if not os.path.exists(arq):
            if feitos >= lim:
                print("parou; faltam blocos a partir de", ini); sys.exit()
            bl = [leituras(mede(sorteia(C, ibov, SEM + s)[0], aprov, pares, tick)[0]) for s in range(ini, min(ini + BLOCO, N_SIM))]
            pickle.dump(bl, open(arq + ".tmp", "wb")); os.replace(arq + ".tmp", arq)
            feitos += 1
            print("gravadas", min(ini + BLOCO, N_SIM), f"{time.time() - t0:.0f}s", flush=True)
        Sm += pickle.load(open(arq, "rb"))
    o, lista = mede(C, aprov, pares, tick, guarda=True)
    pickle.dump({"S": Sm, "L": leituras(o), "lista": lista, "datas": C.index, "info": d["info"]},
                open(os.path.join(AQUI, "saida_pro.pkl"), "wb"))
    print("FIM", f"{time.time() - t0:.0f}s")
