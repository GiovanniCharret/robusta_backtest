"""Réplica do colado que se descolou nos papéis FORA da lista. Registro de 13/12/2026 em planning/PLAN.md.
Uso: fora.py tempo | fora.py roda [blocos]"""
import os, pickle, sys, time
import numpy as np
import pandas as pd
from colados import AQUI, JAN, QS, HS, DIV, MIN_TREINO, FUNDO_REF, sorteia, escore
from vende import indice_setor_sem_irmas

SEM, N_SIM, BLOCO = 44000, 200, 20
UNIV = ["fora", "lista"]
CAMPOS = 5  # [caiu menos a taxa de queda, dias, retorno, retorno menos a média do papel, caiu]


def carrega():
    """Lista e fora no calendário do Ibovespa; divisões aprovadas; marca de fora; setores com 3+ papéis no conjunto."""
    a = pickle.load(open(os.path.join(AQUI, "dados.pkl"), "rb"))
    b = pickle.load(open(os.path.join(AQUI, "dados_fora.pkl"), "rb"))
    ibov = a["ibov"]
    pap = {**a["papeis"], **b["papeis"]}
    st = {**a["setor"], **b["setor"]}
    tick = sorted(pap)
    C = pd.DataFrame({t: pap[t][0] for t in tick}).reindex(ibov.index)
    ini, fim = C.apply(pd.Series.first_valid_index), C.apply(pd.Series.last_valid_index)
    C = C.ffill()
    for t in tick:  # nada antes da listagem nem depois do último pregão
        C.loc[: ini[t] - pd.Timedelta(days=1), t] = np.nan
        C.loc[fim[t] + pd.Timedelta(days=1):, t] = np.nan
    aprov = np.array([[dv in pap[t][1] for dv in DIV] for t in tick])
    de_fora = np.array([t in b["papeis"] for t in tick])
    setor = pd.Series({t: st[t] for t in tick})
    conta = setor[setor != "Diversos"].value_counts()
    grupos = {s: [tick.index(t) for t in setor.index[setor == s]] for s in conta.index[conta >= 3]}
    return C, ibov, aprov, de_fora, grupos, tick


def mede(C, ibov, aprov, de_fora, grupos, guarda=False):
    """Somas por (universo, terço, corte, horizonte), janela e divisão, no caso (b) com o setor."""
    datas, n = C.index, C.shape[1]
    R = C.pct_change()
    S = indice_setor_sem_irmas(C, grupos)
    Rs = S.pct_change()
    nivel = {}
    for k, (ini, _) in enumerate(DIV):
        tr = datas < pd.Timestamp(ini)  # correlação só no treino
        cs = np.array([R[tr].iloc[:, j].corr(Rs[tr].iloc[:, j]) for j in range(n)])
        lv = np.full(n, -1)
        for u, mask in (("fora", de_fora), ("lista", ~de_fora)):  # terço dentro de cada universo
            elig = aprov[:, k] & mask & ~np.isnan(cs)
            if elig.sum() >= 3:
                a, b = np.quantile(cs[elig], [1 / 3, 2 / 3])
                lv[elig] = np.where(cs[elig] >= b, 2, np.where(cs[elig] >= a, 1, 0))
        nivel[k] = lv
    G = [(u, v) for u in UNIV for v in (0, 1, 2)]
    out = {(g, q, h): np.zeros((len(JAN), len(DIV), CAMPOS)) for g in G for q in QS for h in HS}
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
                    if len(tr) < MIN_TREINO or len(te) == 0:
                        continue
                    vs = np.flatnonzero(~np.isnan(Zs[:, j]))
                    trs = vs[vs < lo][:-h]
                    if len(trs) < MIN_TREINO:
                        continue
                    ret = F[te, j]
                    caiu = (ret <= 0).astype(float)
                    bc, br = caiu.mean(), ret.mean()
                    fora_s = (Zs[te, j] > np.quantile(Zs[trs, j], FUNDO_REF)) & ~np.isnan(Zs[te, j])  # setor fora do fundo
                    g = ("fora" if de_fora[j] else "lista", nivel[k][j])
                    for q in QS:
                        mm = (Z[te, j] <= np.quantile(Z[tr, j], q)) & fora_s  # caso (b)
                        if not mm.any():
                            continue
                        out[g, q, h][a, k] += ((caiu[mm] - bc).sum(), mm.sum(), ret[mm].sum(), (ret[mm] - br).sum(), caiu[mm].sum())
                        if guarda and w == 90 and g[1] == 2:
                            lista += [(g[0], q, h, j, t, r) for t, r in zip(te[mm], ret[mm])]
    return out, {"nivel": nivel, "lista": lista}


def leituras(out):
    """Média das janelas por grupo; e os universos juntos (somas de fora e da lista)."""
    out = dict(out)
    for v in (0, 1, 2):
        for q in QS:
            for h in HS:
                out[("juntos", v), q, h] = out[("fora", v), q, h] + out[("lista", v), q, h]
    L = {}
    rz = lambda s, c: np.where(c > 0, s / np.maximum(c, 1), np.nan)
    for (g, q, h), A in out.items():
        T = A.sum(1)
        for i, nome in ((0, "prot"), (2, "ret"), (3, "rel"), (4, "caiu")):
            L[g, q, h, nome] = np.nanmean(rz(T[:, i], T[:, 1]))
        L[g, q, h, "div"] = np.nanmean(rz(A[:, :, 0], A[:, :, 1]), 0)
        L[g, q, h, "dias"] = np.median(T[:, 1])
    return L


if __name__ == "__main__":
    C, ibov, aprov, de_fora, grupos, tick = carrega()
    if sys.argv[1] == "tempo":
        t0 = time.time(); Cs, Is = sorteia(C, ibov, 99001); leituras(mede(Cs, Is, aprov, de_fora, grupos)[0])
        print(f"{time.time() - t0:.1f}s por série; {C.shape[1]} papéis, {de_fora.sum()} de fora; setores {len(grupos)}"); sys.exit()
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 6
    pasta = os.path.join(AQUI, "blocos_fora"); os.makedirs(pasta, exist_ok=True)
    Sm, t0, feitos = [], time.time(), 0
    for ini in range(0, N_SIM, BLOCO):
        arq = os.path.join(pasta, f"{ini}.pkl")
        if not os.path.exists(arq):
            if feitos >= lim:
                print("parou; faltam blocos a partir de", ini); sys.exit()
            bl = [leituras(mede(*sorteia(C, ibov, SEM + s), aprov, de_fora, grupos)[0]) for s in range(ini, min(ini + BLOCO, N_SIM))]
            pickle.dump(bl, open(arq + ".tmp", "wb")); os.replace(arq + ".tmp", arq)
            feitos += 1
            print("gravadas", min(ini + BLOCO, N_SIM), f"{time.time() - t0:.0f}s", flush=True)
        Sm += pickle.load(open(arq, "rb"))
    o, x = mede(C, ibov, aprov, de_fora, grupos, guarda=True)
    pickle.dump({"S": Sm, "L": leituras(o), "extra": x, "tick": tick, "datas": C.index, "de_fora": de_fora},
                open(os.path.join(AQUI, "saida_fora.pkl"), "wb"))
    print("FIM", f"{time.time() - t0:.0f}s")
