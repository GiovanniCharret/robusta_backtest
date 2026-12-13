"""O colado que se descolou como sinal de venda: aprofundamento do caso (b). Registro de 13/12/2026 em planning/PLAN.md.
Uso: vende.py tempo | vende.py roda [blocos]"""
import os, pickle, sys, time
import numpy as np
import pandas as pd
from colados import (AQUI, JAN, QS, HS, DIV, MIN_TREINO, FUNDO_REF, REFS, carrega, sorteia, indice_setor, escore)

SEM_IRMAS = os.environ.get("SEM_IRMAS") == "1"  # medida única de 13/12/2026: índice do setor sem as classes irmãs
SEM, N_SIM, BLOCO = (43000 if SEM_IRMAS else 42000), 200, 20
SUF = "_sem_irmas" if SEM_IRMAS else ""  # pastas e saída separadas da primeira medida


def indice_setor_sem_irmas(C, grupos):
    """Como indice_setor, mas sem o próprio papel e sem as classes da mesma empresa (quatro primeiros caracteres)."""
    R = C.pct_change()
    S = pd.DataFrame(np.nan, index=C.index, columns=C.columns)
    raiz = [c[:4] for c in C.columns]
    for mem in grupos.values():
        for j in mem:
            outros = [i for i in mem if raiz[i] != raiz[j]]  # outras empresas do setor
            sub = R.iloc[:, outros]
            n = sub.notna().sum(1)
            r = sub.sum(1, min_count=1) / n
            r[n < 2] = np.nan  # precisa de duas outras empresas no dia
            S.iloc[:, j] = (1 + r.fillna(0)).cumprod().where(r.notna().cummax())
    return S
NIVEIS = [0, 1, 2]  # terço menos colado, do meio, mais colado
CAMPOS = 5  # [soma de caiu menos a taxa de queda, dias, soma do retorno, soma do retorno menos a média do papel, soma de caiu]


def mede(C, ibov, aprov, grupos, guarda=False):
    """Somas por (referência, terço, corte, horizonte), janela e divisão, nos dias do caso (b); e os da v3 inteira."""
    datas, n = C.index, C.shape[1]
    R, Ri = C.pct_change(), ibov.pct_change()
    S = indice_setor_sem_irmas(C, grupos) if SEM_IRMAS else indice_setor(C, grupos)
    Rs = S.pct_change()
    nivel = {}  # (referência, divisão) -> terço de cada papel (-1 fora)
    for k, (ini, _) in enumerate(DIV):
        tr = datas < pd.Timestamp(ini)  # correlação só no treino
        ci = R[tr].corrwith(Ri[tr]).to_numpy()
        cs = np.array([R[tr].iloc[:, j].corr(Rs[tr].iloc[:, j]) for j in range(n)])
        for ref, c in (("ibov", ci), ("setor", cs)):
            elig = aprov[:, k] & ~np.isnan(c)
            lv = np.full(n, -1)
            if elig.sum() >= 3:
                a, b = np.quantile(c[elig], [1 / 3, 2 / 3])
                lv[elig] = np.where(c[elig] >= b, 2, np.where(c[elig] >= a, 1, 0))
            nivel[ref, k] = lv
    G = ["v3"] + [(ref, v) for ref in REFS for v in NIVEIS]
    out = {(g, q, h): np.zeros((len(JAN), len(DIV), CAMPOS)) for g in G for q in QS for h in HS}
    lista = []  # dias do terço mais colado, média de 90 (só para o real)
    for a, w in enumerate(JAN):
        Z, Zi, Zs = escore(C, w).to_numpy(), escore(ibov, w).to_numpy(), escore(S, w).to_numpy()
        for h in HS:
            F = (C.shift(-h) / C - 1).to_numpy()
            Fi = (ibov.shift(-h) / ibov - 1).to_numpy()
            vi = np.flatnonzero(~np.isnan(Zi) & ~np.isnan(Fi))
            for k, (ini, fim) in enumerate(DIV):
                lo, hi = datas.searchsorted(pd.Timestamp(ini)), datas.searchsorted(pd.Timestamp(fim))
                tri = vi[vi < lo][:-h]
                ci = np.quantile(Zi[tri], FUNDO_REF)  # Ibovespa no fundo: 30% do próprio treino
                for j in range(n):
                    if not aprov[j, k]:
                        continue
                    v = np.flatnonzero(~np.isnan(Z[:, j]) & ~np.isnan(F[:, j]))
                    tr, te = v[v < lo][:-h], v[(v >= lo) & (v < hi)]
                    if len(tr) < MIN_TREINO or len(te) == 0:
                        continue
                    ret = F[te, j]
                    caiu = (ret <= 0).astype(float)
                    bc, br = caiu.mean(), ret.mean()  # taxa de queda e retorno médio do papel na divisão
                    vs = np.flatnonzero(~np.isnan(Zs[:, j]))
                    trs = vs[vs < lo][:-h]
                    fora_s = (Zs[te, j] > np.quantile(Zs[trs, j], FUNDO_REF)) if len(trs) >= MIN_TREINO else np.zeros(len(te), bool)
                    fora = {"ibov": Zi[te] > ci, "setor": fora_s & ~np.isnan(Zs[te, j])}
                    for q in QS:
                        m = Z[te, j] <= np.quantile(Z[tr, j], q)  # na faixa da v3
                        if not m.any():
                            continue
                        def soma(g, mm):
                            out[g, q, h][a, k] += ((caiu[mm] - bc).sum(), mm.sum(), ret[mm].sum(), (ret[mm] - br).sum(), caiu[mm].sum())
                        soma("v3", m)
                        for ref in REFS:
                            lv = nivel[ref, k][j]
                            if lv >= 0:
                                mm = m & fora[ref]
                                soma((ref, lv), mm)
                                if guarda and w == 90 and lv == 2:
                                    lista += [(ref, q, h, j, t, r) for t, r in zip(te[mm], ret[mm])]
    return out, {"nivel": nivel, "lista": lista}


def leituras(out):
    """Média das janelas de: proteção, retorno relativo, retorno absoluto e caiu absoluto; proteção por divisão; escada."""
    L = {}
    rz = lambda s, c: np.where(c > 0, s / np.maximum(c, 1), np.nan)
    for (g, q, h), A in out.items():
        T = A.sum(1)  # soma das divisões
        L[g, q, h, "prot"] = np.nanmean(rz(T[:, 0], T[:, 1]))
        L[g, q, h, "ret"] = np.nanmean(rz(T[:, 2], T[:, 1]))
        L[g, q, h, "rel"] = np.nanmean(rz(T[:, 3], T[:, 1]))
        L[g, q, h, "caiu"] = np.nanmean(rz(T[:, 4], T[:, 1]))
        L[g, q, h, "div"] = np.nanmean(rz(A[:, :, 0], A[:, :, 1]), 0)
        L[g, q, h, "dias"] = np.median(T[:, 1])
    for ref in REFS:
        for q in QS:
            for h in HS:
                L[(ref, 2), q, h, "escada"] = L[(ref, 2), q, h, "prot"] - L[(ref, 0), q, h, "prot"]
    return L


if __name__ == "__main__":
    C, ibov, aprov, grupos, tick = carrega()
    if sys.argv[1] == "tempo":
        t0 = time.time(); Cs, Is = sorteia(C, ibov, 99001); leituras(mede(Cs, Is, aprov, grupos)[0])
        print(f"{time.time() - t0:.1f}s por série"); sys.exit()
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 6
    pasta = os.path.join(AQUI, "blocos_vende" + SUF); os.makedirs(pasta, exist_ok=True)
    Sm, t0, feitos = [], time.time(), 0
    for ini in range(0, N_SIM, BLOCO):
        arq = os.path.join(pasta, f"{ini}.pkl")
        if not os.path.exists(arq):
            if feitos >= lim:
                print("parou; faltam blocos a partir de", ini); sys.exit()
            bl = [leituras(mede(*sorteia(C, ibov, SEM + s), aprov, grupos)[0]) for s in range(ini, min(ini + BLOCO, N_SIM))]
            pickle.dump(bl, open(arq + ".tmp", "wb")); os.replace(arq + ".tmp", arq)
            feitos += 1
            print("gravadas", min(ini + BLOCO, N_SIM), f"{time.time() - t0:.0f}s", flush=True)
        Sm += pickle.load(open(arq, "rb"))
    o, x = mede(C, ibov, aprov, grupos, guarda=True)
    pickle.dump({"S": Sm, "L": leituras(o), "extra": x, "tick": tick, "datas": C.index, "ibov": ibov, "C": C},
                open(os.path.join(AQUI, "saida_vende" + SUF + ".pkl"), "wb"))
    print("FIM", f"{time.time() - t0:.0f}s")
