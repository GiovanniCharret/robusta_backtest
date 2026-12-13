"""Os papéis colados no setor e no Ibovespa batem a v3? Varredura barata. Registro de 13/12/2026 em planning/PLAN.md.
Uso: colados.py tempo | colados.py roda [blocos]"""
import os, pickle, sys, time, warnings
import numpy as np
import pandas as pd
from robusta_ml import config

warnings.filterwarnings("ignore")
AQUI = os.path.dirname(os.path.abspath(__file__))
JAN, QS, HS = config.FAIXA_EXTREMA_JANELAS, config.FAIXA_EXTREMA_PERCENTIS, config.FAIXA_EXTREMA_HORIZONTES  # a régua da v3
DIV = [tuple(d) for d in config.SETUP_DIVISOES]  # cinco divisões
VOL, MIN_TREINO, FUNDO_REF = config.EXTREMOS_VOL_LAG, 300, 0.30  # desvio móvel, treino mínimo, "no fundo" da referência
REGRAS = ["terco", "07", "085"]  # forte: terço mais correlacionado (principal); 0,7 e 0,85 fixos (secundárias)
REFS, CASOS = ["ibov", "setor"], ["a", "b"]  # referências e os dois casos
SEM, N_SIM, BLOCO = 41000, 200, 20  # sementes, séries sorteadas, séries por bloco gravado


def carrega():
    """Fechamentos no calendário do Ibovespa (lacunas internas preenchidas), divisões aprovadas e membros de setor."""
    d = pickle.load(open(os.path.join(AQUI, "dados.pkl"), "rb"))
    ibov = d["ibov"]
    tick = sorted(d["papeis"])
    C = pd.DataFrame({t: d["papeis"][t][0] for t in tick}).reindex(ibov.index)  # no calendário do índice
    ini, fim = C.apply(pd.Series.first_valid_index), C.apply(pd.Series.last_valid_index)
    C = C.ffill()  # lacuna de um dia vira retorno zero
    for t in tick:  # nada antes da listagem nem depois do último pregão
        C.loc[: ini[t] - pd.Timedelta(days=1), t] = np.nan
        C.loc[fim[t] + pd.Timedelta(days=1):, t] = np.nan
    aprov = np.array([[dv in d["papeis"][t][1] for dv in DIV] for t in tick])  # papel × divisão
    setor = pd.Series({t: d["setor"][t] for t in tick})
    conta = setor[setor != "Diversos"].value_counts()
    grupos = {s: [tick.index(t) for t in setor.index[setor == s]] for s in conta.index[conta >= 3]}  # setores com 3+
    return C, ibov, aprov, grupos, tick


def sorteia(C, ibov, semente):
    """Uma moeda por data para todos: o tamanho de cada movimento fica, a direção é sorteada (a correlação se mantém)."""
    moeda = np.random.default_rng(semente).choice([-1.0, 1.0], size=len(ibov))
    def vira(P):  # P: DataFrame de preços, uma coluna por série
        R = P.pct_change()
        m = R.mean()  # a deriva de cada série fica
        N = np.clip(m + (R - m).mul(moeda, axis=0), -0.95, None)  # espelha o afastamento da deriva
        base = P.bfill().iloc[0]  # primeiro preço de cada série
        L = (1 + N.fillna(0)).cumprod() * base
        return L.where(P.notna())  # mantém os vazios da série original
    return vira(C), vira(ibov.to_frame()).iloc[:, 0]


def indice_setor(C, grupos):
    """Para cada papel de setor com 3+ papéis, o nível do índice de peso igual dos OUTROS papéis do setor."""
    R = C.pct_change()
    S = pd.DataFrame(np.nan, index=C.index, columns=C.columns)
    for mem in grupos.values():
        sub = R.iloc[:, mem]
        soma, n = sub.sum(1, min_count=1), sub.notna().sum(1)
        for j in mem:
            rj = R.iloc[:, j]
            nout = n - rj.notna()  # quantos outros têm retorno no dia
            r = (soma - rj.fillna(0)) / nout
            r[nout < 2] = np.nan  # precisa de dois outros
            S.iloc[:, j] = (1 + r.fillna(0)).cumprod().where(r.notna().cummax())  # nível desde o primeiro retorno válido
    return S


def escore(P, w):
    """A régua da v3: distância à média de w dividida pelo desvio móvel dela."""
    dist = P / P.rolling(w).mean() - 1
    return dist / dist.rolling(VOL).std()


def mede(C, ibov, aprov, grupos):
    """Somas e contagens do excesso (não caiu menos a taxa-base do papel na divisão) por grupo, corte, horizonte, janela e divisão."""
    datas = C.index
    R, Ri = C.pct_change(), ibov.pct_change()
    S = indice_setor(C, grupos)
    Rs = S.pct_change()
    n = C.shape[1]
    # Fase 1: correlação no treino de cada divisão e os grupos "fortes".
    forte = {}
    corr = {}
    for k, (ini, _) in enumerate(DIV):
        tr = datas < pd.Timestamp(ini)
        ci = R[tr].corrwith(Ri[tr]).to_numpy()  # papel × Ibovespa
        cs = np.array([R[tr].iloc[:, j].corr(Rs[tr].iloc[:, j]) for j in range(n)])  # papel × outros do setor
        corr[k] = {"ibov": ci, "setor": cs}
        for ref, c in (("ibov", ci), ("setor", cs)):
            elig = aprov[:, k] & ~np.isnan(c)
            corte = np.quantile(c[elig], 2 / 3) if elig.sum() >= 3 else np.inf
            forte[ref, "terco", k] = elig & (c >= corte)
            forte[ref, "07", k] = elig & (c >= 0.7)
            forte[ref, "085", k] = elig & (c >= 0.85)
    G = ["v3"] + [(ref, reg, caso) for ref in REFS for reg in REGRAS for caso in CASOS]
    out = {(g, q, h): np.zeros((len(JAN), len(DIV), 2)) for g in G for q in QS for h in HS}  # [soma, contagem]
    dias = {}  # dias de faixa de cada grupo (para episódios; só o real usa)
    for a, w in enumerate(JAN):
        Z, Zi, Zs = escore(C, w).to_numpy(), escore(ibov, w).to_numpy(), escore(S, w).to_numpy()
        for h in HS:
            F = (C.shift(-h) / C - 1).to_numpy()
            Fi = (ibov.shift(-h) / ibov - 1).to_numpy()
            for k, (ini, fim) in enumerate(DIV):
                lo, hi = datas.searchsorted(pd.Timestamp(ini)), datas.searchsorted(pd.Timestamp(fim))
                # Ibovespa no fundo: corte de 30% do próprio treino, embargo h.
                vi = np.flatnonzero(~np.isnan(Zi) & ~np.isnan(Fi))
                tri = vi[vi < lo][:-h] if (vi < lo).sum() > h else vi[:0]
                ci = np.quantile(Zi[tri], FUNDO_REF) if len(tri) else np.nan
                for j in range(n):
                    if not aprov[j, k]:
                        continue
                    v = np.flatnonzero(~np.isnan(Z[:, j]) & ~np.isnan(F[:, j]))  # linhas válidas do papel
                    tr = v[v < lo][:-h]  # treino com embargo de h linhas
                    te = v[(v >= lo) & (v < hi)]
                    if len(tr) < MIN_TREINO or len(te) == 0:
                        continue
                    y = F[te, j] > 0  # não caiu
                    base = y.mean()  # taxa-base do papel na divisão
                    fora_i = Zi[te] > ci  # Ibovespa fora do fundo
                    vs = np.flatnonzero(~np.isnan(Zs[:, j]))
                    trs = vs[vs < lo][:-h]
                    fora_s = Zs[te, j] > np.quantile(Zs[trs, j], FUNDO_REF) if len(trs) >= MIN_TREINO else np.zeros(len(te), bool)
                    tem_s = ~np.isnan(Zs[te, j])
                    for q in QS:
                        m = Z[te, j] <= np.quantile(Z[tr, j], q)  # na faixa da v3
                        if not m.any():
                            continue
                        ex = y.astype(float) - base

                        def soma(g, mm):
                            out[g, q, h][a, k] += (ex[mm].sum(), mm.sum())
                            if w == 90:  # episódios descritos pela média de 90
                                dias.setdefault((g, q, h), []).extend(te[mm])
                        soma("v3", m)
                        for ref in REFS:
                            fora = fora_i if ref == "ibov" else (fora_s & tem_s)
                            for reg in REGRAS:
                                if forte[ref, reg, k][j]:
                                    soma((ref, reg, "a"), m)
                                    soma((ref, reg, "b"), m & fora)
    return out, {"forte": forte, "corr": corr, "dias": dias}


def leituras(out):
    """Por grupo, corte e horizonte: excesso (média das janelas) no total e por divisão; diferença contra a v3."""
    L = {}
    for (g, q, h), A in out.items():
        tot = A.sum(1)  # janela × [soma, contagem]
        L[g, q, h] = np.nanmean(np.where(tot[:, 1] > 0, tot[:, 0] / np.maximum(tot[:, 1], 1), np.nan))
        L[g, q, h, "div"] = np.nanmean(np.where(A[:, :, 1] > 0, A[:, :, 0] / np.maximum(A[:, :, 1], 1), np.nan), 0)
    for (g, q, h) in [k for k in out if k[0] != "v3"]:
        L[g, q, h, "dif"] = L[g, q, h] - L["v3", q, h]
        L[g, q, h, "difdiv"] = L[g, q, h, "div"] - L["v3", q, h, "div"]
    return L


if __name__ == "__main__":
    C, ibov, aprov, grupos, tick = carrega()
    if sys.argv[1] == "tempo":
        t0 = time.time()
        Cs, Is = sorteia(C, ibov, 99001)
        o, _ = mede(Cs, Is, aprov, grupos)
        L = leituras(o)
        print(f"{time.time() - t0:.1f}s por série; setores com índice: {len(grupos)}")
        t0 = time.time(); o, x = mede(C, ibov, aprov, grupos); print(f"real em {time.time() - t0:.1f}s")
        print(
              {(ref, reg): [int(x['forte'][ref, reg, k].sum()) for k in range(5)] for ref in REFS for reg in REGRAS})
        sys.exit()
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 6
    pasta = os.path.join(AQUI, "blocos"); os.makedirs(pasta, exist_ok=True)
    Sm, t0, feitos = [], time.time(), 0
    for ini in range(0, N_SIM, BLOCO):
        arq = os.path.join(pasta, f"{ini}.pkl")
        if not os.path.exists(arq):
            if feitos >= lim:
                print("parou; faltam blocos a partir de", ini); sys.exit()
            bl = []
            for s in range(ini, min(ini + BLOCO, N_SIM)):
                Cs, Is = sorteia(C, ibov, SEM + s)
                bl.append(leituras(mede(Cs, Is, aprov, grupos)[0]))
            pickle.dump(bl, open(arq + ".tmp", "wb")); os.replace(arq + ".tmp", arq)
            feitos += 1
            print("gravadas", min(ini + BLOCO, N_SIM), f"{time.time() - t0:.0f}s", flush=True)
        Sm += pickle.load(open(arq, "rb"))
    o, x = mede(C, ibov, aprov, grupos)
    pickle.dump({"S": Sm, "L": leituras(o), "extra": x, "tick": tick, "datas": C.index, "grupos": grupos},
                open(os.path.join(AQUI, "saida.pkl"), "wb"))
    print("FIM", f"{time.time() - t0:.0f}s")
