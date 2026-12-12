"""A ponta short: KNN do Ibovespa com as médias duas a duas (e as quatro juntas), contra o decil 9 e a zona 7 a 9 da média
de 90. y = o Ibovespa caiu em h pregões. Registro de 12/12/2026 em planning/DIARIO_MODELOS_NA_CAUDA.md.
Uso: curta.py baixa | curta.py tempo | curta.py roda [blocos]"""
import itertools, os, pickle, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from robusta_ml import config
from robusta_ml.data import load_prices
from robusta_ml.painel_classificacao import escores, sorteia_direcao
from robusta_ml.sweep_decis import divide_por_janela_calendario

warnings.filterwarnings("ignore")
AQUI = os.path.dirname(os.path.abspath(__file__))
ARQ = os.path.join(AQUI, "bvsp_20261212.pkl")  # Ibovespa baixado para este estudo
JAN, HS, DIV = [20, 50, 90, 200], [20, 45], [tuple(d) for d in config.SETUP_DIVISOES]
COMBOS = [c for c in itertools.combinations(JAN, 2)] + [tuple(JAN)]  # seis pares e as quatro juntas
KS = [5, 11, 21, 51]
REGUAS = ["d9", "zona"]  # decil 9 e zona 7 a 9
SEM, N_SIM, BLOCO = 38000, 500, 20


def notas(A, y, pos, B, h, kmax):
    """Nota de "cai" para cada k: no treino, fora da amostra (vizinhos a mais de h pregões); no teste, vizinhos do treino.
    Desempate: entre notas iguais, vale a menor distância média aos vizinhos."""
    nn = NearestNeighbors(n_neighbors=min(len(A), kmax + 2 * h + 1)).fit(A)  # no máximo 2h+1 vizinhos caem no expurgo
    dtr, itr = nn.kneighbors(A)  # vizinhos de cada dia do treino
    ok = np.abs(pos[itr] - pos[:, None]) > h  # fora: ele mesmo e os dias de retorno sobreposto
    ordem = np.cumsum(ok, 1)  # posição de cada vizinho válido
    dte, ite = nn.kneighbors(B, n_neighbors=kmax)  # vizinhos dos dias de teste
    out = {}
    for k in KS:
        sel = ok & (ordem <= k)  # os k primeiros vizinhos válidos
        assert (sel.sum(1) == k).all()
        s_tr = (y[itr] * sel).sum(1) / k - 1e-6 * (dtr * sel).sum(1) / k  # fração que caiu, desempatada pela distância
        s_te = y[ite[:, :k]].mean(1) - 1e-6 * dte[:, :k].mean(1)
        out[k] = (s_tr, s_te)
    return out


def mede(close):
    """Por horizonte, divisão, combinação, k e régua: os avisos do KNN e os decis do teste."""
    z = escores(close, JAN, config.EXTREMOS_VOL_LAG)
    Z = pd.concat([z[w] for w in JAN], axis=1).to_numpy()
    v = close.to_numpy()
    out = {}
    for h in HS:
        r = np.full(len(v), np.nan)
        r[:-h] = v[h:] / v[:-h] - 1  # retorno em h pregões
        ok = ~np.isnan(Z).any(1) & ~np.isnan(r)
        idx, X, rr = close.index[ok], Z[ok], r[ok]
        y = (rr <= 0).astype(float)  # 1 = caiu
        for i, d in enumerate(DIV):
            tr, te = divide_por_janela_calendario(idx, d[0], d[1], embargo=h)
            if len(tr) < 300 or len(te) == 0:
                continue
            cortes = np.quantile(X[tr, 2], np.arange(1, 10) / 10)  # decis da média de 90, só do treino
            dtr_, dte_ = np.searchsorted(cortes, X[tr, 2], "right"), np.searchsorted(cortes, X[te, 2], "right")
            frac = {"d9": (dtr_ == 9).mean(), "zona": (dtr_ >= 7).mean()}  # quanto cada régua cobriu no treino
            mu, sd = X[tr].mean(0), X[tr].std(0)
            A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
            R = {"y": y[te].astype(bool), "ret": rr[te], "dec": dte_, "data": idx[te].values, "av": {},
                 "d9": dte_ == 9, "zona": dte_ >= 7}
            for c in COMBOS:
                col = [JAN.index(w) for w in c]
                for k, (s_tr, s_te) in notas(A[:, col], y[tr], np.asarray(tr), B[:, col], h, max(KS)).items():
                    for g in REGUAS:
                        R["av"][c, k, g] = s_te >= np.quantile(s_tr, 1 - frac[g])
            out[h, i] = R
    return out


def leituras(out):
    """Por horizonte, combinação, k e régua: KNN menos régua (caiu e retorno), KNN sozinho e cobertura; réguas sozinhas."""
    L = {}
    f = lambda a, m: a[m].mean() if m.any() else np.nan
    for h in HS:
        R = [out[h, i] for i in range(len(DIV)) if (h, i) in out]
        for g in REGUAS:
            L[h, "regua", g] = np.nanmean([f(o["y"], o[g]) - o["y"].mean() for o in R])
            L[h, "regua_ret", g] = np.nanmean([f(o["ret"], o[g]) - o["ret"].mean() for o in R])
            for c in COMBOS:
                for k in KS:
                    m = [o["av"][c, k, g] for o in R]
                    L[h, c, k, g] = np.nanmean([f(o["y"], a) - f(o["y"], o[g]) for a, o in zip(m, R)])
                    L[h, c, k, g, "ret"] = np.nanmean([f(o["ret"], a) - f(o["ret"], o[g]) for a, o in zip(m, R)])
                    L[h, c, k, g, "so"] = np.nanmean([f(o["y"], a) - o["y"].mean() for a, o in zip(m, R)])
                    L[h, c, k, g, "cob"] = np.mean([a.mean() for a in m])
    return L


if __name__ == "__main__":
    if sys.argv[1] == "baixa":
        c = load_prices("^BVSP", "max")["Close"].dropna()
        pickle.dump(c, open(ARQ, "wb"))
        print("Ibovespa de", c.index[0].date(), "a", c.index[-1].date(), len(c), "pregões")
        sys.exit()
    close = pickle.load(open(ARQ, "rb"))
    if sys.argv[1] == "tempo":
        t0 = time.time(); L = leituras(mede(sorteia_direcao(close, 99001)))
        cob = [v for k, v in L.items() if k[-1] == "cob"]
        print(f"{time.time() - t0:.1f}s por série; cobertura de {min(cob):.3f} a {max(cob):.3f}")
        sys.exit()
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 6  # quantos blocos rodar nesta chamada
    pasta = os.path.join(AQUI, "curta_blocos"); os.makedirs(pasta, exist_ok=True)
    S, t0, feitos = [], time.time(), 0
    for ini in range(0, N_SIM, BLOCO):
        a = os.path.join(pasta, f"{ini}.pkl")
        if not os.path.exists(a):
            if feitos >= lim:
                print("parou; faltam blocos a partir de", ini); sys.exit()
            bl = [leituras(mede(sorteia_direcao(close, SEM + s))) for s in range(ini, min(ini + BLOCO, N_SIM))]
            pickle.dump(bl, open(a + ".tmp", "wb")); os.replace(a + ".tmp", a)
            feitos += 1
            print("gravadas", min(ini + BLOCO, N_SIM), f"{time.time() - t0:.0f}s", flush=True)
        S += pickle.load(open(a, "rb"))
    real = mede(close)
    pickle.dump({"S": S, "real": real, "L": leituras(real), "close": close}, open(os.path.join(AQUI, "curta_out.pkl"), "wb"))
    print("FIM", f"{time.time() - t0:.0f}s")
