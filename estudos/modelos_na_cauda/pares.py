"""KNN do Ibovespa com as médias duas a duas (e as quatro juntas como referência), contra os decis 1 e 2 da média de 90.
Rascunho de 02/12/2026; o registro vai para DIARIO_MODELOS_NA_CAUDA.md antes de rodar. Uso: pares.py tempo | pares.py roda"""
import itertools, os, pickle, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from robusta_ml import config
from robusta_ml.painel_classificacao import escores, sorteia_direcao
from robusta_ml.sweep_decis import divide_por_janela_calendario

warnings.filterwarnings("ignore")
AQUI = os.path.dirname(os.path.abspath(__file__))
JAN, HS, DIV = [20, 50, 90, 200], [20, 45], [tuple(d) for d in config.SETUP_DIVISOES]
COMBOS = [c for c in itertools.combinations(JAN, 2)] + [tuple(JAN)]  # seis pares e as quatro juntas
KS = [5, 11, 21, 51]
SEM, N_SIM, FRAC = 37000, 500, 0.10  # avisa em 10% dos dias, a fração de um decil


def notas(A, y, pos, B, h, kmax):
    """Nota de "não cai" para cada k: no treino, fora da amostra (vizinhos a mais de h pregões); no teste, vizinhos do treino.
    Desempate: entre notas iguais, vale a média das distâncias aos vizinhos (mais perto = mais confiante)."""
    nn = NearestNeighbors(n_neighbors=min(len(A), kmax + 2 * h + 1)).fit(A)  # no máximo 2h+1 vizinhos caem no expurgo
    dtr, itr = nn.kneighbors(A)  # vizinhos de cada dia do treino
    ok = np.abs(pos[itr] - pos[:, None]) > h  # fora: ele mesmo e os dias de retorno sobreposto
    ordem = np.cumsum(ok, 1)  # posição de cada vizinho válido
    dte, ite = nn.kneighbors(B, n_neighbors=kmax)  # vizinhos dos dias de teste
    out = {}
    for k in KS:
        sel = ok & (ordem <= k)  # os k primeiros vizinhos válidos
        assert (sel.sum(1) == k).all()
        s_tr = (y[itr] * sel).sum(1) / k - 1e-6 * (dtr * sel).sum(1) / k  # fração que não caiu, desempatada pela distância
        s_te = y[ite[:, :k]].mean(1) - 1e-6 * dte[:, :k].mean(1)
        out[k] = (s_tr, s_te)
    return out


def mede(close):
    """Por horizonte, divisão, combinação e k: os avisos do KNN (10% de nota mais alta, corte do treino) e os decis do teste."""
    z = escores(close, JAN, config.EXTREMOS_VOL_LAG)
    Z = pd.concat([z[w] for w in JAN], axis=1).to_numpy()
    v = close.to_numpy()
    out = {}
    for h in HS:
        r = np.full(len(v), np.nan)
        r[:-h] = v[h:] / v[:-h] - 1  # retorno em h pregões
        ok = ~np.isnan(Z).any(1) & ~np.isnan(r)
        idx, X, y = close.index[ok], Z[ok], (r[ok] > 0).astype(float)
        for i, d in enumerate(DIV):
            tr, te = divide_por_janela_calendario(idx, d[0], d[1], embargo=h)
            if len(tr) < 300 or len(te) == 0:
                continue
            cortes = np.quantile(X[tr, 2], np.arange(1, 10) / 10)  # decis da média de 90, só do treino
            dec = np.searchsorted(cortes, X[te, 2], "right")
            mu, sd = X[tr].mean(0), X[tr].std(0)
            A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
            R = {"y": y[te].astype(bool), "dec": dec, "data": idx[te].values, "av": {}}
            for c in COMBOS:
                col = [JAN.index(w) for w in c]
                for k, (s_tr, s_te) in notas(A[:, col], y[tr], np.asarray(tr), B[:, col], h, max(KS)).items():
                    R["av"][c, k] = s_te >= np.quantile(s_tr, 1 - FRAC)
            out[h, i] = R
    return out


def leituras(out):
    """Por horizonte, combinação e k: KNN sozinho (menos a taxa-base) e KNN contra os decis 1 e 2; mais as réguas sozinhas."""
    L = {}
    f = lambda a, m: a[m].mean() if m.any() else np.nan
    for h in HS:
        R = [out[h, i] for i in range(len(DIV)) if (h, i) in out]
        for g in (1, 2):
            L[h, "regua", g] = np.nanmean([f(o["y"], o["dec"] == g) - o["y"].mean() for o in R])
        for c in COMBOS:
            for k in KS:
                fk = [f(o["y"], o["av"][c, k]) for o in R]
                L[h, c, k, "so"] = np.nanmean([a - o["y"].mean() for a, o in zip(fk, R)])
                for g in (1, 2):
                    L[h, c, k, g] = np.nanmean([a - f(o["y"], o["dec"] == g) for a, o in zip(fk, R)])
                L[h, c, k, "cob"] = np.mean([o["av"][c, k].mean() for o in R])
    return L


if __name__ == "__main__":
    close = pickle.load(open(os.path.join(AQUI, "bvsp.pkl"), "rb"))
    if sys.argv[1] == "tempo":
        t0 = time.time(); L = leituras(mede(sorteia_direcao(close, 99001)))
        print(f"{time.time() - t0:.1f}s por série;", "cobertura média", round(np.mean([v for k, v in L.items() if k[-1] == "cob"]), 3),
              "mín", round(min(v for k, v in L.items() if k[-1] == "cob"), 3), "máx", round(max(v for k, v in L.items() if k[-1] == "cob"), 3))
        sys.exit()
    pasta = os.path.join(AQUI, "pares_blocos"); os.makedirs(pasta, exist_ok=True)
    S, t0 = [], time.time()
    for ini in range(0, N_SIM, 25):
        a = os.path.join(pasta, f"{ini}.pkl")
        if not os.path.exists(a):
            bl = [leituras(mede(sorteia_direcao(close, SEM + s))) for s in range(ini, min(ini + 25, N_SIM))]
            pickle.dump(bl, open(a + ".tmp", "wb")); os.replace(a + ".tmp", a)
            print("gravadas", min(ini + 25, N_SIM), f"{time.time() - t0:.0f}s", flush=True)
        S += pickle.load(open(a, "rb"))
    real = mede(close)
    pickle.dump({"S": S, "real": real, "L": leituras(real), "close": close}, open(os.path.join(AQUI, "pares_out.pkl"), "wb"))
    print("FIM", f"{time.time() - t0:.0f}s")
