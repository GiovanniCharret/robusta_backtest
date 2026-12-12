"""KNN de k = 5 só com a média de 90 do Ibovespa (registro de 02/12/2026 em DIARIO_MODELOS_NA_CAUDA.md).
Avisa "não cai" quando pelo menos 4 dos 5 vizinhos não caíram. Uso: knn90.py"""
import os, pickle, time, warnings
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from robusta_ml import config
from robusta_ml.painel_classificacao import escores, sorteia_direcao
from robusta_ml.sweep_decis import divide_por_janela_calendario

warnings.filterwarnings("ignore")
AQUI = os.path.dirname(os.path.abspath(__file__))
HS, DIV, K, CORTE = [20, 45], [tuple(d) for d in config.SETUP_DIVISOES], 5, 0.8
SEM, N_SIM = 36000, 500


def nota_fora(A, y, pos, h):
    """Nota do treino fora da amostra: vizinhos só entre os dias a mais de h pregões de distância no tempo."""
    nn = NearestNeighbors(n_neighbors=min(len(A), K + 2 * h + 200)).fit(A)  # pede vizinhos de sobra
    _, ind = nn.kneighbors(A)  # vizinhos de cada dia do treino, do mais perto ao mais longe
    out = np.empty(len(A))
    for i in range(len(A)):
        ok = ind[i][np.abs(pos[ind[i]] - pos[i]) > h][:K]  # descarta ele mesmo e os dias de retorno sobreposto
        assert len(ok) == K
        out[i] = y[ok].mean()  # fração dos 5 vizinhos que não caíram
    return out


def mede(close):
    """Por horizonte e divisão: os dias de teste, o decil 0, a nota do KNN e o aviso."""
    z = escores(close, [90], config.EXTREMOS_VOL_LAG)[90].to_numpy()  # distância à média de 90 em desvios-padrão
    v = close.to_numpy()
    out = {}
    for h in HS:
        r = np.full(len(v), np.nan)
        r[:-h] = v[h:] / v[:-h] - 1  # retorno em h pregões
        ok = ~np.isnan(z) & ~np.isnan(r)
        idx, X, y = close.index[ok], z[ok], r[ok] > 0
        for i, d in enumerate(DIV):
            tr, te = divide_por_janela_calendario(idx, d[0], d[1], embargo=h)
            if len(tr) < 300 or len(te) == 0:
                continue
            c0 = np.quantile(X[tr], 0.1)  # corte do decil 0, só do treino
            mu, sd = X[tr].mean(), X[tr].std()
            A, B = ((X[tr] - mu) / sd)[:, None], ((X[te] - mu) / sd)[:, None]
            s_te = KNeighborsClassifier(K).fit(A, y[tr]).predict_proba(B)[:, 1]
            s_tr = nota_fora(A, y[tr], np.asarray(tr), h)
            out[h, i] = {"y": y[te], "d0": X[te] <= c0, "av": s_te >= CORTE - 1e-9, "nota": s_te, "data": idx[te].values,
                         "cob_tr": float((s_tr >= CORTE - 1e-9).mean()), "pred": s_te > 0.5}
    return out


def leituras(out):
    """As quatro leituras principais e as secundárias, com peso igual por divisão."""
    L = {}
    f = lambda a, m: a[m].mean() if m.any() else np.nan
    for h in HS:
        R = [out[h, i] for i in range(len(DIV)) if (h, i) in out]
        L[h, "so"] = np.nanmean([f(o["y"], o["av"]) - o["y"].mean() for o in R])
        L[h, "fora"] = np.nanmean([f(o["y"], o["av"] & ~o["d0"]) - f(o["y"], ~o["d0"]) for o in R])
        L[h, "contra_d0"] = np.nanmean([f(o["y"], o["av"]) - f(o["y"], o["d0"]) for o in R])
        L[h, "d0"] = np.nanmean([f(o["y"], o["d0"]) - o["y"].mean() for o in R])
        L[h, "cob"] = np.mean([o["av"].mean() for o in R])
        L[h, "acu"] = np.mean([(o["pred"] == o["y"]).mean() - o["y"].mean() for o in R])
    return L


if __name__ == "__main__":
    close = pickle.load(open(os.path.join(AQUI, "bvsp.pkl"), "rb"))
    pasta = os.path.join(AQUI, "knn90_blocos"); os.makedirs(pasta, exist_ok=True)
    S, t0 = [], time.time()
    for ini in range(0, N_SIM, 25):
        a = os.path.join(pasta, f"{ini}.pkl")
        if not os.path.exists(a):
            bl = [leituras(mede(sorteia_direcao(close, SEM + s))) for s in range(ini, min(ini + 25, N_SIM))]
            pickle.dump(bl, open(a + ".tmp", "wb")); os.replace(a + ".tmp", a)
            print("gravadas", min(ini + 25, N_SIM), f"{time.time() - t0:.0f}s", flush=True)
        S += pickle.load(open(a, "rb"))
    real = mede(close)
    pickle.dump({"S": S, "real": real, "L": leituras(real), "close": close}, open(os.path.join(AQUI, "knn90_out.pkl"), "wb"))
    print("FIM", f"{time.time() - t0:.0f}s")
