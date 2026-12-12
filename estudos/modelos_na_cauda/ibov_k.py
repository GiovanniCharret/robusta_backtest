"""O KNN do estudo do Ibovespa com outros k (02/12/2026). Mesmas sementes, mesmas réguas."""
import os, pickle, time
import ibov
from sklearn.neighbors import KNeighborsClassifier
KS = [5, 11, 21, 51, 101, 201]
ibov.MOD = {f"knn{k}": (lambda k=k: KNeighborsClassifier(k)) for k in KS}
close = pickle.load(open(os.path.join(ibov.AQUI, "bvsp.pkl"), "rb"))
pasta = os.path.join(ibov.AQUI, "ibov_k_blocos"); os.makedirs(pasta, exist_ok=True); S = []; t0 = time.time()
for ini in range(0, ibov.N_SIM, 25):
    a = os.path.join(pasta, f"{ini}.pkl")
    if not os.path.exists(a):
        bl = [ibov.leituras(ibov.mede(ibov.sorteia_direcao(close, ibov.SEM + s))) for s in range(ini, min(ini + 25, ibov.N_SIM))]
        pickle.dump(bl, open(a + ".tmp", "wb")); os.replace(a + ".tmp", a)
        print("gravadas", min(ini + 25, ibov.N_SIM), f"{time.time() - t0:.0f}s", flush=True)
    S += pickle.load(open(a, "rb"))
real = ibov.mede(close, True)
pickle.dump({"S": S, "real": real, "L": ibov.leituras(real), "close": close, "ks": KS}, open(os.path.join(ibov.AQUI, "ibov_k_out.pkl"), "wb"))
print("FIM", f"{time.time() - t0:.0f}s")
