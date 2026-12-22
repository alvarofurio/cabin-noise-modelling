"""Boosting (sección 5.5): LightGBM como referencia no lineal sin redes, con la configuración fijada.

Características (60), todas causales y dentro de la memoria de 300 muestras:
  - 40 componentes principales de las 1416 características por bloques (ajustadas con el entrenamiento del fold),
  - las 8 predicciones de Ridge_nu,
  - nivel RMS de cada entrada en los últimos 300 instantes (12): indica el régimen.
Dos modos: 'res' (el objetivo es el residuo de Ridge_nu) y 'dir' (el objetivo es la salida).
En 'res', el Ridge que predice cada tramo de entrenamiento no lo ha visto (ajuste cruzado), para que el residuo de
entrenamiento se parezca al de validación. Parada temprana con un bloque interno, como en las redes.
"""
import os, warnings
import lightgbm as lgb
from nl_comun import *
warnings.filterwarnings("ignore")

HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=200, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=4)
N_INT, PASO = 3000, 2
x2 = torch.cat([torch.zeros(1, N_IN, dtype=torch.float64), (X ** 2).cumsum(0)])
rms = lambda n: ((x2[n + 1] - x2[n + 1 - L]) / L).sqrt().numpy()


def fold_boosting(fold):
    tr = [v for v in range(5) if v != fold]; t0 = time.time()
    g = suma_grams([gram_Z(v) for v in tr]); N = g[2]
    mu = g[0][:-1, -1] / N; C = g[0][:-1, :-1] / N - torch.outer(mu, mu); sd = C.diagonal().sqrt()
    ev, V = torch.linalg.eigh(C / torch.outer(sd, sd)); Pr = V[:, -40:] / ev[-40:].sqrt()
    def feats(filas, W):
        yl = predecir_lineal(Z, W, filas)
        return np.hstack([(((Z[filas] - mu) / sd) @ Pr).numpy(), yl, rms(torch.as_tensor(filas))]).astype(np.float32), yl
    W_va = ridge_nu(fold)[0]
    F_va, yl_va = feats(FILAS[fold], W_va)
    part = {v: feats(FILAS[v], ridge(*suma_grams([gram_Z(w) for w in tr if w != v]), LAM_NU)) for v in tr}   # Ridge cruzado
    ent = lambda u: np.concatenate([u[v][:-N_INT][::PASO] for v in tr]); inte = lambda u: np.concatenate([u[v][-N_INT:] for v in tr])
    F = {v: part[v][0] for v in tr}; YL = {v: part[v][1] for v in tr}; YT = {v: Y[FILAS[v]].numpy() for v in tr}
    res = {}
    for modo in ("res", "dir"):
        T = {v: YT[v] - YL[v] for v in tr} if modo == "res" else YT
        pred, arboles = np.zeros((len(FILAS[fold]), Q)), 0
        for j in range(Q):
            m = lgb.LGBMRegressor(**HP).fit(ent(F), ent(T)[:, j], eval_set=[(inte(F), inte(T)[:, j])], callbacks=[lgb.early_stopping(30, verbose=False)])
            pred[:, j] = m.predict(F_va); arboles += m.best_iteration_ or HP["n_estimators"]
        v = nmse_fold(fold, pred + (yl_va if modo == "res" else 0)); ref_v = ridge_nu(fold)[1].mean()
        par = arboles * (2 * HP["num_leaves"] - 1) + ((P + 1) * Q if modo == "res" else 0) + 40 * P
        ops = arboles * int(np.ceil(np.log2(HP["num_leaves"]))) + 40 * P + (P * Q if modo == "res" else 0)
        nombre = "LightGBM+lin" if modo == "res" else "LightGBM"
        registrar(familia="boosting", modelo=nombre, hp=dict(HP, modo=modo), fold=fold, nmse=v.mean(), nmse_ref=ref_v, ganancia=ref_v - v.mean(),
                  params=par, ops=ops, pasos=arboles, tiempo_s=round(time.time() - t0), por_salida=v)
        print(f"==> {nombre} f{fold}: {v.mean():.3f} dB (Ridge_nu {ref_v:.3f}, ganancia {ref_v - v.mean():+.3f}) | {arboles} árboles | {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    for fold in [int(f) for f in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]:
        fold_boosting(fold)
