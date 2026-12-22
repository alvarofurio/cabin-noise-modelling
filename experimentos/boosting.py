"""1a. Boosting y árboles (cribado: fold 4, valida en T5; CPU).

Los árboles no manejan 4608 retardos crudos, así que se usan representaciones compactas:
  lags : 18 entradas × 17 retardos espaciados (0..255)                         -> 306 columnas
  contr: contribución filtrada de cada entrada a cada salida según el Ridge     -> 144 columnas
  env  : envolvente RMS causal de cada entrada en ventanas de 32, 96 y 256      ->  54 columnas
Modo residual: el objetivo es y - ŷ_Ridge, con ŷ_Ridge *cruzado* en entrenamiento (el Ridge que
predice cada tramo de entrenamiento no lo ha visto), para que el residuo de train se parezca al de validación.
"""
import os, sys, warnings
import numpy as np, torch, torch.nn.functional as F
from comun import *
warnings.filterwarnings("ignore")

FOLD, L, PASO = int(os.environ.get("FOLD", "4")), 256, 2
LAGS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 255]
c = Crono()

# ---------- Ridge cruzado y contribuciones por entrada ----------
m = Lineal([("x", L)], dev=DEV)
G = {v: m.gram_tramo(v) for v in range(5)}
def ridge_sin(excl):
    Gs = sum(G[v][0] for v in range(5) if v not in excl); rs = sum(G[v][1] for v in range(5) if v not in excl)
    return m._resolver(Gs, rs, sum(G[v][2] for v in range(5) if v not in excl), 3.2e-3)

Xf = X.float().T[None]                      # (1, 18, N)
def contribuciones(W, v):
    a, b = TRAMOS[v]
    (_, _, w), bias = m.pesos_conv(W)[0][0], m.pesos_conv(W)[1]
    wk = w.permute(1, 0, 2).reshape(18 * 8, 1, L)                    # (entrada, salida) -> canal
    cc = F.conv1d(Xf[..., a:b], wk, groups=18)[0].T.numpy()          # (filas, 144): filas a+L-1..b
    yl = cc.reshape(-1, 18, 8).sum(1) + bias.numpy()
    return cc, yl

def lags(v):
    a, b = TRAMOS[v]; n = np.arange(a + L - 1, b)
    return np.hstack([X.numpy()[n - l] for l in LAGS]).astype(np.float32)

x2 = torch.cat([torch.zeros(1, 18, dtype=torch.float64), (X ** 2).cumsum(0)])
def env(v):
    a, b = TRAMOS[v]; n = torch.arange(a + L - 1, b)
    return np.hstack([((x2[n + 1] - x2[n + 1 - w]) / w).sqrt().numpy() for w in (32, 96, 256)]).astype(np.float32)

tr = [v for v in range(5) if v != FOLD]
feats = {"tr": {}, "va": {}}; res = {}; lin = {}
cc, yl = contribuciones(ridge_sin({FOLD}), FOLD)
feats["va"] = {"contr": cc, "lags": lags(FOLD), "env": env(FOLD)}; lin["va"] = yl
a, b = TRAMOS[FOLD]; yva = Y.numpy()[a + L - 1:b]
partes = [contribuciones(ridge_sin({FOLD, v}), v) for v in tr]
feats["tr"] = {"contr": np.vstack([p[0] for p in partes]), "lags": np.vstack([lags(v) for v in tr]), "env": np.vstack([env(v) for v in tr])}
lin["tr"] = np.vstack([p[1] for p in partes])
ytr = np.vstack([Y.numpy()[TRAMOS[v][0] + L - 1:TRAMOS[v][1]] for v in tr])
base = nmse_tramo(FOLD, lin["va"], L).mean()
print(f"Ridge (base) en T{FOLD+1}: {base:.2f} dB | Ridge cruzado en train: {10*np.log10(((ytr-lin['tr'])**2).sum()/ (ytr**2).sum()):.2f} dB ({c()}s)", flush=True)

def XY(conj, modo):
    Xtr = np.hstack([feats["tr"][k] for k in conj])[::PASO]; Xva = np.hstack([feats["va"][k] for k in conj])
    Ttr = (ytr - lin["tr"] if modo == "res" else ytr)[::PASO]; Tva = yva - lin["va"] if modo == "res" else yva
    return Xtr.astype(np.float32), Ttr, Xva.astype(np.float32), Tva

def informe(nombre, hp, pred, modo, extra=""):
    v = nmse_tramo(FOLD, pred + (lin["va"] if modo == "res" else 0), L)
    print(f"{nombre:44s} NMSE = {v.mean():6.2f} dB  ganancia vs Ridge {base - v.mean():+.2f}  {extra} ({c()}s)", flush=True)
    registrar(familia="boosting", modelo=nombre, hp=hp, L=L, fold=FOLD, nmse=v.mean(), nmse_ref=base, ganancia=base - v.mean(), tiempo_s=c(), por_salida=v)

def lgbm(conj, modo, **kw):
    import lightgbm as lgb
    hp = dict(n_estimators=600, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.5, reg_lambda=5.0, verbose=-1, n_jobs=4); hp.update(kw)
    Xtr, Ttr, Xva, Tva = XY(conj, modo); P = np.zeros_like(Tva); its = []
    for k in range(8):
        g = lgb.LGBMRegressor(**hp).fit(Xtr, Ttr[:, k], eval_set=[(Xva, Tva[:, k])], callbacks=[lgb.early_stopping(30, verbose=False)])
        P[:, k] = g.predict(Xva); its.append(g.best_iteration_)
    informe(f"LightGBM {modo} [{'+'.join(conj)}] {kw or ''}", {"conj": conj, "modo": modo, **kw}, P, modo, f"árboles {its}")

def xgb(conj, modo, **kw):
    import xgboost as xg
    hp = dict(n_estimators=600, learning_rate=0.05, max_depth=6, min_child_weight=50, subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0,
              tree_method="hist", device=DEV, early_stopping_rounds=30); hp.update(kw)
    Xtr, Ttr, Xva, Tva = XY(conj, modo); P = np.zeros_like(Tva); its = []
    for k in range(8):
        g = xg.XGBRegressor(**hp).fit(Xtr, Ttr[:, k], eval_set=[(Xva, Tva[:, k])], verbose=False)
        P[:, k] = g.predict(Xva); its.append(g.best_iteration)
    informe(f"XGBoost {modo} [{'+'.join(conj)}] {kw or ''}", {"conj": conj, "modo": modo, **kw}, P, modo, f"árboles {its}")

def catb(conj, modo, **kw):
    from catboost import CatBoostRegressor
    hp = dict(iterations=600, learning_rate=0.05, depth=6, loss_function="MultiRMSE", verbose=0, early_stopping_rounds=30, thread_count=4); hp.update(kw)
    Xtr, Ttr, Xva, Tva = XY(conj, modo)
    g = CatBoostRegressor(**hp).fit(Xtr, Ttr, eval_set=(Xva, Tva))
    informe(f"CatBoost MultiRMSE {modo} [{'+'.join(conj)}] {kw or ''}", {"conj": conj, "modo": modo, **kw}, g.predict(Xva), modo, f"iter {g.best_iteration_}")

def bosque(conj, modo, tipo="ET", **kw):
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    hp = dict(n_estimators=200, min_samples_leaf=20, max_features=0.33, n_jobs=4, random_state=0); hp.update(kw)
    Xtr, Ttr, Xva, Tva = XY(conj, modo)
    g = (ExtraTreesRegressor if tipo == "ET" else RandomForestRegressor)(**hp).fit(Xtr[::2], Ttr[::2])
    informe(f"{'ExtraTrees' if tipo == 'ET' else 'RandomForest'} {modo} [{'+'.join(conj)}]", {"conj": conj, "modo": modo, **kw}, g.predict(Xva), modo)

EXPS = [
    (lgbm, (["lags"], "dir"), {}),
    (lgbm, (["lags", "env"], "dir"), {"num_leaves": 127}),
    (lgbm, (["contr"], "dir"), {}),
    (lgbm, (["contr"], "res"), {}),
    (lgbm, (["lags"], "res"), {}),
    (lgbm, (["contr", "env"], "res"), {}),
    (lgbm, (["contr", "lags", "env"], "res"), {}),
    (lgbm, (["contr", "env"], "res"), {"num_leaves": 7, "learning_rate": 0.02}),
    (lgbm, (["contr", "env"], "res"), {"num_leaves": 127, "min_child_samples": 300}),
    (lgbm, (["lags"], "res"), {"linear_tree": True, "num_leaves": 7, "linear_lambda": 10.0}),
    (lgbm, (["contr"], "res"), {"linear_tree": True, "num_leaves": 7, "linear_lambda": 10.0}),
    (lgbm, (["contr", "env"], "res"), {"boosting_type": "dart", "n_estimators": 200}),
    (xgb, (["contr", "lags", "env"], "res"), {}),
    (xgb, (["contr", "env"], "res"), {"max_depth": 3, "learning_rate": 0.02}),
    (catb, (["contr"], "res"), {}),
    (catb, (["contr", "env"], "res"), {"depth": 8}),
    (catb, (["lags"], "dir"), {}),
    (bosque, (["contr", "env"], "res"), {}),
    (bosque, (["contr", "env"], "res", "RF"), {}),
]
i0, i1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(EXPS))
for f, args, kw in EXPS[i0:i1]:
    try: f(*args, **kw)
    except Exception as e: print(f"!! {f.__name__} {args} {kw}: {type(e).__name__}: {e}", flush=True)
print("FIN")
