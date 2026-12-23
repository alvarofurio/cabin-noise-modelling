"""1a. Boosting and trees (screening: fold 4, validates on T5, CPU).

Trees cannot handle 4608 raw lags, so compact representations are used:
  lags : 18 inputs × 17 spaced lags (0..255)                                    -> 306 columns
  contr: filtered contribution of each input to each output according to Ridge  -> 144 columns
  env  : causal RMS envelope of each input in windows of 32, 96 and 256         ->  54 columns
Residual mode: the target is y - ŷ_Ridge, with *cross-fitted* ŷ_Ridge in training (the Ridge that
predicts each training block has not seen it), so that the training residual resembles the validation one.
"""
import os, sys, warnings
import numpy as np, torch, torch.nn.functional as F
from common import *
warnings.filterwarnings("ignore")

FOLD, L, STEP = int(os.environ.get("FOLD", "4")), 256, 2
LAGS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 255]
c = Timer()

# ---------- Cross-fitted Ridge and contributions by input ----------
m = Linear([("x", L)], dev=DEV)
G = {v: m.gram_block(v) for v in range(5)}
def ridge_without(excl):
    Gs = sum(G[v][0] for v in range(5) if v not in excl); rs = sum(G[v][1] for v in range(5) if v not in excl)
    return m._solve(Gs, rs, sum(G[v][2] for v in range(5) if v not in excl), 3.2e-3)

Xf = X.float().T[None]                      # (1, 18, N)
def contributions(W, v):
    a, b = BLOCKS[v]
    (_, _, w), bias = m.conv_weights(W)[0][0], m.conv_weights(W)[1]
    wk = w.permute(1, 0, 2).reshape(18 * 8, 1, L)                    # (input, output) -> channel
    cc = F.conv1d(Xf[..., a:b], wk, groups=18)[0].T.numpy()          # (rows, 144): rows a+L-1..b
    yl = cc.reshape(-1, 18, 8).sum(1) + bias.numpy()
    return cc, yl

def lags(v):
    a, b = BLOCKS[v]; n = np.arange(a + L - 1, b)
    return np.hstack([X.numpy()[n - l] for l in LAGS]).astype(np.float32)

x2 = torch.cat([torch.zeros(1, 18, dtype=torch.float64), (X ** 2).cumsum(0)])
def env(v):
    a, b = BLOCKS[v]; n = torch.arange(a + L - 1, b)
    return np.hstack([((x2[n + 1] - x2[n + 1 - w]) / w).sqrt().numpy() for w in (32, 96, 256)]).astype(np.float32)

tr = [v for v in range(5) if v != FOLD]
feats = {"tr": {}, "va": {}}; res = {}; lin = {}
cc, yl = contributions(ridge_without({FOLD}), FOLD)
feats["va"] = {"contr": cc, "lags": lags(FOLD), "env": env(FOLD)}; lin["va"] = yl
a, b = BLOCKS[FOLD]; yva = Y.numpy()[a + L - 1:b]
parts = [contributions(ridge_without({FOLD, v}), v) for v in tr]
feats["tr"] = {"contr": np.vstack([p[0] for p in parts]), "lags": np.vstack([lags(v) for v in tr]), "env": np.vstack([env(v) for v in tr])}
lin["tr"] = np.vstack([p[1] for p in parts])
ytr = np.vstack([Y.numpy()[BLOCKS[v][0] + L - 1:BLOCKS[v][1]] for v in tr])
base = nmse_block(FOLD, lin["va"], L).mean()
print(f"Ridge (base) on T{FOLD+1}: {base:.2f} dB | cross-fitted Ridge in training: {10*np.log10(((ytr-lin['tr'])**2).sum()/ (ytr**2).sum()):.2f} dB ({c()}s)", flush=True)

def XY(feat_sets, mode):
    Xtr = np.hstack([feats["tr"][k] for k in feat_sets])[::STEP]; Xva = np.hstack([feats["va"][k] for k in feat_sets])
    Ttr = (ytr - lin["tr"] if mode == "res" else ytr)[::STEP]; Tva = yva - lin["va"] if mode == "res" else yva
    return Xtr.astype(np.float32), Ttr, Xva.astype(np.float32), Tva

def report(name, hp, pred, mode, extra=""):
    v = nmse_block(FOLD, pred + (lin["va"] if mode == "res" else 0), L)
    print(f"{name:44s} NMSE = {v.mean():6.2f} dB  gain vs Ridge {base - v.mean():+.2f}  {extra} ({c()}s)", flush=True)
    register(family="boosting", model=name, hp=hp, L=L, fold=FOLD, nmse=v.mean(), nmse_ref=base, gain=base - v.mean(), time_s=c(), per_output=v)

def lgbm(feat_sets, mode, **kw):
    import lightgbm as lgb
    hp = dict(n_estimators=600, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.5, reg_lambda=5.0, verbose=-1, n_jobs=4); hp.update(kw)
    Xtr, Ttr, Xva, Tva = XY(feat_sets, mode); P = np.zeros_like(Tva); its = []
    for k in range(8):
        g = lgb.LGBMRegressor(**hp).fit(Xtr, Ttr[:, k], eval_set=[(Xva, Tva[:, k])], callbacks=[lgb.early_stopping(30, verbose=False)])
        P[:, k] = g.predict(Xva); its.append(g.best_iteration_)
    report(f"LightGBM {mode} [{'+'.join(feat_sets)}] {kw or ''}", {"set": feat_sets, "mode": mode, **kw}, P, mode, f"trees {its}")

def xgb(feat_sets, mode, **kw):
    import xgboost as xg
    hp = dict(n_estimators=600, learning_rate=0.05, max_depth=6, min_child_weight=50, subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0,
              tree_method="hist", device=DEV, early_stopping_rounds=30); hp.update(kw)
    Xtr, Ttr, Xva, Tva = XY(feat_sets, mode); P = np.zeros_like(Tva); its = []
    for k in range(8):
        g = xg.XGBRegressor(**hp).fit(Xtr, Ttr[:, k], eval_set=[(Xva, Tva[:, k])], verbose=False)
        P[:, k] = g.predict(Xva); its.append(g.best_iteration)
    report(f"XGBoost {mode} [{'+'.join(feat_sets)}] {kw or ''}", {"set": feat_sets, "mode": mode, **kw}, P, mode, f"trees {its}")

def catb(feat_sets, mode, **kw):
    from catboost import CatBoostRegressor
    hp = dict(iterations=600, learning_rate=0.05, depth=6, loss_function="MultiRMSE", verbose=0, early_stopping_rounds=30, thread_count=4); hp.update(kw)
    Xtr, Ttr, Xva, Tva = XY(feat_sets, mode)
    g = CatBoostRegressor(**hp).fit(Xtr, Ttr, eval_set=(Xva, Tva))
    report(f"CatBoost MultiRMSE {mode} [{'+'.join(feat_sets)}] {kw or ''}", {"set": feat_sets, "mode": mode, **kw}, g.predict(Xva), mode, f"iter {g.best_iteration_}")

def forest(feat_sets, mode, kind="ET", **kw):
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    hp = dict(n_estimators=200, min_samples_leaf=20, max_features=0.33, n_jobs=4, random_state=0); hp.update(kw)
    Xtr, Ttr, Xva, Tva = XY(feat_sets, mode)
    g = (ExtraTreesRegressor if kind == "ET" else RandomForestRegressor)(**hp).fit(Xtr[::2], Ttr[::2])
    report(f"{'ExtraTrees' if kind == 'ET' else 'RandomForest'} {mode} [{'+'.join(feat_sets)}]", {"set": feat_sets, "mode": mode, **kw}, g.predict(Xva), mode)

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
    (forest, (["contr", "env"], "res"), {}),
    (forest, (["contr", "env"], "res", "RF"), {}),
]
i0, i1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(EXPS))
for f, args, kw in EXPS[i0:i1]:
    try: f(*args, **kw)
    except Exception as e: print(f"!! {f.__name__} {args} {kw}: {type(e).__name__}: {e}", flush=True)
print("END")
