"""Boosting (section 5.5): LightGBM as a nonlinear reference without networks, with the fixed configuration.

Features (60), all causal and within the memory of 300 samples:
  - 40 principal components of the 1416 binned features (fitted on the training set of the fold),
  - the 8 predictions of Ridge_nu,
  - RMS level of each input over the last 300 instants (12): indicates the regime.
Two modes: 'res' (the target is the residual of Ridge_nu) and 'dir' (the target is the output).
In 'res', the Ridge that predicts each training block has not seen it (cross-fitting), so that the training
residual resembles the validation one. Early stopping with an inner block, as in the networks.
"""
import os, warnings
import lightgbm as lgb
from nl_common import *
warnings.filterwarnings("ignore")

HP = dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=200, subsample=0.8, subsample_freq=1,
          colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=4)
N_INT, STEP = 3000, 2
x2 = torch.cat([torch.zeros(1, N_IN, dtype=torch.float64), (X ** 2).cumsum(0)])
rms = lambda n: ((x2[n + 1] - x2[n + 1 - L]) / L).sqrt().numpy()


def fold_boosting(fold):
    tr = [v for v in range(5) if v != fold]; t0 = time.time()
    g = sum_grams([gram_Z(v) for v in tr]); N = g[2]
    mu = g[0][:-1, -1] / N; C = g[0][:-1, :-1] / N - torch.outer(mu, mu); sd = C.diagonal().sqrt()
    ev, V = torch.linalg.eigh(C / torch.outer(sd, sd)); Pr = V[:, -40:] / ev[-40:].sqrt()
    def feats(rows, W):
        yl = predict_linear(Z, W, rows)
        return np.hstack([(((Z[rows] - mu) / sd) @ Pr).numpy(), yl, rms(torch.as_tensor(rows))]).astype(np.float32), yl
    W_va = ridge_nu(fold)[0]
    F_va, yl_va = feats(ROWS[fold], W_va)
    part = {v: feats(ROWS[v], ridge(*sum_grams([gram_Z(w) for w in tr if w != v]), LAM_NU)) for v in tr}   # Cross-fitted Ridge
    inps = lambda u: np.concatenate([u[v][:-N_INT][::STEP] for v in tr]); inner_set = lambda u: np.concatenate([u[v][-N_INT:] for v in tr])
    F = {v: part[v][0] for v in tr}; YL = {v: part[v][1] for v in tr}; YT = {v: Y[ROWS[v]].numpy() for v in tr}
    res = {}
    for mode in ("res", "dir"):
        T = {v: YT[v] - YL[v] for v in tr} if mode == "res" else YT
        pred, trees = np.zeros((len(ROWS[fold]), Q)), 0
        for j in range(Q):
            m = lgb.LGBMRegressor(**HP).fit(inps(F), inps(T)[:, j], eval_set=[(inner_set(F), inner_set(T)[:, j])], callbacks=[lgb.early_stopping(30, verbose=False)])
            pred[:, j] = m.predict(F_va); trees += m.best_iteration_ or HP["n_estimators"]
        v = nmse_fold(fold, pred + (yl_va if mode == "res" else 0)); ref_v = ridge_nu(fold)[1].mean()
        par = trees * (2 * HP["num_leaves"] - 1) + ((P + 1) * Q if mode == "res" else 0) + 40 * P
        ops = trees * int(np.ceil(np.log2(HP["num_leaves"]))) + 40 * P + (P * Q if mode == "res" else 0)
        name = "LightGBM+lin" if mode == "res" else "LightGBM"
        register(family="boosting", model=name, hp=dict(HP, mode=mode), fold=fold, nmse=v.mean(), nmse_ref=ref_v, gain=ref_v - v.mean(),
                  params=par, ops=ops, steps=trees, time_s=round(time.time() - t0), per_output=v)
        print(f"==> {name} f{fold}: {v.mean():.3f} dB (Ridge_nu {ref_v:.3f}, gain {ref_v - v.mean():+.3f}) | {trees} trees | {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    for fold in [int(f) for f in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]:
        fold_boosting(fold)
