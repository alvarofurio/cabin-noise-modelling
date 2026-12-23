"""Closed-form references: Ridge and basic Hammerstein, 5 folds, grid of λ.
Saves the weights of fold 4 (validates on T5) and of all folds for the residual networks."""
import sys
import numpy as np, torch
from common import *

LAMS = [1e-3, 3.2e-3, 1e-2, 3.2e-2]
CONFIGS = {
    "Ridge": [("x",)],
    "Ham[x,xax]": [("x", "xax")],
    "Ham[x,xax,x3]": [("x", "xax", "x3")],
}
Ls = [int(a) for a in sys.argv[1:]] or [128, 256, 400, 512]
(ROOT / "weights").mkdir(exist_ok=True)

for L in Ls:
    base = None
    for name, (fs,) in CONFIGS.items():
        if 18 * L * len(fs) > 14500: continue          # p too large for RAM
        c = Timer()
        m = Linear([(f, L) for f in fs], dev=DEV if len(fs) * 18 * L < 10000 else "cpu")
        res = m.cv_multi(LAMS)
        best = min(res, key=lambda i: res[i].mean())
        for i, lam in enumerate(LAMS):
            mu, se, pf = summary_cv(res[i])
            if name == "Ridge" and i == best: base = pf
            print(f"{name:14s} L={L:3d} lam={lam:<7g} NMSE CV = {mu:6.2f} ± {se:.2f}  folds {pf.round(2)}  ({c()}s)", flush=True)
            for v in range(5):
                register(family="reference", model=name, hp={"lam": lam, "feats": fs}, L=L, fold=v, nmse=pf[v],
                          nmse_ref=base[v] if base is not None else "", gain=(base[v] - pf[v]) if base is not None else "",
                          params=(m.p + 1) * 8, time_s=c(), per_output=res[i][v])
        np.save(ROOT / "weights" / f"cv_{name}_L{L}.npy", res[best])
        # weights by fold with the best λ (for the residual networks), only if the Grams fit in memory
        if m.p <= 9500:
            for v in range(5):
                torch.save({"blocks": m.blks, "W": m.fit_model(v, LAMS[best]), "lam": LAMS[best]},
                           ROOT / "weights" / f"{name}_L{L}_f{v}.pt")
        del m
print("END")
