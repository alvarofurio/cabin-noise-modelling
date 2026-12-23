"""2c (closed form): extended Hammerstein, split memory, selection of nonlinear inputs
and reduced Volterra. 5-fold CV (a single fold is misleading: T5 is the calmest block),
reference: Ridge with the same linear memory. p ≤ 9500 is imposed so that the 5 Grams fit in RAM."""
import sys
import numpy as np, torch
from common import *
import common

AXIS = {"X": [0, 3, 6, 9, 12, 15], "Y": [1, 4, 7, 10, 13, 16], "Z": [2, 5, 8, 11, 14, 17]}
SENSOR = {"PasR": [0, 1, 2], "PasF": [3, 4, 5], "DrvF": [6, 7, 8], "DrvR": [9, 10, 11], "Eng": [12, 13, 14], "Roof": [15, 16, 17]}
for k, idx in {**AXIS, **SENSOR}.items():
    register_fun(f"xax_{k}", lambda z, idx=idx: (z * z.abs())[:, idx])
no_eng = [i for i in range(18) if i not in SENSOR["Eng"]]
register_fun("xax_noEng", lambda z: (z * z.abs())[:, no_eng])
# cross products within each triaxial sensor (same lag): xy, xz, yz
register_fun("cross", lambda z: torch.cat([z[:, [s[0]]] * z[:, [s[1]]] for t in SENSOR.values() for s in ((t[0], t[1]), (t[0], t[2]), (t[1], t[2]))], 1))
# odd cross products: x_a |x_b|
register_fun("cross_odd", lambda z: torch.cat([z[:, [s[0]]] * z[:, [s[1]]].abs() for t in SENSOR.values() for s in ((t[0], t[1]), (t[1], t[0]), (t[0], t[2]), (t[2], t[0]), (t[1], t[2]), (t[2], t[1]))], 1))
# sensor norm (magnitude of the acceleration) and input modulated by it
register_fun("xnorm", lambda z: torch.cat([z[:, t] * z[:, t].pow(2).sum(1, keepdim=True).sqrt() for t in SENSOR.values()], 1))

L0, LN = 256, 128
NL = [3.2e-3, 3.2e-2, 0.32, 3.2]                 # λ of the nonlinear block (that of the linear one stays at 3.2e-3)
def per(n=2, l2s=NL): return [[3.2e-3] + [l2] * (n - 1) for l2 in l2s]

EXPS = {
    "A": [  # 2-block Hammerstein with full memory (p = 9216): polynomial against bounded
        ("Ham x+xax", [("x", L0), ("xax", L0)], per()),
        ("Ham x+tanh", [("x", L0), ("tanh", L0)], per()),
        ("Ham x+sat2", [("x", L0), ("sat2", L0)], per()),
        ("Ham x+sat3", [("x", L0), ("sat3", L0)], per()),
        ("Ham x+x3", [("x", L0), ("x3", L0)], per()),
    ],
    "B": [  # split memory (linear 256 + nonlinear 128) and 3 blocks
        ("Ham x+xax(128)", [("x", L0), ("xax", LN)], per()),
        ("Ham x+tanh(128)", [("x", L0), ("tanh", LN)], per()),
        ("Ham x+tanh(128)+sat3(128)", [("x", L0), ("tanh", LN), ("sat3", LN)], per(3)),
        ("Ham x+tanh(128)+abs(128)", [("x", L0), ("tanh", LN), ("abs", LN)], per(3)),
        ("Ham x+tanh(64)", [("x", L0), ("tanh", 64)], per()),
    ],
    "C": [  # which inputs carry the nonlinearity? (block x|x| on a single axis or sensor)
        *[(f"Ham x+xax[{k}]", [("x", L0), (f"xax_{k}", L0)], per(2, [3.2e-2, 0.32])) for k in list(AXIS) + list(SENSOR)],
    ],
    "D": [  # Reduced Volterra and variants
        ("Volt x+cross(128)", [("x", L0), ("cross", LN)], per()),
        ("Volt x+cross_odd(64)", [("x", L0), ("cross_odd", 64)], per()),
        ("Ham x+xnorm", [("x", L0), ("xnorm", L0)], per()),
    ],
}

for group in (sys.argv[1:] or list(EXPS)):
    for name, blks, lams in EXPS[group]:
        c = Timer()
        m = Linear(blks, dev=DEV)
        assert m.p <= 9500, m.p
        Lr = blks[0][1]
        ref = np.load(ROOT / "weights" / f"cv_Ridge_L{Lr}.npy").mean(1)            # NMSE of Ridge by fold
        res = m.cv_multi(lams)
        for i, lam in enumerate(lams):
            mu, se, pf = summary_cv(res[i]); g = ref - pf
            print(f"{name:28s} lam_nl={lam[-1]:<7g} NMSE CV = {mu:6.2f} ± {se:.2f} | gain {g.mean():+.2f} ± {g.std(ddof=1)/5**.5:.2f}  by fold {g.round(2)}  p={m.p} ({c()}s)", flush=True)
            for v in range(5):
                register(family="closed", model=name, hp={"blocks": blks, "lam": lam}, L=m.Lmax, fold=v, nmse=pf[v],
                          nmse_ref=ref[v], gain=g[v], params=(m.p + 1) * 8, time_s=c(), per_output=res[i][v])
        del m, res
print("END")
