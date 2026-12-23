"""2c (closed form, creative). Screening on fold 4.

F. Level-modulated FIR (LPV-FIR): ŷ = FIR_0 * x + e[n]·(FIR_1 * x), with e[n] the causal RMS log-level
   of the inputs over the last w ≤ L instants. The filter depends on the excitation regime.
G. Rank-1 Hammerstein by alternating least squares: a single static nonlinearity per input,
   g_c(x) = Σ_j a_cj φ_j(x), followed by ONE single FIR (same inference cost as Ridge + 18 functions).
"""
import sys
import numpy as np, torch, torch.nn.functional as F
from common import *

FOLD, L0 = 4, 256
Yidx = [1, 4, 7, 10, 13, 16]
x2 = torch.cat([torch.zeros(1, 18, dtype=torch.float64), (X ** 2).cumsum(0)])
def level(w, idx=None):
    n = torch.arange(NT); lo = (n + 1 - w).clamp(min=0)
    ms = (x2[n + 1] - x2[lo]) / w
    return torch.log((ms if idx is None else ms[:, idx]).mean(1) + 1e-3)
register_mod("lvl256", level(256)); register_mod("lvl64", level(64)); register_mod("lvl32", level(32))
register_mod("lvlY256", level(256, Yidx))
import common
common._MOD["lvl256sq"] = common._MOD["lvl256"] ** 2 - 1

per = lambda l2s, n=2: [[3.2e-3] + [l2] * (n - 1) for l2 in l2s]
NLs = [3.2e-2, 0.32, 3.2]
EXPS_F = [
    ("LPV x + x·lvl256", [("x", L0), ("x@lvl256", L0)], per(NLs)),
    ("LPV x + x·lvl64", [("x", L0), ("x@lvl64", L0)], per(NLs)),
    ("LPV x + x·lvlY256", [("x", L0), ("x@lvlY256", L0)], per(NLs)),
    ("LPV x + x·lvl256 (FIR mod. 64)", [("x", L0), ("x@lvl256", 64)], per(NLs)),
    ("LPV x + x·lvl256(128) + x·lvl256²(128)", [("x", L0), ("x@lvl256", 128), ("x@lvl256sq", 128)], per(NLs, 3)),
    ("LPV+Ham x + sat2(128) + x·lvl256(128)", [("x", L0), ("sat2", 128), ("x@lvl256", 128)], per(NLs, 3)),
]


def ridge_ref():
    return Linear([("x", L0)], dev=DEV).fold_multi(FOLD, [3.2e-3])[0][1].mean()


def run_F(_=None):
    """LPV-FIR in 5-fold CV (p ≤ 9500), reference: Ridge L=256 by fold."""
    ref = np.load(ROOT / "weights" / f"cv_Ridge_L{L0}.npy").mean(1)
    for name, blks, lams in EXPS_F:
        c = Timer(); m = Linear(blks, dev=DEV)
        if m.p > 9500: print(f"(omitted {name}: p={m.p})", flush=True); continue
        res = m.cv_multi(lams)
        for i, lam in enumerate(lams):
            mu, se, pf = summary_cv(res[i]); g = ref - pf
            print(f"{name:34s} lam_mod={lam[-1]:<7g} NMSE CV = {mu:6.2f} ± {se:.2f} | gain {g.mean():+.2f} ± {g.std(ddof=1)/5**.5:.2f}  by fold {g.round(2)}  p={m.p} ({c()}s)", flush=True)
            for v in range(5):
                register(family="closed", model=name, hp={"blocks": blks, "lam": lam}, L=m.Lmax, fold=v, nmse=pf[v],
                          nmse_ref=ref[v], gain=g[v], params=(m.p + 1) * 8, time_s=c(), per_output=res[i][v])
        del m, res


def ham_rank1(base, fold=FOLD, L=L0, iters=5, lam=3.2e-3, mu=1e-4, ref=None, verbose=True):
    """Returns (best NMSE (8,), coefficients a (18, J), history)."""
    Phi = [feat(b)[0] for b in base]; J = len(base)
    a = torch.zeros(18, J, dtype=torch.float64); a[:, 0] = 1
    tr = [v for v in range(5) if v != fold]; hist = []; best = None; c = Timer()
    for it in range(iters + 1):
        u = sum(a[:, j] * Phi[j] for j in range(J)); u = (u - u.mean(0)) / u.std(0)
        m = Linear([("x", L)], dev=DEV); m.sig = [u]
        (W, v), = m.fold_multi(fold, [lam]); hist.append(v.mean())
        if best is None or v.mean() < best[0].mean(): best = (v, a.clone(), it)
        if verbose: print(f"   Ham rank 1 {base} it {it}: NMSE = {v.mean():6.2f} dB" + (f"  gain {ref-v.mean():+.2f}" if ref else "") + f" ({c()}s)", flush=True)
        if it == iters: break
        (_, _, w), bias = m.conv_weights(W)[0][0], m.conv_weights(W)[1]
        wk = w.permute(1, 0, 2).reshape(144, 1, L).double()
        AtA = torch.zeros(18 * J, 18 * J, dtype=torch.float64); Aty = torch.zeros(18 * J, dtype=torch.float64); N = 0
        for t in tr:
            a0, b0 = BLOCKS[t]
            R = torch.stack([F.conv1d(Phi[j].T[None, :, a0:b0], wk, groups=18)[0].reshape(18, 8, -1) for j in range(J)])  # (J,18,8,T')
            A = R.permute(3, 2, 1, 0).reshape(-1, 18 * J)                      # rows (n, output), columns (c, j)
            y = (Y[a0 + L - 1:b0] - bias.double()).reshape(-1)
            AtA += A.T @ A; Aty += A.T @ y; N += A.shape[0]
        AtA.diagonal().add_(mu * N)
        a = torch.linalg.solve(AtA, Aty).reshape(18, J)
    return best, hist


if __name__ == "__main__":
    which = sys.argv[1:] or ["F", "G"]
    if "F" in which: run_F()
    if "G" in which:
        refs = np.load(ROOT / "weights" / f"cv_Ridge_L{L0}.npy").mean(1)
        for base in (["x", "sat2"], ["x", "tanh", "sat3"], ["x", "xax"]):
            for fold in (0, 4):
                c = Timer()
                (v, a, it), hist = ham_rank1(base, fold=fold, iters=3, mu=1e-2, ref=refs[fold])
                print(f"==> Ham rank 1 {base} fold {fold}: best {v.mean():.2f} dB at it {it} (gain {refs[fold]-v.mean():+.2f}), history {np.round(hist, 2)}", flush=True)
                register(family="closed", model=f"Ham rank 1 [{','.join(base)}]", hp={"basis": base, "it": it, "hist": [round(float(h), 3) for h in hist]},
                          L=L0, fold=fold, nmse=v.mean(), nmse_ref=refs[fold], gain=refs[fold] - v.mean(), params=(18 * L0 + 1) * 8 + 18 * len(base), time_s=c(), per_output=v)
    print("END")
