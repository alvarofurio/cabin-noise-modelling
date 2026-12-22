"""2c (forma cerrada, creativos). Cribado en el fold 4.

F. FIR modulado por el nivel (LPV-FIR): ŷ = FIR_0 * x + e[n]·(FIR_1 * x), con e[n] el log-nivel RMS causal
   de las entradas en los últimos w ≤ L instantes. El filtro depende del régimen de excitación.
G. Hammerstein de rango 1 por mínimos cuadrados alternados: una única no linealidad estática por entrada,
   g_c(x) = Σ_j a_cj φ_j(x), seguida de UN solo FIR (mismo coste de inferencia que el Ridge + 18 funciones).
"""
import sys
import numpy as np, torch, torch.nn.functional as F
from comun import *

FOLD, L0 = 4, 256
Yidx = [1, 4, 7, 10, 13, 16]
x2 = torch.cat([torch.zeros(1, 18, dtype=torch.float64), (X ** 2).cumsum(0)])
def nivel(w, idx=None):
    n = torch.arange(NT); lo = (n + 1 - w).clamp(min=0)
    ms = (x2[n + 1] - x2[lo]) / w
    return torch.log((ms if idx is None else ms[:, idx]).mean(1) + 1e-3)
registrar_mod("lvl256", nivel(256)); registrar_mod("lvl64", nivel(64)); registrar_mod("lvl32", nivel(32))
registrar_mod("lvlY256", nivel(256, Yidx))
import comun
comun._MOD["lvl256sq"] = comun._MOD["lvl256"] ** 2 - 1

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
    return Lineal([("x", L0)], dev=DEV).fold_multi(FOLD, [3.2e-3])[0][1].mean()


def correr_F(_=None):
    """LPV-FIR en CV de 5 folds (p ≤ 9500), referencia: Ridge L=256 por fold."""
    ref = np.load(RAIZ / "pesos" / f"cv_Ridge_L{L0}.npy").mean(1)
    for nombre, bloques, lams in EXPS_F:
        c = Crono(); m = Lineal(bloques, dev=DEV)
        if m.p > 9500: print(f"(omitido {nombre}: p={m.p})", flush=True); continue
        res = m.cv_multi(lams)
        for i, lam in enumerate(lams):
            mu, ee, pf = resumen_cv(res[i]); g = ref - pf
            print(f"{nombre:34s} lam_mod={lam[-1]:<7g} NMSE CV = {mu:6.2f} ± {ee:.2f} | ganancia {g.mean():+.2f} ± {g.std(ddof=1)/5**.5:.2f}  por fold {g.round(2)}  p={m.p} ({c()}s)", flush=True)
            for v in range(5):
                registrar(familia="cerrado", modelo=nombre, hp={"bloques": bloques, "lam": lam}, L=m.Lmax, fold=v, nmse=pf[v],
                          nmse_ref=ref[v], ganancia=g[v], params=(m.p + 1) * 8, tiempo_s=c(), por_salida=res[i][v])
        del m, res


def ham_rango1(base, fold=FOLD, L=L0, iters=5, lam=3.2e-3, mu=1e-4, ref=None, verbose=True):
    """Devuelve (mejor NMSE (8,), coeficientes a (18, J), historial)."""
    Phi = [feat(b)[0] for b in base]; J = len(base)
    a = torch.zeros(18, J, dtype=torch.float64); a[:, 0] = 1
    tr = [v for v in range(5) if v != fold]; hist = []; mejor = None; c = Crono()
    for it in range(iters + 1):
        u = sum(a[:, j] * Phi[j] for j in range(J)); u = (u - u.mean(0)) / u.std(0)
        m = Lineal([("x", L)], dev=DEV); m.sig = [u]
        (W, v), = m.fold_multi(fold, [lam]); hist.append(v.mean())
        if mejor is None or v.mean() < mejor[0].mean(): mejor = (v, a.clone(), it)
        if verbose: print(f"   Ham rango 1 {base} it {it}: NMSE = {v.mean():6.2f} dB" + (f"  ganancia {ref-v.mean():+.2f}" if ref else "") + f" ({c()}s)", flush=True)
        if it == iters: break
        (_, _, w), bias = m.pesos_conv(W)[0][0], m.pesos_conv(W)[1]
        wk = w.permute(1, 0, 2).reshape(144, 1, L).double()
        AtA = torch.zeros(18 * J, 18 * J, dtype=torch.float64); Aty = torch.zeros(18 * J, dtype=torch.float64); N = 0
        for t in tr:
            a0, b0 = TRAMOS[t]
            R = torch.stack([F.conv1d(Phi[j].T[None, :, a0:b0], wk, groups=18)[0].reshape(18, 8, -1) for j in range(J)])  # (J,18,8,T')
            A = R.permute(3, 2, 1, 0).reshape(-1, 18 * J)                      # filas (n, salida), columnas (c, j)
            y = (Y[a0 + L - 1:b0] - bias.double()).reshape(-1)
            AtA += A.T @ A; Aty += A.T @ y; N += A.shape[0]
        AtA.diagonal().add_(mu * N)
        a = torch.linalg.solve(AtA, Aty).reshape(18, J)
    return mejor, hist


if __name__ == "__main__":
    que = sys.argv[1:] or ["F", "G"]
    if "F" in que: correr_F()
    if "G" in que:
        refs = np.load(RAIZ / "pesos" / f"cv_Ridge_L{L0}.npy").mean(1)
        for base in (["x", "sat2"], ["x", "tanh", "sat3"], ["x", "xax"]):
            for fold in (0, 4):
                c = Crono()
                (v, a, it), hist = ham_rango1(base, fold=fold, iters=3, mu=1e-2, ref=refs[fold])
                print(f"==> Ham rango 1 {base} fold {fold}: mejor {v.mean():.2f} dB en it {it} (ganancia {refs[fold]-v.mean():+.2f}); historial {np.round(hist, 2)}", flush=True)
                registrar(familia="cerrado", modelo=f"Ham rango 1 [{','.join(base)}]", hp={"base": base, "it": it, "hist": [round(float(h), 3) for h in hist]},
                          L=L0, fold=fold, nmse=v.mean(), nmse_ref=refs[fold], ganancia=refs[fold] - v.mean(), params=(18 * L0 + 1) * 8 + 18 * len(base), tiempo_s=c(), por_salida=v)
    print("FIN")
