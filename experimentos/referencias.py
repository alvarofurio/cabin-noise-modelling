"""Referencias en forma cerrada: Ridge y Hammerstein básico, 5 folds, rejilla de λ.
Guarda los pesos del fold 4 (valida en T5) y de todos los folds para las redes residuales."""
import sys
import numpy as np, torch
from comun import *

LAMS = [1e-3, 3.2e-3, 1e-2, 3.2e-2]
CONFIGS = {
    "Ridge": [("x",)],
    "Ham[x,xax]": [("x", "xax")],
    "Ham[x,xax,x3]": [("x", "xax", "x3")],
}
Ls = [int(a) for a in sys.argv[1:]] or [128, 256, 400, 512]
(RAIZ / "pesos").mkdir(exist_ok=True)

for L in Ls:
    base = None
    for nombre, (fs,) in CONFIGS.items():
        if 18 * L * len(fs) > 14500: continue          # p demasiado grande para la RAM
        c = Crono()
        m = Lineal([(f, L) for f in fs], dev=DEV if len(fs) * 18 * L < 10000 else "cpu")
        res = m.cv_multi(LAMS)
        mejor = min(res, key=lambda i: res[i].mean())
        for i, lam in enumerate(LAMS):
            mu, ee, pf = resumen_cv(res[i])
            if nombre == "Ridge" and i == mejor: base = pf
            print(f"{nombre:14s} L={L:3d} lam={lam:<7g} NMSE CV = {mu:6.2f} ± {ee:.2f}  folds {pf.round(2)}  ({c()}s)", flush=True)
            for v in range(5):
                registrar(familia="referencia", modelo=nombre, hp={"lam": lam, "feats": fs}, L=L, fold=v, nmse=pf[v],
                          nmse_ref=base[v] if base is not None else "", ganancia=(base[v] - pf[v]) if base is not None else "",
                          params=(m.p + 1) * 8, tiempo_s=c(), por_salida=res[i][v])
        np.save(RAIZ / "pesos" / f"cv_{nombre}_L{L}.npy", res[mejor])
        # pesos por fold con la mejor λ (para las redes residuales), solo si caben los Gram en memoria
        if m.p <= 9500:
            for v in range(5):
                torch.save({"bloques": m.bloques, "W": m.ajustar(v, LAMS[mejor]), "lam": LAMS[mejor]},
                           RAIZ / "pesos" / f"{nombre}_L{L}_f{v}.pt")
        del m
print("FIN")
