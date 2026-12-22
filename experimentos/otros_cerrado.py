"""2c (forma cerrada): Hammerstein ampliado, memoria repartida, selección de entradas no lineales
y Volterra reducido. CV de 5 folds (un solo fold engaña: T5 es el tramo más tranquilo);
referencia: Ridge con la misma memoria lineal. Se limita p ≤ 9500 para que los 5 Gram quepan en RAM."""
import sys
import numpy as np, torch
from comun import *
import comun

EJE = {"X": [0, 3, 6, 9, 12, 15], "Y": [1, 4, 7, 10, 13, 16], "Z": [2, 5, 8, 11, 14, 17]}
SENSOR = {"PasR": [0, 1, 2], "PasF": [3, 4, 5], "DrvF": [6, 7, 8], "DrvR": [9, 10, 11], "Eng": [12, 13, 14], "Roof": [15, 16, 17]}
for k, idx in {**EJE, **SENSOR}.items():
    registrar_fun(f"xax_{k}", lambda z, idx=idx: (z * z.abs())[:, idx])
no_eng = [i for i in range(18) if i not in SENSOR["Eng"]]
registrar_fun("xax_noEng", lambda z: (z * z.abs())[:, no_eng])
# productos cruzados dentro de cada sensor triaxial (mismo retardo): xy, xz, yz
registrar_fun("cruz", lambda z: torch.cat([z[:, [s[0]]] * z[:, [s[1]]] for t in SENSOR.values() for s in ((t[0], t[1]), (t[0], t[2]), (t[1], t[2]))], 1))
# productos impares cruzados: x_a |x_b|
registrar_fun("cruz_imp", lambda z: torch.cat([z[:, [s[0]]] * z[:, [s[1]]].abs() for t in SENSOR.values() for s in ((t[0], t[1]), (t[1], t[0]), (t[0], t[2]), (t[2], t[0]), (t[1], t[2]), (t[2], t[1]))], 1))
# norma del sensor (módulo de la aceleración) y entrada modulada por ella
registrar_fun("xnorm", lambda z: torch.cat([z[:, t] * z[:, t].pow(2).sum(1, keepdim=True).sqrt() for t in SENSOR.values()], 1))

L0, LN = 256, 128
NL = [3.2e-3, 3.2e-2, 0.32, 3.2]                 # λ del bloque no lineal (la del lineal queda en 3.2e-3)
def per(n=2, l2s=NL): return [[3.2e-3] + [l2] * (n - 1) for l2 in l2s]

EXPS = {
    "A": [  # Hammerstein de 2 bloques con memoria completa (p = 9216): polinómicas frente a acotadas
        ("Ham x+xax", [("x", L0), ("xax", L0)], per()),
        ("Ham x+tanh", [("x", L0), ("tanh", L0)], per()),
        ("Ham x+sat2", [("x", L0), ("sat2", L0)], per()),
        ("Ham x+sat3", [("x", L0), ("sat3", L0)], per()),
        ("Ham x+x3", [("x", L0), ("x3", L0)], per()),
    ],
    "B": [  # memoria repartida (lineal 256 + no lineal 128) y 3 bloques
        ("Ham x+xax(128)", [("x", L0), ("xax", LN)], per()),
        ("Ham x+tanh(128)", [("x", L0), ("tanh", LN)], per()),
        ("Ham x+tanh(128)+sat3(128)", [("x", L0), ("tanh", LN), ("sat3", LN)], per(3)),
        ("Ham x+tanh(128)+abs(128)", [("x", L0), ("tanh", LN), ("abs", LN)], per(3)),
        ("Ham x+tanh(64)", [("x", L0), ("tanh", 64)], per()),
    ],
    "C": [  # ¿qué entradas llevan la no linealidad? (bloque x|x| solo en un eje o sensor)
        *[(f"Ham x+xax[{k}]", [("x", L0), (f"xax_{k}", L0)], per(2, [3.2e-2, 0.32])) for k in list(EJE) + list(SENSOR)],
    ],
    "D": [  # Volterra reducido y variantes
        ("Volt x+cruz(128)", [("x", L0), ("cruz", LN)], per()),
        ("Volt x+cruz_imp(64)", [("x", L0), ("cruz_imp", 64)], per()),
        ("Ham x+xnorm", [("x", L0), ("xnorm", L0)], per()),
    ],
}

for grupo in (sys.argv[1:] or list(EXPS)):
    for nombre, bloques, lams in EXPS[grupo]:
        c = Crono()
        m = Lineal(bloques, dev=DEV)
        assert m.p <= 9500, m.p
        Lr = bloques[0][1]
        ref = np.load(RAIZ / "pesos" / f"cv_Ridge_L{Lr}.npy").mean(1)            # NMSE del Ridge por fold
        res = m.cv_multi(lams)
        for i, lam in enumerate(lams):
            mu, ee, pf = resumen_cv(res[i]); g = ref - pf
            print(f"{nombre:28s} lam_nl={lam[-1]:<7g} NMSE CV = {mu:6.2f} ± {ee:.2f} | ganancia {g.mean():+.2f} ± {g.std(ddof=1)/5**.5:.2f}  por fold {g.round(2)}  p={m.p} ({c()}s)", flush=True)
            for v in range(5):
                registrar(familia="cerrado", modelo=nombre, hp={"bloques": bloques, "lam": lam}, L=m.Lmax, fold=v, nmse=pf[v],
                          nmse_ref=ref[v], ganancia=g[v], params=(m.p + 1) * 8, tiempo_s=c(), por_salida=res[i][v])
        del m, res
print("FIN")
