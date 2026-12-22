"""2a. Barrido del MLP de una capa oculta (cribado: fold 4, valida en T5).
Uso: python mlp.py [i0 i1]  -> ejecuta las configuraciones i0..i1-1 de la lista."""
import sys
from entrenar import *
from modelos import *

BASE = dict(D=16, L=256, act="relu", feats=("x",), drop_in=0.0, drop_h=0.0, fact=0,   # arquitectura
            ref="Ridge", lr=3e-4, wd=1e-4, bs=32, tw=512, pasos=3000)                   # entrenamiento
def cfg(**k): return {**BASE, **k}

CONFIGS = (
    # --- residual sobre Ridge: tamaño de la capa oculta
    [cfg(D=D) for D in (4, 8, 16, 32, 64, 128, 256)] +
    # --- plano (sin referencia): tamaño, con más pasos y lr mayor
    [cfg(D=D, ref=None, lr=1e-3, pasos=4000) for D in (8, 32, 128, 256)] +
    [cfg(D=32, ref=None, lr=3e-4, pasos=4000), cfg(D=32, ref=None, lr=1e-3, wd=1e-2, pasos=4000),
     cfg(D=32, ref=None, lr=1e-3, drop_in=0.2, pasos=4000), cfg(D=32, ref=None, lr=1e-3, drop_h=0.3, pasos=4000)] +
    # --- activación
    [cfg(act="tanh"), cfg(act="gelu"), cfg(D=32, ref=None, lr=1e-3, act="tanh", pasos=4000)] +
    # --- regularización (residual)
    [cfg(wd=0.0), cfg(wd=1e-2), cfg(wd=1e-1), cfg(drop_in=0.2), cfg(drop_h=0.3), cfg(D=64, drop_in=0.3, drop_h=0.3, wd=1e-2)] +
    # --- optimización: lr y lote (nº de ventanas × longitud)
    [cfg(lr=1e-4), cfg(lr=1e-3), cfg(bs=8, tw=4096), cfg(bs=128, tw=128), cfg(bs=256, tw=64), cfg(bs=128, tw=512, lr=1e-3)] +
    # --- primera capa factorizada (banco de FIR por canal + mezcla)
    [cfg(D=32, fact=2), cfg(D=32, fact=4), cfg(D=32, fact=2, ref=None, lr=1e-3, pasos=4000), cfg(D=64, fact=4, ref=None, lr=1e-3, pasos=4000)] +
    # --- front-end Hammerstein y residuo sobre el Hammerstein
    [cfg(ref="Ham[x,xax]"), cfg(D=32, ref="Ham[x,xax]", feats=("x", "xax")), cfg(D=32, feats=("x", "xax", "x3")),
     cfg(D=32, ref=None, feats=("x", "xax"), lr=1e-3, pasos=4000)] +
    # --- memoria
    [cfg(L=128), cfg(L=400), cfg(L=64, D=32, Lref=256), cfg(L=128, ref=None, D=64, lr=1e-3, pasos=4000)] +
    # --- residual con lr muy bajo y validación frecuente (el residual sobreajusta en <150 pasos con lr=3e-4)
    [cfg(D=8, lr=3e-5, ev=50, pasos=1500), cfg(D=8, lr=1e-5, ev=50, pasos=1500), cfg(D=8, lr=1e-4, wd=1e-1, drop_in=0.3, ev=50, pasos=1500)]
)

if __name__ == "__main__":
    i0, i1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(CONFIGS))
    for fold, (i, c) in [(f, ic) for ic in ([(k, CONFIGS[k]) for k in IDX] if IDX else list(enumerate(CONFIGS))[i0:i1]) for f in FOLDS]:
        arq = {k: c[k] for k in ("D", "L", "act", "feats", "drop_in", "drop_h", "fact")}
        red = MLP(**arq, cero=c["ref"] is not None)
        # una red con memoria menor que la referencia se combina con la referencia de memoria c["L"]
        Lref = c.get("Lref", c["L"])
        model = con_ref(red, c["ref"], Lref, fold) if c["ref"] else red
        nombre = f"MLP#{i} " + ("res:" + c["ref"] if c["ref"] else "plano") + f" D={c['D']} L={c['L']}"
        try:
            entrenar(model, fold=fold, familia="MLP", modelo=nombre, hp=c, lr=c["lr"], wd=c["wd"], bs=c["bs"], tw=c["tw"], pasos=c["pasos"],
                     eval_cada=c.get("ev", 150), paciencia=8, nmse_ref=ref_nmse("Ridge", Lref, fold))
        except Exception as e:
            print(f"!! {nombre}: {type(e).__name__}: {e}", flush=True)
    print("FIN")
