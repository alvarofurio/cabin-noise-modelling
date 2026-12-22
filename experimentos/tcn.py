"""2b. Barrido de la TCN (cribado: fold 4, valida en T5).
Uso: python tcn.py [i0 i1]"""
import sys
from entrenar import *
from modelos import *

P2 = lambda n: tuple(2 ** j for j in range(n))
BASE = dict(C=32, K=2, dil=P2(8), act="gelu", feats=("x",), drop=0.0, doble=False,
            ref=None, lr=2e-3, wd=1e-4, bs=32, tw=512, pasos=5000)
def cfg(**k): return {**BASE, **k}
RES = dict(ref="Ridge", lr=3e-4, pasos=3000)

CONFIGS = (
    # --- plana, bien entrenada: anchura
    [cfg(C=C) for C in (16, 32, 64)] + [cfg(C=96, pasos=6000)] +
    # --- núcleo y dilataciones (campo receptivo ~256)
    [cfg(K=3, dil=(1, 2, 4, 8, 16, 32, 64)), cfg(K=5, dil=(1, 2, 4, 8, 16, 32)), cfg(K=2, dil=P2(7) * 2),
     cfg(K=3, dil=(1, 3, 9, 27, 81)), cfg(K=9, dil=(1, 2, 4, 8, 16))] +
    # --- campo receptivo 128 / 512 / 1024
    [cfg(dil=P2(7)), cfg(dil=P2(9)), cfg(dil=P2(10), tw=2048, bs=16)] +
    # --- activación, bloque doble, dropout, regularización, lr, lote
    [cfg(act="relu"), cfg(act="tanh"), cfg(doble=True), cfg(drop=0.1), cfg(wd=1e-2), cfg(lr=5e-4), cfg(lr=5e-3),
     cfg(bs=8, tw=4096), cfg(bs=128, tw=256)] +
    # --- front-end Hammerstein
    [cfg(feats=("x", "xax")), cfg(feats=("x", "xax", "x3"), C=64)] +
    # --- residual sobre Ridge y sobre Hammerstein
    [cfg(**RES, C=C) for C in (8, 16, 32, 64)] +
    [cfg(**RES, C=16, drop=0.2), cfg(**RES, C=16, wd=1e-2), cfg(**{**RES, "lr": 1e-4}, C=16), cfg(**{**RES, "lr": 1e-3}, C=16),
     cfg(**RES, C=16, K=3, dil=(1, 2, 4, 8, 16, 32, 64)), cfg(**RES, C=16, dil=P2(6)), cfg(**RES, C=16, dil=P2(4)),
     cfg(**{**RES, "ref": "Ham[x,xax]"}, C=16), cfg(**{**RES, "ref": "Ham[x,xax]"}, C=16, feats=("x", "xax")),
     cfg(**RES, C=16, feats=("x", "xax", "x3"))]
)

if __name__ == "__main__":
    i0, i1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(CONFIGS))
    for fold, (i, c) in [(f, ic) for ic in ([(k, CONFIGS[k]) for k in IDX] if IDX else list(enumerate(CONFIGS))[i0:i1]) for f in FOLDS]:
        arq = {k: c[k] for k in ("C", "K", "dil", "act", "feats", "drop", "doble")}
        red = TCN(**arq, cero=c["ref"] is not None)
        Lr = 256 if c["ref"] else red.L
        model = con_ref(red, c["ref"], 256, fold) if c["ref"] else red
        nombre = f"TCN#{i} " + ("res:" + c["ref"] if c["ref"] else "plana") + f" C={c['C']} K={c['K']} R={red.L}"
        # referencia lineal de memoria comparable (la más cercana disponible por arriba)
        Lref = min((l for l in (128, 256, 400, 512, 1024) if l >= max(Lr, red.L)), default=1024)
        try: nr = ref_nmse("Ridge", Lref, fold)
        except Exception: nr = None
        try:
            entrenar(model, fold=fold, familia="TCN", modelo=nombre, hp={**c, "Lref": Lref}, lr=c["lr"], wd=c["wd"], bs=c["bs"], tw=c["tw"],
                     pasos=c["pasos"], eval_cada=200, paciencia=8, nmse_ref=nr)
        except Exception as e:
            print(f"!! {nombre}: {type(e).__name__}: {e}", flush=True)
    print("FIN")
