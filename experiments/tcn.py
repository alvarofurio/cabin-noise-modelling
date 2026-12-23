"""2b. Sweep of the TCN (screening: fold 4, validates on T5).
Usage: python tcn.py [i0 i1]"""
import sys
from train_net import *
from models import *

P2 = lambda n: tuple(2 ** j for j in range(n))
BASE = dict(C=32, K=2, dil=P2(8), act="gelu", feats=("x",), drop=0.0, double=False,
            ref=None, lr=2e-3, wd=1e-4, bs=32, tw=512, steps=5000)
def cfg(**k): return {**BASE, **k}
RES = dict(ref="Ridge", lr=3e-4, steps=3000)

CONFIGS = (
    # --- plain, well trained: width
    [cfg(C=C) for C in (16, 32, 64)] + [cfg(C=96, steps=6000)] +
    # --- kernel and dilations (receptive field ~256)
    [cfg(K=3, dil=(1, 2, 4, 8, 16, 32, 64)), cfg(K=5, dil=(1, 2, 4, 8, 16, 32)), cfg(K=2, dil=P2(7) * 2),
     cfg(K=3, dil=(1, 3, 9, 27, 81)), cfg(K=9, dil=(1, 2, 4, 8, 16))] +
    # --- receptive field 128 / 512 / 1024
    [cfg(dil=P2(7)), cfg(dil=P2(9)), cfg(dil=P2(10), tw=2048, bs=16)] +
    # --- activation, double block, dropout, regularisation, lr, batch
    [cfg(act="relu"), cfg(act="tanh"), cfg(double=True), cfg(drop=0.1), cfg(wd=1e-2), cfg(lr=5e-4), cfg(lr=5e-3),
     cfg(bs=8, tw=4096), cfg(bs=128, tw=256)] +
    # --- Hammerstein front-end
    [cfg(feats=("x", "xax")), cfg(feats=("x", "xax", "x3"), C=64)] +
    # --- residual on Ridge and on Hammerstein
    [cfg(**RES, C=C) for C in (8, 16, 32, 64)] +
    [cfg(**RES, C=16, drop=0.2), cfg(**RES, C=16, wd=1e-2), cfg(**{**RES, "lr": 1e-4}, C=16), cfg(**{**RES, "lr": 1e-3}, C=16),
     cfg(**RES, C=16, K=3, dil=(1, 2, 4, 8, 16, 32, 64)), cfg(**RES, C=16, dil=P2(6)), cfg(**RES, C=16, dil=P2(4)),
     cfg(**{**RES, "ref": "Ham[x,xax]"}, C=16), cfg(**{**RES, "ref": "Ham[x,xax]"}, C=16, feats=("x", "xax")),
     cfg(**RES, C=16, feats=("x", "xax", "x3"))]
)

if __name__ == "__main__":
    i0, i1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(CONFIGS))
    for fold, (i, c) in [(f, ic) for ic in ([(k, CONFIGS[k]) for k in IDX] if IDX else list(enumerate(CONFIGS))[i0:i1]) for f in FOLDS]:
        arch = {k: c[k] for k in ("C", "K", "dil", "act", "feats", "drop", "double")}
        subnet = TCN(**arch, zero=c["ref"] is not None)
        Lr = 256 if c["ref"] else subnet.L
        net = with_ref(subnet, c["ref"], 256, fold) if c["ref"] else subnet
        name = f"TCN#{i} " + ("res:" + c["ref"] if c["ref"] else "plain") + f" C={c['C']} K={c['K']} R={subnet.L}"
        # linear reference of comparable memory (the closest available from above)
        Lref = min((l for l in (128, 256, 400, 512, 1024) if l >= max(Lr, subnet.L)), default=1024)
        try: nr = ref_nmse("Ridge", Lref, fold)
        except Exception: nr = None
        try:
            train_net(net, fold=fold, family="TCN", model=name, hp={**c, "Lref": Lref}, lr=c["lr"], wd=c["wd"], bs=c["bs"], tw=c["tw"],
                     steps=c["steps"], eval_every=200, patience=8, nmse_ref=nr)
        except Exception as e:
            print(f"!! {name}: {type(e).__name__}: {e}", flush=True)
    print("END")
