"""2a. Sweep of the MLP with one hidden layer (screening: fold 4, validates on T5).
Usage: python mlp.py [i0 i1]  -> runs configurations i0..i1-1 of the list."""
import sys
from train_net import *
from models import *

BASE = dict(D=16, L=256, act="relu", feats=("x",), drop_in=0.0, drop_h=0.0, fact=0,   # architecture
            ref="Ridge", lr=3e-4, wd=1e-4, bs=32, tw=512, steps=3000)                   # training
def cfg(**k): return {**BASE, **k}

CONFIGS = (
    # --- residual on Ridge: size of the hidden layer
    [cfg(D=D) for D in (4, 8, 16, 32, 64, 128, 256)] +
    # --- plain (no reference): size, with more steps and a larger lr
    [cfg(D=D, ref=None, lr=1e-3, steps=4000) for D in (8, 32, 128, 256)] +
    [cfg(D=32, ref=None, lr=3e-4, steps=4000), cfg(D=32, ref=None, lr=1e-3, wd=1e-2, steps=4000),
     cfg(D=32, ref=None, lr=1e-3, drop_in=0.2, steps=4000), cfg(D=32, ref=None, lr=1e-3, drop_h=0.3, steps=4000)] +
    # --- activation
    [cfg(act="tanh"), cfg(act="gelu"), cfg(D=32, ref=None, lr=1e-3, act="tanh", steps=4000)] +
    # --- regularisation (residual)
    [cfg(wd=0.0), cfg(wd=1e-2), cfg(wd=1e-1), cfg(drop_in=0.2), cfg(drop_h=0.3), cfg(D=64, drop_in=0.3, drop_h=0.3, wd=1e-2)] +
    # --- optimisation: lr and batch (no. of windows × length)
    [cfg(lr=1e-4), cfg(lr=1e-3), cfg(bs=8, tw=4096), cfg(bs=128, tw=128), cfg(bs=256, tw=64), cfg(bs=128, tw=512, lr=1e-3)] +
    # --- factorised first layer (bank of FIR per channel + mixing)
    [cfg(D=32, fact=2), cfg(D=32, fact=4), cfg(D=32, fact=2, ref=None, lr=1e-3, steps=4000), cfg(D=64, fact=4, ref=None, lr=1e-3, steps=4000)] +
    # --- Hammerstein front-end and residual on the Hammerstein
    [cfg(ref="Ham[x,xax]"), cfg(D=32, ref="Ham[x,xax]", feats=("x", "xax")), cfg(D=32, feats=("x", "xax", "x3")),
     cfg(D=32, ref=None, feats=("x", "xax"), lr=1e-3, steps=4000)] +
    # --- memory
    [cfg(L=128), cfg(L=400), cfg(L=64, D=32, Lref=256), cfg(L=128, ref=None, D=64, lr=1e-3, steps=4000)] +
    # --- residual with very low lr and frequent validation (the residual overfits in <150 steps with lr=3e-4)
    [cfg(D=8, lr=3e-5, ev=50, steps=1500), cfg(D=8, lr=1e-5, ev=50, steps=1500), cfg(D=8, lr=1e-4, wd=1e-1, drop_in=0.3, ev=50, steps=1500)]
)

if __name__ == "__main__":
    i0, i1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(CONFIGS))
    for fold, (i, c) in [(f, ic) for ic in ([(k, CONFIGS[k]) for k in IDX] if IDX else list(enumerate(CONFIGS))[i0:i1]) for f in FOLDS]:
        arch = {k: c[k] for k in ("D", "L", "act", "feats", "drop_in", "drop_h", "fact")}
        subnet = MLP(**arch, zero=c["ref"] is not None)
        # a network with less memory than the reference is combined with the reference of memory c["L"]
        Lref = c.get("Lref", c["L"])
        net = with_ref(subnet, c["ref"], Lref, fold) if c["ref"] else subnet
        name = f"MLP#{i} " + ("res:" + c["ref"] if c["ref"] else "plain") + f" D={c['D']} L={c['L']}"
        try:
            train_net(net, fold=fold, family="MLP", model=name, hp=c, lr=c["lr"], wd=c["wd"], bs=c["bs"], tw=c["tw"], steps=c["steps"],
                     eval_every=c.get("ev", 150), patience=8, nmse_ref=ref_nmse("Ridge", Lref, fold))
        except Exception as e:
            print(f"!! {name}: {type(e).__name__}: {e}", flush=True)
    print("END")
