"""Smoke test: builds each architecture, checks causality/memory and takes a few steps."""
import common, train_net
from train_net import *
from models import *
import spectrum, others_networks
kw = dict(family="smoke", steps=6, eval_every=3, bs=4, tw=64, register_row=False, verbose=True)
cases = {
 "MLP res": lambda: with_ref(MLP(8, zero=True), "Ridge", 256, 4),
 "MLP fact+ham": lambda: MLP(8, fact=2, feats=("x", "xax")),
 "MLP res Ham": lambda: with_ref(MLP(8, zero=True), "Ham[x,xax]", 256, 4),
 "TCN": lambda: TCN(8),
 "TCN K3 double": lambda: TCN(8, K=3, dil=(1, 2, 4, 8, 16, 32, 64), double=True),
 "TCN res R=64": lambda: with_ref(TCN(8, dil=(1, 2, 4, 8, 16, 32), zero=True), "Ridge", 256, 4),
 "SpecCNN": lambda: spectrum.SpecCNN(C=8),
 "SpecCNN mag 128": lambda: spectrum.SpecCNN(Wn=128, H=32, layers=spectrum.B128, C=8, mode="mag"),
 "SpecGRU res": lambda: with_ref(spectrum.SpecGRU(zero=True, Hd=16), "Ridge", 256, 4),
 "SpecGRU long": lambda: spectrum.SpecGRU(H=32, Tf=32, Hd=16, mode="mag"),
 "GatedFIR": lambda: spectrum.GatedFIR(K=2, Hd=8),
 "GatedFIR ctx": lambda: spectrum.GatedFIR(K=2, Hd=8, H=32, Tf=32, Ld=64),
 "GRU": lambda: others_networks.RNNw(16),
}
import sys
for n, f in cases.items():
    if len(sys.argv) > 1 and sys.argv[1] not in n: continue
    try:
        m = f().to(DEV); print(f"--- {n}: L={m.L} causal={is_causal(m)}", flush=True)
        train_net(m, model=n, **kw)
    except Exception as e:
        import traceback; traceback.print_exc()
