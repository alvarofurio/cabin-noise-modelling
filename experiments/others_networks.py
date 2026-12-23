"""2c (networks). GRU/LSTM on the waveform, well trained (screening: fold 4).
The network runs over the window with state. The first L-1 outputs are discarded (warm-up), so each
prediction has seen at least L samples. Its memory is effective, not guaranteed.
Usage: python others_networks.py [i0 i1]"""
import sys
from train_net import *
from models import *


class RNNw(nn.Module):
    def __init__(self, Hd=64, L=256, kind="gru", layers=1, feats=("x",), zero=False):
        super().__init__()
        self.L, self.fr = L, FrontEnd(feats)
        self.rnn = (nn.GRU if kind == "gru" else nn.LSTM)(self.fr.C, Hd, num_layers=layers, batch_first=True)
        self.o = nn.Linear(Hd, 8)
        if zero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
    def forward(self, x):
        h = self.rnn(self.fr(x).transpose(1, 2))[0]
        return self.o(h).transpose(1, 2)[..., self.L - 1:]


PL = dict(lr=2e-3, steps=8000, tw=768, bs=32)
RS = dict(lr=3e-4, steps=3000, tw=768, bs=32)
CONFIGS = [
    ("GRU plain Hd=64", lambda: RNNw(64), None, PL),
    ("GRU plain Hd=128", lambda: RNNw(128), None, PL),
    ("GRU plain Hd=128 2 layers", lambda: RNNw(128, layers=2), None, PL),
    ("LSTM plain Hd=128", lambda: RNNw(128, kind="lstm"), None, PL),
    ("GRU plain Hd=128 warm-up 512", lambda: RNNw(128, L=512), None, {**PL, "tw": 1024}),
    ("GRU residual Hd=32", lambda: RNNw(32, zero=True), "Ridge", RS),
    ("GRU residual Hd=64", lambda: RNNw(64, zero=True), "Ridge", RS),
    ("GRU residual Hd=64 wd=1e-2", lambda: RNNw(64, zero=True), "Ridge", {**RS, "wd": 1e-2}),
    ("GRU residual on Ham Hd=64", lambda: RNNw(64, zero=True), "Ham[x,xax]", RS),
    ("LSTM residual Hd=64", lambda: RNNw(64, kind="lstm", zero=True), "Ridge", RS),
]

if __name__ == "__main__":
    i0, i1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(CONFIGS))
    for fold, (name, fab, ref, kw) in [(f, c) for c in ([CONFIGS[k] for k in IDX] if IDX else CONFIGS[i0:i1]) for f in FOLDS]:
        try:
            subnet = fab(); net = with_ref(subnet, ref, 256, fold) if ref else subnet
            Lr = 512 if subnet.L > 256 else 256
            train_net(net, fold=fold, family="RNN", model=name, hp=kw, eval_every=200, patience=8, nmse_ref=ref_nmse("Ridge", Lr, fold), **{**dict(wd=1e-4), **kw})
        except Exception as e:
            print(f"!! {name}: {type(e).__name__}: {e}", flush=True)
    print("END")
