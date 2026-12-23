"""Networks of section 5: MLP with one hidden layer, TCN and GRU, plain or with a linear path initialised at Ridge_nu.

Usage:  FAM=mlp|tcn|gru  FOLDS=0,4  SEEDS=0  IDX=0,3  python nl_networks.py
"""
import itertools, os, sys
from nl_common import *


class MLP(nn.Module):
    """One hidden layer (tanh) on the 1416 binned features. Initialisation `init`:
      'random'   : the usual one,
      'whitening': random, with the features whitened (fixed linear transformation: same model, better conditioned),
      'ridge'    : the first 8 neurons reproduce Ridge_nu in the linear region of tanh and the rest start with no effect."""
    uses = "z"
    def __init__(self, D=32, zero=False, init="random", ctx=None, eps=0.1):
        super().__init__()
        self.h, self.o = nn.Linear(P, D), nn.Linear(D, Q)
        self.whiten = init == "whitening"
        if self.whiten: self.register_buffer("A", ctx["A"]); self.register_buffer("c", ctx["c"])
        if zero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
        if init == "ridge":
            with torch.no_grad():
                nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
                self.h.weight[:Q] = eps * ctx["Wz"]; self.h.bias[:Q] = eps * ctx["bz"]; self.o.weight[:, :Q] = torch.eye(Q) / eps
        self.ops = P * D + D * Q
    def forward(self, z):
        if self.whiten: z = z @ self.A + self.c
        return self.o(torch.tanh(self.h(z)))


class TCN(nn.Module):
    """Dilated causal convolutions without padding on the window of 300 samples: receptive field 1 + 2·Σ dilations = 255."""
    uses = "x"
    def __init__(self, C=16, dil=(1, 2, 4, 8, 16, 32, 64), zero=False):
        super().__init__()
        self.dil = dil; assert 1 + 2 * sum(dil) <= L
        self.inp = nn.Conv1d(N_IN, C, 1)
        self.convs = nn.ModuleList([nn.Conv1d(C, C, 3, dilation=d) for d in dil])
        self.mix = nn.ModuleList([nn.Conv1d(C, C, 1) for _ in dil])
        self.o = nn.Linear(C, Q)
        if zero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
        self.ops = N_IN * C + len(dil) * (3 * C * C + C * C) + C * Q          # per sample, in continuous operation
    def forward(self, x):
        h = self.inp(x[..., -(1 + 2 * sum(self.dil)):])
        for d, c, m in zip(self.dil, self.convs, self.mix):
            h = h[..., 2 * d:] + m(torch.nn.functional.gelu(c(h)))
        return self.o(h[..., -1])


class GRU(nn.Module):
    """GRU with the state reset at each window of 300 samples (declared memory)."""
    uses = "x"
    def __init__(self, H=32, zero=False):
        super().__init__()
        self.g, self.o = nn.GRU(N_IN, H, batch_first=True), nn.Linear(H, Q)
        if zero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
        self.ops = L * 3 * (N_IN * H + H * H) + H * Q                          # reset per window: 300 steps per prediction
    def forward(self, x):
        return self.o(self.g(x.transpose(1, 2))[0][:, -1])


CONF = {
    "mlp": [dict(D=D, init=init, lin=False) for init, D in itertools.product(["random", "whitening", "ridge"], [8, 32, 128])] +
           [dict(D=D, init="random", lin=True) for D in [8, 32, 128]],
    "tcn": [dict(C=C, lin=lin) for lin, C in itertools.product([False, True], [16, 32])],
    "gru": [dict(H=H, lin=lin) for lin, H in itertools.product([False, True], [32, 64])],
}
INPUTS = {"mlp": dict(bs=512), "tcn": dict(bs=256), "gru": dict(bs=256)}


def factory(fam, c):
    def f(ctx):
        if fam == "mlp": n = MLP(c["D"], zero=c["lin"], init=c["init"], ctx=ctx)
        if fam == "tcn": n = TCN(c["C"], zero=c["lin"])
        if fam == "gru": n = GRU(c["H"], zero=c["lin"])
        return Net(n, ctx if c["lin"] else None)
    return f


def name(fam, c):
    return fam.upper() + "".join(f"_{k}{v}" for k, v in c.items() if k not in ("lin", "init")) + (f"_{c['init']}" if c.get("init", "random") != "random" else "") + ("+lin" if c["lin"] else "")


if __name__ == "__main__":
    fam = os.environ.get("FAM", "mlp")
    folds = [int(f) for f in os.environ.get("FOLDS", "0,4").split(",")]
    sems = [int(s) for s in os.environ.get("SEEDS", "0").split(",")]
    idx = [int(k) for k in os.environ.get("IDX", "").split(",") if k] or range(len(CONF[fam]))
    for k in idx:
        c = CONF[fam][k]
        for fold in folds:
            for s in sems:
                train_net(factory(fam, c), family=fam, model=name(fam, c), hp=c, fold=fold, seed=s, lr=1e-4 if c.get("init") == "ridge" else 1e-3,
                         save_to=name(fam, c) if os.environ.get("SAVE") else None, verbose=bool(os.environ.get("VERBOSE")), **INPUTS[fam])
