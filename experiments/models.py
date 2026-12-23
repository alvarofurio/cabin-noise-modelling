"""Causal architectures. Convention: forward(x (B,18,T)) -> (B,8,T-L+1), with self.L the declared memory."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import ROOT, feat_torch
from train_net import Ref, Residual

ACT = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU, "silu": nn.SiLU}


def ref_nmse(name, L, fold=4):
    return float(np.load(ROOT / "weights" / f"cv_{name}_L{L}.npy")[fold].mean())


class FrontEnd(nn.Module):
    """Fixed Hammerstein front-end: concatenates static features per channel (x, x|x|, x^3...)."""
    def __init__(self, feats=("x",)):
        super().__init__(); self.feats = tuple(feats)
    def forward(self, x):
        return x if self.feats == ("x",) else torch.cat([feat_torch(f, x) for f in self.feats], 1)
    @property
    def C(self): return 18 * len(self.feats)


class MLP(nn.Module):
    """MLP with one hidden layer on the delay line (= conv with kernel L + 1x1 conv)."""
    def __init__(self, D=32, L=256, act="relu", feats=("x",), drop_in=0.0, drop_h=0.0, fact=0, zero=False):
        super().__init__()
        self.L, self.fr = L, FrontEnd(feats); C = self.fr.C
        self.di, self.dh = nn.Dropout(drop_in), nn.Dropout(drop_h)
        if fact:   # factorised first layer: bank of `fact` FIR per channel -> linear mixing to D neurons
            self.h = nn.Sequential(nn.Conv1d(C, C * fact, L, groups=C, bias=False), nn.Conv1d(C * fact, D, 1))
        else:
            self.h = nn.Conv1d(C, D, L)
        self.a, self.o = ACT[act](), nn.Conv1d(D, 8, 1)
        if zero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
    def forward(self, x):
        return self.o(self.dh(self.a(self.h(self.di(self.fr(x))))))


class TCN(nn.Module):
    """Causal TCN without padding: receptive field L = 1 + (K-1)·Σ dilations."""
    def __init__(self, C=32, K=2, dil=(1, 2, 4, 8, 16, 32, 64, 128), act="gelu", feats=("x",), drop=0.0, double=False, zero=False):
        super().__init__()
        self.fr = FrontEnd(feats); self.K, self.dil = K, tuple(dil)
        self.L = 1 + (K - 1) * sum(dil)
        self.inp = nn.Conv1d(self.fr.C, C, 1)
        self.convs = nn.ModuleList([nn.Conv1d(C, C, K, dilation=d) for d in dil])
        self.mix = nn.ModuleList([nn.Conv1d(C, C, 1) for _ in dil])
        self.pre = nn.ModuleList([nn.Conv1d(C, C, 1) if double else nn.Identity() for _ in dil])
        self.a, self.dp = ACT[act](), nn.Dropout(drop)
        self.o = nn.Conv1d(C, 8, 1)
        if zero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
    def forward(self, x):
        h = self.inp(self.fr(x))
        for d, c, m, p in zip(self.dil, self.convs, self.mix, self.pre):
            u = self.a(p(h)) if not isinstance(p, nn.Identity) else h
            h = h[..., (self.K - 1) * d:] + self.dp(m(self.a(c(u))))
        return self.o(h)


def with_ref(subnet, ref="Ridge", L=256, fold=4):
    """Wraps a network (with zero initial output) as the residual of a frozen reference."""
    return Residual(Ref(ref, L, fold), subnet)
