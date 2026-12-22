"""Arquitecturas causales. Convenio: forward(x (B,18,T)) -> (B,8,T-L+1), con self.L la memoria declarada."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from comun import RAIZ, feat_torch
from entrenar import Ref, Residual

ACT = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU, "silu": nn.SiLU}


def ref_nmse(nombre, L, fold=4):
    return float(np.load(RAIZ / "pesos" / f"cv_{nombre}_L{L}.npy")[fold].mean())


class Frente(nn.Module):
    """Front-end Hammerstein fijo: concatena características estáticas por canal (x, x|x|, x^3...)."""
    def __init__(self, feats=("x",)):
        super().__init__(); self.feats = tuple(feats)
    def forward(self, x):
        return x if self.feats == ("x",) else torch.cat([feat_torch(f, x) for f in self.feats], 1)
    @property
    def C(self): return 18 * len(self.feats)


class MLP(nn.Module):
    """MLP de una capa oculta sobre la línea de retardos (= conv de núcleo L + conv 1x1)."""
    def __init__(self, D=32, L=256, act="relu", feats=("x",), drop_in=0.0, drop_h=0.0, fact=0, cero=False):
        super().__init__()
        self.L, self.fr = L, Frente(feats); C = self.fr.C
        self.di, self.dh = nn.Dropout(drop_in), nn.Dropout(drop_h)
        if fact:   # primera capa factorizada: banco de `fact` FIR por canal -> mezcla lineal a D neuronas
            self.h = nn.Sequential(nn.Conv1d(C, C * fact, L, groups=C, bias=False), nn.Conv1d(C * fact, D, 1))
        else:
            self.h = nn.Conv1d(C, D, L)
        self.a, self.o = ACT[act](), nn.Conv1d(D, 8, 1)
        if cero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
    def forward(self, x):
        return self.o(self.dh(self.a(self.h(self.di(self.fr(x))))))


class TCN(nn.Module):
    """TCN causal sin relleno: campo receptivo L = 1 + (K-1)·Σ dilataciones."""
    def __init__(self, C=32, K=2, dil=(1, 2, 4, 8, 16, 32, 64, 128), act="gelu", feats=("x",), drop=0.0, doble=False, cero=False):
        super().__init__()
        self.fr = Frente(feats); self.K, self.dil = K, tuple(dil)
        self.L = 1 + (K - 1) * sum(dil)
        self.inp = nn.Conv1d(self.fr.C, C, 1)
        self.convs = nn.ModuleList([nn.Conv1d(C, C, K, dilation=d) for d in dil])
        self.mix = nn.ModuleList([nn.Conv1d(C, C, 1) for _ in dil])
        self.pre = nn.ModuleList([nn.Conv1d(C, C, 1) if doble else nn.Identity() for _ in dil])
        self.a, self.dp = ACT[act](), nn.Dropout(drop)
        self.o = nn.Conv1d(C, 8, 1)
        if cero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
    def forward(self, x):
        h = self.inp(self.fr(x))
        for d, c, m, p in zip(self.dil, self.convs, self.mix, self.pre):
            u = self.a(p(h)) if not isinstance(p, nn.Identity) else h
            h = h[..., (self.K - 1) * d:] + self.dp(m(self.a(c(u))))
        return self.o(h)


def con_ref(red, ref="Ridge", L=256, fold=4):
    """Envuelve una red (con salida inicial nula) como residuo de una referencia congelada."""
    return Residual(Ref(ref, L, fold), red)
