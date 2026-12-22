"""Redes de la sección 5: MLP de una capa oculta, TCN y GRU, planas o con camino lineal inicializado en Ridge_nu.

Uso:  FAM=mlp|tcn|gru  FOLDS=0,4  SEMILLAS=0  IDX=0,3  python nl_redes.py
"""
import itertools, os, sys
from nl_comun import *


class MLP(nn.Module):
    """Una capa oculta (tanh) sobre las 1416 características por bloques. Inicialización `ini`:
      'aleatoria': la habitual;
      'blanqueo' : aleatoria, con las características blanqueadas (transformación lineal fija: mismo modelo, mejor condicionado);
      'ridge'    : las 8 primeras neuronas reproducen Ridge_nu en la zona lineal de tanh y el resto empieza sin efecto."""
    usa = "z"
    def __init__(self, D=32, cero=False, ini="aleatoria", ctx=None, eps=0.1):
        super().__init__()
        self.h, self.o = nn.Linear(P, D), nn.Linear(D, Q)
        self.blanq = ini == "blanqueo"
        if self.blanq: self.register_buffer("A", ctx["A"]); self.register_buffer("c", ctx["c"])
        if cero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
        if ini == "ridge":
            with torch.no_grad():
                nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
                self.h.weight[:Q] = eps * ctx["Wz"]; self.h.bias[:Q] = eps * ctx["bz"]; self.o.weight[:, :Q] = torch.eye(Q) / eps
        self.ops = P * D + D * Q
    def forward(self, z):
        if self.blanq: z = z @ self.A + self.c
        return self.o(torch.tanh(self.h(z)))


class TCN(nn.Module):
    """Convoluciones causales dilatadas sin relleno sobre la ventana de 300 muestras: campo receptivo 1 + 2·Σ dilataciones = 255."""
    usa = "x"
    def __init__(self, C=16, dil=(1, 2, 4, 8, 16, 32, 64), cero=False):
        super().__init__()
        self.dil = dil; assert 1 + 2 * sum(dil) <= L
        self.inp = nn.Conv1d(N_IN, C, 1)
        self.convs = nn.ModuleList([nn.Conv1d(C, C, 3, dilation=d) for d in dil])
        self.mix = nn.ModuleList([nn.Conv1d(C, C, 1) for _ in dil])
        self.o = nn.Linear(C, Q)
        if cero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
        self.ops = N_IN * C + len(dil) * (3 * C * C + C * C) + C * Q          # por muestra, en funcionamiento continuo
    def forward(self, x):
        h = self.inp(x[..., -(1 + 2 * sum(self.dil)):])
        for d, c, m in zip(self.dil, self.convs, self.mix):
            h = h[..., 2 * d:] + m(torch.nn.functional.gelu(c(h)))
        return self.o(h[..., -1])


class GRU(nn.Module):
    """GRU con el estado reiniciado en cada ventana de 300 muestras (memoria declarada)."""
    usa = "x"
    def __init__(self, H=32, cero=False):
        super().__init__()
        self.g, self.o = nn.GRU(N_IN, H, batch_first=True), nn.Linear(H, Q)
        if cero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
        self.ops = L * 3 * (N_IN * H + H * H) + H * Q                          # reinicio por ventana: 300 pasos por predicción
    def forward(self, x):
        return self.o(self.g(x.transpose(1, 2))[0][:, -1])


CONF = {
    "mlp": [dict(D=D, ini=ini, lin=False) for ini, D in itertools.product(["aleatoria", "blanqueo", "ridge"], [8, 32, 128])] +
           [dict(D=D, ini="aleatoria", lin=True) for D in [8, 32, 128]],
    "tcn": [dict(C=C, lin=lin) for lin, C in itertools.product([False, True], [16, 32])],
    "gru": [dict(H=H, lin=lin) for lin, H in itertools.product([False, True], [32, 64])],
}
ENT = {"mlp": dict(bs=512), "tcn": dict(bs=256), "gru": dict(bs=256)}


def fabrica(fam, c):
    def f(ctx):
        if fam == "mlp": n = MLP(c["D"], cero=c["lin"], ini=c["ini"], ctx=ctx)
        if fam == "tcn": n = TCN(c["C"], cero=c["lin"])
        if fam == "gru": n = GRU(c["H"], cero=c["lin"])
        return Red(n, ctx if c["lin"] else None)
    return f


def nombre(fam, c):
    return fam.upper() + "".join(f"_{k}{v}" for k, v in c.items() if k not in ("lin", "ini")) + (f"_{c['ini']}" if c.get("ini", "aleatoria") != "aleatoria" else "") + ("+lin" if c["lin"] else "")


if __name__ == "__main__":
    fam = os.environ.get("FAM", "mlp")
    folds = [int(f) for f in os.environ.get("FOLDS", "0,4").split(",")]
    sems = [int(s) for s in os.environ.get("SEMILLAS", "0").split(",")]
    idx = [int(k) for k in os.environ.get("IDX", "").split(",") if k] or range(len(CONF[fam]))
    for k in idx:
        c = CONF[fam][k]
        for fold in folds:
            for s in sems:
                entrenar(fabrica(fam, c), familia=fam, modelo=nombre(fam, c), hp=c, fold=fold, semilla=s, lr=1e-4 if c.get("ini") == "ridge" else 1e-3,
                         guardar=nombre(fam, c) if os.environ.get("GUARDAR") else None, verbose=bool(os.environ.get("VERBOSE")), **ENT[fam])
