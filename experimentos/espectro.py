"""1b/1c/1d. Modelos sobre el espectrograma causal (cribado: fold 4, valida en T5).

STFT causal: la trama asociada al instante n usa la ventana x[n-Wn+1 .. n]. Para predecir y[n] se usan
Tf tramas separadas H muestras (n, n-H, ..., n-(Tf-1)H): memoria declarada L = Wn + (Tf-1)·H.
  - SpecCNN : CNN-2D (frecuencia × tramas) sobre la STFT compleja (Re/Im) o sobre el log-módulo.
  - SpecGRU : GRU que recorre las Tf tramas (estado reiniciado en cada predicción -> memoria exacta L).
  - GatedFIR: «mezcla de filtros de Wiener»: Ridge + Σ_k g_k[n]·(Δ_k * x), con compuertas g calculadas
              por una GRU a partir del log-espectrograma reciente (el filtro cambia con el régimen).
Uso: python espectro.py [i0 i1]"""
import sys, math
from entrenar import *
from modelos import *


class STFT(nn.Module):
    def __init__(self, Wn=64, modo="complejo", fold=4):
        super().__init__()
        self.Wn, self.modo, self.F = Wn, modo, Wn // 2 + 1
        n = torch.arange(Wn).float(); k = torch.arange(self.F).float()[:, None]
        win = torch.hann_window(Wn, periodic=True)
        ang = 2 * math.pi * k * n / Wn
        self.register_buffer("w", (torch.cat([torch.cos(ang), -torch.sin(ang)]) * win / math.sqrt(Wn))[:, None, :])
        self.register_buffer("esc", torch.ones(1)); self.cin = 36 if modo == "complejo" else 18
        with torch.no_grad():      # escala fija por (canal, frecuencia), estimada en un tramo de entrenamiento
            a, b = TRAMOS[(fold + 1) % 5]
            S = self._crudo(Xg[None, :, a:b].cpu())
            self.esc = (S.pow(2).mean((0, 3), keepdim=True).sqrt() + 1e-6) if modo == "complejo" else S.std((0, 3), keepdim=True) + 1e-6
            self.med = torch.zeros(1) if modo == "complejo" else S.mean((0, 3), keepdim=True)
        self.register_buffer("esc_b", self.esc.clone()); self.register_buffer("med_b", self.med.clone())

    def _crudo(self, x):
        B, C, T = x.shape
        S = F.conv1d(x.reshape(B * C, 1, T), self.w.to(x)).reshape(B, C, 2, self.F, T - self.Wn + 1)
        if self.modo == "mag":
            return 0.5 * torch.log(S.pow(2).sum(2) + 1e-4)                    # (B, 18, F, T')
        return S.reshape(B, C * 2, self.F, -1)                                 # (B, 36, F, T')

    def forward(self, x):
        return (self._crudo(x) - self.med_b) / self.esc_b


class SpecCNN(nn.Module):
    def __init__(self, Wn=64, H=16, capas=((5, 4, 2), (3, 4, 2), (3, 4, 1), (3, 4, 1)), C=32, modo="complejo", act="gelu", cero=False, fold=4):
        super().__init__()
        self.st = STFT(Wn, modo, fold); Fq = self.st.F; cin = self.st.cin; mods = []
        for kf, kt, sf in capas:
            mods += [nn.Conv2d(cin, C, (kf, kt), stride=(sf, 1), dilation=(1, H)), ACT[act]()]
            Fq = (Fq - kf) // sf + 1; cin = C
        self.cuerpo = nn.Sequential(*mods); self.o = nn.Conv2d(C, 8, (Fq, 1))
        self.L = Wn + H * sum(kt - 1 for _, kt, _ in capas)
        if cero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
    def forward(self, x):
        return self.o(self.cuerpo(self.st(x))).squeeze(2)


class SpecEnc(nn.Module):
    """GRU sobre Tf tramas STFT (salto H); devuelve (B, Hd, T-L+1)."""
    def __init__(self, Wn=64, H=16, Tf=13, P=96, Hd=64, modo="complejo", fold=4):
        super().__init__()
        self.st = STFT(Wn, modo, fold); self.H, self.Tf = H, Tf
        self.proy = nn.Conv1d(self.st.cin * self.st.F, P, 1); self.gru = nn.GRU(P, Hd, batch_first=True)
        self.L = Wn + (Tf - 1) * H
    def forward(self, x):
        S = self.st(x); B = S.shape[0]
        u = self.proy(S.reshape(B, -1, S.shape[-1]))                                  # (B, P, T1)
        To = u.shape[-1] - (self.Tf - 1) * self.H
        seq = torch.stack([u[..., k * self.H:k * self.H + To] for k in range(self.Tf)], -1)   # (B, P, To, Tf)
        seq = seq.permute(0, 2, 3, 1).reshape(B * To, self.Tf, -1)
        h = self.gru(seq)[1][0]                                                        # (B·To, Hd)
        return h.reshape(B, To, -1).transpose(1, 2)


class SpecGRU(nn.Module):
    def __init__(self, cero=False, Hd=64, **kw):
        super().__init__()
        self.enc = SpecEnc(Hd=Hd, **kw); self.o = nn.Conv1d(Hd, 8, 1); self.L = self.enc.L
        if cero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
    def forward(self, x): return self.o(self.enc(x))


class GatedFIR(nn.Module):
    """ŷ = Ridge(x) + Σ_k g_k[n]·(Δ_k * x)[n];  g = softmax(GRU(log-espectrograma reciente))."""
    def __init__(self, K=4, L=256, fold=4, Hd=32, Ld=256, **kw):
        super().__init__()
        self.ref = Ref("Ridge", L, fold); self.K, self.Ld = K, Ld
        self.delta = nn.Conv1d(18, 8 * K, Ld); nn.init.zeros_(self.delta.weight); nn.init.zeros_(self.delta.bias)
        self.enc = SpecEnc(Hd=Hd, modo="mag", fold=fold, **kw); self.g = nn.Conv1d(Hd, K, 1)
        self.L = max(L, self.enc.L, Ld)
    def forward(self, x):
        L = self.L
        base = self.ref(x)[..., L - self.ref.L:]
        d = self.delta(x)[..., L - self.Ld:]; B, _, T = d.shape
        g = torch.softmax(self.g(self.enc(x)[..., L - self.enc.L:]), 1)               # (B, K, T)
        return base + (d.reshape(B, self.K, 8, T) * g[:, :, None, :]).sum(1)


B128 = ((5, 3, 2), (3, 3, 2), (3, 1, 2), (3, 1, 2))     # Wn=128, H=32 -> L = 128 + 32·4 = 256
CONFIGS = [
    ("SpecCNN compleja plana C=32",      lambda f: SpecCNN(fold=f, C=32), None, dict(lr=1e-3, pasos=6000)),
    ("SpecCNN compleja plana C=64",      lambda f: SpecCNN(fold=f, C=64), None, dict(lr=1e-3, pasos=6000)),
    ("SpecCNN log-módulo plana C=32",    lambda f: SpecCNN(fold=f, C=32, modo="mag"), None, dict(lr=1e-3, pasos=3000)),
    ("SpecCNN compleja Wn=128 plana",    lambda f: SpecCNN(fold=f, Wn=128, H=32, capas=B128, C=32), None, dict(lr=1e-3, pasos=6000)),
    ("SpecCNN compleja residual C=16",   lambda f: SpecCNN(fold=f, C=16, cero=True), "Ridge", dict(lr=3e-4, pasos=3000)),
    ("SpecCNN compleja residual C=32",   lambda f: SpecCNN(fold=f, C=32, cero=True), "Ridge", dict(lr=3e-4, pasos=3000, wd=1e-2)),
    ("SpecCNN log-módulo residual C=16", lambda f: SpecCNN(fold=f, C=16, modo="mag", cero=True), "Ridge", dict(lr=3e-4, pasos=3000)),
    ("SpecGRU compleja plana",           lambda f: SpecGRU(fold=f), None, dict(lr=1e-3, pasos=6000, tw=256)),
    ("SpecGRU compleja residual",        lambda f: SpecGRU(fold=f, cero=True), "Ridge", dict(lr=3e-4, pasos=3000, tw=256)),
    ("SpecGRU log-módulo residual",      lambda f: SpecGRU(fold=f, cero=True, modo="mag"), "Ridge", dict(lr=3e-4, pasos=3000, tw=256)),
    ("SpecGRU log-módulo plana",         lambda f: SpecGRU(fold=f, modo="mag"), None, dict(lr=1e-3, pasos=3000, tw=256)),
    ("SpecGRU larga (L=1056) residual",  lambda f: SpecGRU(fold=f, cero=True, H=32, Tf=32), "Ridge", dict(lr=3e-4, pasos=3000, tw=256)),
    ("SpecGRU larga log-mód residual",   lambda f: SpecGRU(fold=f, cero=True, H=32, Tf=32, modo="mag"), "Ridge", dict(lr=3e-4, pasos=3000, tw=256)),
    ("GatedFIR K=2",                     lambda f: GatedFIR(fold=f, K=2), "gated", dict(lr=1e-4, pasos=3000, tw=256, wd=1e-2)),
    ("GatedFIR K=4",                     lambda f: GatedFIR(fold=f, K=4), "gated", dict(lr=1e-4, pasos=3000, tw=256, wd=1e-2)),
    ("GatedFIR K=8",                     lambda f: GatedFIR(fold=f, K=8), "gated", dict(lr=1e-4, pasos=3000, tw=256, wd=1e-2)),
    ("GatedFIR K=4 lr=3e-4 wd=0.1",      lambda f: GatedFIR(fold=f, K=4), "gated", dict(lr=3e-4, pasos=3000, tw=256, wd=1e-1)),
    ("GatedFIR K=4 Δ corto (64)",        lambda f: GatedFIR(fold=f, K=4, Ld=64), "gated", dict(lr=3e-4, pasos=3000, tw=256, wd=1e-2)),
    ("GatedFIR K=4 contexto 0,5 s",      lambda f: GatedFIR(fold=f, K=4, H=32, Tf=32), "gated", dict(lr=1e-4, pasos=3000, tw=256, wd=1e-2)),
]

if __name__ == "__main__":
    i0, i1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(CONFIGS))
    for fold, (nombre, fab, ref, kw) in [(f, c) for c in ([CONFIGS[k] for k in IDX] if IDX else CONFIGS[i0:i1]) for f in FOLDS]:
        try:
            red = fab(fold)
            model = con_ref(red, ref, 256, fold) if ref == "Ridge" else red
            kw = {**dict(bs=32, tw=512, wd=1e-4), **kw}
            entrenar(model, fold=fold, familia="espectrograma", modelo=nombre, hp={k: v for k, v in kw.items()}, eval_cada=150, paciencia=8,
                     nmse_ref=ref_nmse("Ridge", 256, fold), **kw)
        except Exception as e:
            print(f"!! {nombre}: {type(e).__name__}: {e}", flush=True)
        torch.cuda.empty_cache()
    print("FIN")
