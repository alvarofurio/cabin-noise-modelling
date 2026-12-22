"""2c (redes). GRU/LSTM sobre la forma de onda, bien entrenadas (cribado: fold 4).
La red recorre la ventana con estado; se descartan las L-1 primeras salidas (calentamiento), así que cada
predicción ha visto al menos L muestras. Su memoria es «efectiva», no garantizada (guía, sección 6.6 b).
Uso: python otros_redes.py [i0 i1]"""
import sys
from entrenar import *
from modelos import *


class RNNw(nn.Module):
    def __init__(self, Hd=64, L=256, tipo="gru", capas=1, feats=("x",), cero=False):
        super().__init__()
        self.L, self.fr = L, Frente(feats)
        self.rnn = (nn.GRU if tipo == "gru" else nn.LSTM)(self.fr.C, Hd, num_layers=capas, batch_first=True)
        self.o = nn.Linear(Hd, 8)
        if cero: nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
    def forward(self, x):
        h = self.rnn(self.fr(x).transpose(1, 2))[0]
        return self.o(h).transpose(1, 2)[..., self.L - 1:]


PL = dict(lr=2e-3, pasos=8000, tw=768, bs=32)
RS = dict(lr=3e-4, pasos=3000, tw=768, bs=32)
CONFIGS = [
    ("GRU plana Hd=64", lambda: RNNw(64), None, PL),
    ("GRU plana Hd=128", lambda: RNNw(128), None, PL),
    ("GRU plana Hd=128 2 capas", lambda: RNNw(128, capas=2), None, PL),
    ("LSTM plana Hd=128", lambda: RNNw(128, tipo="lstm"), None, PL),
    ("GRU plana Hd=128 calentamiento 512", lambda: RNNw(128, L=512), None, {**PL, "tw": 1024}),
    ("GRU residual Hd=32", lambda: RNNw(32, cero=True), "Ridge", RS),
    ("GRU residual Hd=64", lambda: RNNw(64, cero=True), "Ridge", RS),
    ("GRU residual Hd=64 wd=1e-2", lambda: RNNw(64, cero=True), "Ridge", {**RS, "wd": 1e-2}),
    ("GRU residual sobre Ham Hd=64", lambda: RNNw(64, cero=True), "Ham[x,xax]", RS),
    ("LSTM residual Hd=64", lambda: RNNw(64, tipo="lstm", cero=True), "Ridge", RS),
]

if __name__ == "__main__":
    i0, i1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(CONFIGS))
    for fold, (nombre, fab, ref, kw) in [(f, c) for c in ([CONFIGS[k] for k in IDX] if IDX else CONFIGS[i0:i1]) for f in FOLDS]:
        try:
            red = fab(); model = con_ref(red, ref, 256, fold) if ref else red
            Lr = 512 if red.L > 256 else 256
            entrenar(model, fold=fold, familia="RNN", modelo=nombre, hp=kw, eval_cada=200, paciencia=8, nmse_ref=ref_nmse("Ridge", Lr, fold), **{**dict(wd=1e-4), **kw})
        except Exception as e:
            print(f"!! {nombre}: {type(e).__name__}: {e}", flush=True)
    print("FIN")
