"""Utilidades comunes de la exploración de modelos no lineales.

- Solo se cargan las 100 000 primeras muestras (T1..T5). El tramo de test (T6) NUNCA se lee.
- Señales estandarizadas con constantes fijas calculadas en T1..T5 (solo posición y escala).
- Folds por tramos de 10 s: el fold v valida en el tramo v y entrena en los otros cuatro.
  De cada tramo se descartan las Lmax-1 primeras filas (no hay contexto completo).
- Modelos lineales en las características (Ridge, Hammerstein, Volterra reducido...) resueltos
  en forma cerrada a partir de matrices de Gram por tramo (un Gram sirve para los 5 folds y toda λ).
"""
import csv, json, time
from pathlib import Path
import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent
NT = 100_000                                   # fin de T5; a partir de aquí es test
_d = np.load(RAIZ.parent / "datos_audio.npz", allow_pickle=True)
ref = _d["ref"][:NT].astype(np.float64)
mic = _d["mic"][:NT].astype(np.float64)
del _d
MX, SX = ref.mean(0), ref.std(0)
MY, SY = mic.mean(0), mic.std(0)
X = torch.tensor((ref - MX) / SX)              # (N, 18) float64
Y = torch.tensor((mic - MY) / SY)              # (N, 8)  float64
TRAMOS = [(20_000 * v, 20_000 * (v + 1)) for v in range(5)]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CSV = RAIZ / "resultados.csv"


def nmse_db(y, yh):
    return 10 * np.log10(((y - yh) ** 2).sum(0) / (y ** 2).sum(0))


def nmse_tramo(v, yh_std, Lmax):
    """NMSE (8,) en escala original del tramo v; yh_std cubre las filas [a+Lmax-1, b)."""
    a, b = TRAMOS[v]
    yh = np.asarray(yh_std, dtype=np.float64) * SY + MY
    return nmse_db(mic[a + Lmax - 1:b], yh)


def registrar(**fila):
    """Añade una fila a resultados.csv (crea la cabecera si hace falta)."""
    campos = ["familia", "modelo", "hp", "L", "fold", "semilla", "nmse", "nmse_ref", "ganancia",
              "params", "pasos", "tiempo_s", "por_salida"]
    fila = {k: fila.get(k, "") for k in campos}
    for k in ("nmse", "nmse_ref", "ganancia"):
        if fila[k] != "": fila[k] = round(float(fila[k]), 3)
    if not isinstance(fila["hp"], str): fila["hp"] = json.dumps(fila["hp"], ensure_ascii=False)
    if not isinstance(fila["por_salida"], str): fila["por_salida"] = json.dumps([round(float(t), 2) for t in fila["por_salida"]])
    nuevo = not CSV.exists()
    with open(CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        if nuevo: w.writeheader()
        w.writerow(fila)


# ───────────────────────── características estáticas por canal ─────────────────────────
_FUN = {
    "x":    lambda z: z,
    "xax":  lambda z: z * z.abs(),
    "x2":   lambda z: z * z,
    "x3":   lambda z: z ** 3,
    "x5":   lambda z: z ** 5,
    "abs":  lambda z: z.abs(),
    "tanh": lambda z: torch.tanh(z),
    "tanh2": lambda z: torch.tanh(z / 2),
    "sat3": lambda z: z.clamp(-3, 3),
    "sat2": lambda z: z.clamp(-2, 2),
    "exc2": lambda z: z - z.clamp(-2, 2),      # exceso sobre ±2σ (bisagra simétrica)
    "exc1": lambda z: z - z.clamp(-1, 1),
    "exc3": lambda z: z - z.clamp(-3, 3),
}
_cache_feat = {}


_MOD = {}


def registrar_mod(nombre, senal):
    """Modulador (N,) float64; se estandariza con T1..T5."""
    _MOD[nombre] = (senal - senal.mean()) / senal.std()


def registrar_fun(nombre, fun):
    _FUN[nombre] = fun


def feat(nombre):
    """Devuelve (señal (N, C) float64 estandarizada, media, desv) de la característica."""
    if nombre not in _cache_feat:
        f = _FUN[nombre](X)
        m, s = f.mean(0), f.std(0)
        _cache_feat[nombre] = ((f - m) / s, m, s)
    return _cache_feat[nombre]


def feat_torch(nombre, xs):
    """Misma característica para un tensor (B, C, T) ya estandarizado (float32, en cualquier dispositivo)."""
    _, m, s = feat(nombre)
    f = _FUN[nombre](xs)
    if f.shape[1] != m.numel():
        raise ValueError("canales")
    return (f - m.to(xs)[None, :, None]) / s.to(xs)[None, :, None]


# ───────────────────────── modelos lineales en las características ─────────────────────────
class Lineal:
    """ŷ[n] = Σ_bloques Σ_c Σ_k W[b,c,k] f_b,c[n-L_b+1+k] + b0.  bloques = [(nombre_feat, L), ...]."""

    def __init__(self, bloques, dev="cpu", chunk=4000):
        self.bloques = list(bloques)
        self.Lmax = max(L for _, L in self.bloques)
        # "feat@mod": la característica se multiplica por el modulador lento mod[n] (FIR dependiente del régimen)
        self.sig = [feat(n.split("@")[0])[0] for n, _ in self.bloques]
        self.mod = [_MOD[n.split("@")[1]] if "@" in n else None for n, _ in self.bloques]
        self.dims = [s.shape[1] * L for s, (_, L) in zip(self.sig, self.bloques)]
        self.p = sum(self.dims)
        self.dev, self.chunk = dev, chunk
        self._G = {}

    def Z(self, a, b):
        cols = [s[a - L + 1:b].unfold(0, L, 1).reshape(b - a, -1) for s, (_, L) in zip(self.sig, self.bloques)]
        cols = [c if m is None else c * m[a:b, None] for c, m in zip(cols, self.mod)]
        return torch.cat(cols + [torch.ones(b - a, 1, dtype=torch.float64)], 1)

    def gram_tramo(self, v):
        if v not in self._G:
            a, b = TRAMOS[v]
            G = torch.zeros(self.p + 1, self.p + 1, dtype=torch.float64)
            r = torch.zeros(self.p + 1, 8, dtype=torch.float64)
            for s in range(a + self.Lmax - 1, b, self.chunk):
                e = min(b, s + self.chunk)
                Z = self.Z(s, e).to(self.dev)
                G += (Z.T @ Z).cpu(); r += (Z.T @ Y[s:e].to(self.dev)).cpu()
            self._G[v] = (G, r, b - a - self.Lmax + 1)
        return self._G[v]

    def ajustar(self, fold, lam, guardar_grams=True):
        """lam: escalar o lista (una por bloque), relativa al nº de filas (λ/N')."""
        G = torch.zeros(self.p + 1, self.p + 1, dtype=torch.float64); r = torch.zeros(self.p + 1, 8, dtype=torch.float64); N = 0
        for v in range(5):
            if v == fold: continue
            g, rr, n = self.gram_tramo(v)
            G += g; r += rr; N += n
            if not guardar_grams: del self._G[v]
        lams = lam if isinstance(lam, (list, tuple)) else [lam] * len(self.bloques)
        pen = torch.cat([torch.full((d,), float(l) * N, dtype=torch.float64) for d, l in zip(self.dims, lams)] + [torch.zeros(1, dtype=torch.float64)])
        G.diagonal().add_(pen)
        return torch.linalg.solve(G, r)

    def predecir(self, W, v):
        a, b = TRAMOS[v]
        out = []
        for s in range(a + self.Lmax - 1, b, self.chunk):
            e = min(b, s + self.chunk)
            out.append((self.Z(s, e).to(self.dev) @ W.to(self.dev)).cpu())
        return torch.cat(out).numpy()

    def cv(self, lam, folds=range(5), guardar_grams=True):
        """NMSE por fold: array (len(folds), 8)."""
        return np.array([nmse_tramo(v, self.predecir(self.ajustar(v, lam, guardar_grams), v), self.Lmax) for v in folds])

    def _resolver(self, G, r, N, lam):
        lams = lam if isinstance(lam, (list, tuple)) else [lam] * len(self.bloques)
        pen = torch.cat([torch.full((d,), float(l) * N, dtype=torch.float64) for d, l in zip(self.dims, lams)] + [torch.zeros(1, dtype=torch.float64)])
        A = G.clone(); A.diagonal().add_(pen)
        return torch.linalg.solve(A, r)

    def cv_multi(self, lams, folds=range(5)):
        """CV para varias λ con poca memoria (Gram total menos el del tramo de validación).
        Devuelve {índice de λ: array (len(folds), 8)}."""
        Gt = torch.zeros(self.p + 1, self.p + 1, dtype=torch.float64); rt = torch.zeros(self.p + 1, 8, dtype=torch.float64); Nt = 0
        grande = self.p > 9500
        for v in range(5):
            g, rr, n = self.gram_tramo(v); Gt += g; rt += rr; Nt += n
            if grande: del self._G[v]
        res = {i: [] for i in range(len(lams))}
        for v in folds:
            g, rr, n = self.gram_tramo(v)
            Gf, rf = Gt - g, rt - rr
            if grande: del self._G[v]
            for i, lam in enumerate(lams):
                res[i].append(nmse_tramo(v, self.predecir(self._resolver(Gf, rf, Nt - n, lam), v), self.Lmax))
            del Gf
        return {i: np.array(m) for i, m in res.items()}

    def fold_multi(self, fold, lams):
        """Un solo fold y varias λ con un único Gram acumulado. Devuelve lista de (W, nmse (8,))."""
        G = torch.zeros(self.p + 1, self.p + 1, dtype=torch.float64); r = torch.zeros(self.p + 1, 8, dtype=torch.float64); N = 0
        for v in range(5):
            if v == fold: continue
            g, rr, n = self.gram_tramo(v); G += g; r += rr; N += n
            if self.p > 9500: del self._G[v]
        out = []
        for lam in lams:
            W = self._resolver(G, r, N, lam)
            out.append((W, nmse_tramo(fold, self.predecir(W, fold), self.Lmax)))
        return out

    def pesos_conv(self, W):
        """Lista de (nombre_feat, L, peso (8, C, L) float32) y sesgo (8,) para congelar el modelo en una red."""
        out, i = [], 0
        for (n, L), s, d in zip(self.bloques, self.sig, self.dims):
            C = s.shape[1]
            out.append((n, L, W[i:i + d].reshape(C, L, 8).permute(2, 0, 1).contiguous().float()))
            i += d
        return out, W[-1].float()


def resumen_cv(M):
    """M: (folds, 8) -> media sobre salidas por fold, media y EE entre folds."""
    f = M.mean(1)
    return f.mean(), (f.std(ddof=1) / np.sqrt(len(f)) if len(f) > 1 else float("nan")), f


class Crono:
    def __init__(self): self.t = time.time()
    def __call__(self): return round(time.time() - self.t, 1)
