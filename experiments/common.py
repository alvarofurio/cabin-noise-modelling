"""Common utilities of the exploration of nonlinear models.

- Only the first 100 000 samples (T1..T5) are loaded. The test block (T6) is NEVER read.
- Signals standardised with fixed constants computed on T1..T5 (location and scale only).
- Folds by blocks of 10 s: fold v validates on block v and trains on the other four.
  The first Lmax-1 rows of each block are discarded (there is no complete context).
- Models linear in the features (Ridge, Hammerstein, reduced Volterra...) solved
  in closed form from Gram matrices per block (one Gram serves the 5 folds and all λ).
"""
import csv, json, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
NT = 100_000                                   # end of T5, from here on it is test
_d = np.load(ROOT.parent / "audio_data.npz", allow_pickle=True)
ref = _d["ref"][:NT].astype(np.float64)
mic = _d["mic"][:NT].astype(np.float64)
del _d
MX, SX = ref.mean(0), ref.std(0)
MY, SY = mic.mean(0), mic.std(0)
X = torch.tensor((ref - MX) / SX)              # (N, 18) float64
Y = torch.tensor((mic - MY) / SY)              # (N, 8)  float64
BLOCKS = [(20_000 * v, 20_000 * (v + 1)) for v in range(5)]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CSV = ROOT / "results.csv"


def nmse_db(y, yh):
    return 10 * np.log10(((y - yh) ** 2).sum(0) / (y ** 2).sum(0))


def nmse_block(v, yh_std, Lmax):
    """NMSE (8,) in the original scale of block v. yh_std covers the rows [a+Lmax-1, b)."""
    a, b = BLOCKS[v]
    yh = np.asarray(yh_std, dtype=np.float64) * SY + MY
    return nmse_db(mic[a + Lmax - 1:b], yh)


def register(**row):
    """Adds a row to results.csv (creates the header if needed)."""
    fields = ["family", "model", "hp", "L", "fold", "seed", "nmse", "nmse_ref", "gain",
              "params", "steps", "time_s", "per_output"]
    row = {k: row.get(k, "") for k in fields}
    for k in ("nmse", "nmse_ref", "gain"):
        if row[k] != "": row[k] = round(float(row[k]), 3)
    if not isinstance(row["hp"], str): row["hp"] = json.dumps(row["hp"], ensure_ascii=False)
    if not isinstance(row["per_output"], str): row["per_output"] = json.dumps([round(float(t), 2) for t in row["per_output"]])
    new = not CSV.exists()
    with open(CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new: w.writeheader()
        w.writerow(row)


# ───────────────────────── static features per channel ─────────────────────────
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
    "exc2": lambda z: z - z.clamp(-2, 2),      # excess over ±2σ (symmetric hinge)
    "exc1": lambda z: z - z.clamp(-1, 1),
    "exc3": lambda z: z - z.clamp(-3, 3),
}
_cache_feat = {}


_MOD = {}


def register_mod(name, signal_in):
    """Modulator (N,) float64, standardised with T1..T5."""
    _MOD[name] = (signal_in - signal_in.mean()) / signal_in.std()


def register_fun(name, fun):
    _FUN[name] = fun


def feat(name):
    """Returns (signal (N, C) float64 standardised, mean, sd) of the feature."""
    if name not in _cache_feat:
        f = _FUN[name](X)
        m, s = f.mean(0), f.std(0)
        _cache_feat[name] = ((f - m) / s, m, s)
    return _cache_feat[name]


def feat_torch(name, xs):
    """Same feature for a tensor (B, C, T) already standardised (float32, on any device)."""
    _, m, s = feat(name)
    f = _FUN[name](xs)
    if f.shape[1] != m.numel():
        raise ValueError("channels")
    return (f - m.to(xs)[None, :, None]) / s.to(xs)[None, :, None]


# ───────────────────────── models linear in the features ─────────────────────────
class Linear:
    """ŷ[n] = Σ_blks Σ_c Σ_k W[b,c,k] f_b,c[n-L_b+1+k] + b0.  blks = [(feat_name, L), ...]."""

    def __init__(self, blks, dev="cpu", chunk=4000):
        self.blks = list(blks)
        self.Lmax = max(L for _, L in self.blks)
        # "feat@mod": the feature is multiplied by the slow modulator mod[n] (regime-dependent FIR)
        self.sig = [feat(n.split("@")[0])[0] for n, _ in self.blks]
        self.mod = [_MOD[n.split("@")[1]] if "@" in n else None for n, _ in self.blks]
        self.dims = [s.shape[1] * L for s, (_, L) in zip(self.sig, self.blks)]
        self.p = sum(self.dims)
        self.dev, self.chunk = dev, chunk
        self._G = {}

    def Z(self, a, b):
        cols = [s[a - L + 1:b].unfold(0, L, 1).reshape(b - a, -1) for s, (_, L) in zip(self.sig, self.blks)]
        cols = [c if m is None else c * m[a:b, None] for c, m in zip(cols, self.mod)]
        return torch.cat(cols + [torch.ones(b - a, 1, dtype=torch.float64)], 1)

    def gram_block(self, v):
        if v not in self._G:
            a, b = BLOCKS[v]
            G = torch.zeros(self.p + 1, self.p + 1, dtype=torch.float64)
            r = torch.zeros(self.p + 1, 8, dtype=torch.float64)
            for s in range(a + self.Lmax - 1, b, self.chunk):
                e = min(b, s + self.chunk)
                Z = self.Z(s, e).to(self.dev)
                G += (Z.T @ Z).cpu(); r += (Z.T @ Y[s:e].to(self.dev)).cpu()
            self._G[v] = (G, r, b - a - self.Lmax + 1)
        return self._G[v]

    def fit_model(self, fold, lam, save_grams=True):
        """lam: scalar or list (one per block), relative to the no. of rows (λ/N')."""
        G = torch.zeros(self.p + 1, self.p + 1, dtype=torch.float64); r = torch.zeros(self.p + 1, 8, dtype=torch.float64); N = 0
        for v in range(5):
            if v == fold: continue
            g, rr, n = self.gram_block(v)
            G += g; r += rr; N += n
            if not save_grams: del self._G[v]
        lams = lam if isinstance(lam, (list, tuple)) else [lam] * len(self.blks)
        pen = torch.cat([torch.full((d,), float(l) * N, dtype=torch.float64) for d, l in zip(self.dims, lams)] + [torch.zeros(1, dtype=torch.float64)])
        G.diagonal().add_(pen)
        return torch.linalg.solve(G, r)

    def predict_out(self, W, v):
        a, b = BLOCKS[v]
        out = []
        for s in range(a + self.Lmax - 1, b, self.chunk):
            e = min(b, s + self.chunk)
            out.append((self.Z(s, e).to(self.dev) @ W.to(self.dev)).cpu())
        return torch.cat(out).numpy()

    def cv(self, lam, folds=range(5), save_grams=True):
        """NMSE by fold: array (len(folds), 8)."""
        return np.array([nmse_block(v, self.predict_out(self.fit_model(v, lam, save_grams), v), self.Lmax) for v in folds])

    def _solve(self, G, r, N, lam):
        lams = lam if isinstance(lam, (list, tuple)) else [lam] * len(self.blks)
        pen = torch.cat([torch.full((d,), float(l) * N, dtype=torch.float64) for d, l in zip(self.dims, lams)] + [torch.zeros(1, dtype=torch.float64)])
        A = G.clone(); A.diagonal().add_(pen)
        return torch.linalg.solve(A, r)

    def cv_multi(self, lams, folds=range(5)):
        """CV for several λ with little memory (total Gram minus that of the validation block).
        Returns {λ index: array (len(folds), 8)}."""
        Gt = torch.zeros(self.p + 1, self.p + 1, dtype=torch.float64); rt = torch.zeros(self.p + 1, 8, dtype=torch.float64); Nt = 0
        large = self.p > 9500
        for v in range(5):
            g, rr, n = self.gram_block(v); Gt += g; rt += rr; Nt += n
            if large: del self._G[v]
        res = {i: [] for i in range(len(lams))}
        for v in folds:
            g, rr, n = self.gram_block(v)
            Gf, rf = Gt - g, rt - rr
            if large: del self._G[v]
            for i, lam in enumerate(lams):
                res[i].append(nmse_block(v, self.predict_out(self._solve(Gf, rf, Nt - n, lam), v), self.Lmax))
            del Gf
        return {i: np.array(m) for i, m in res.items()}

    def fold_multi(self, fold, lams):
        """A single fold and several λ with a single accumulated Gram. Returns a list of (W, nmse (8,))."""
        G = torch.zeros(self.p + 1, self.p + 1, dtype=torch.float64); r = torch.zeros(self.p + 1, 8, dtype=torch.float64); N = 0
        for v in range(5):
            if v == fold: continue
            g, rr, n = self.gram_block(v); G += g; r += rr; N += n
            if self.p > 9500: del self._G[v]
        out = []
        for lam in lams:
            W = self._solve(G, r, N, lam)
            out.append((W, nmse_block(fold, self.predict_out(W, fold), self.Lmax)))
        return out

    def conv_weights(self, W):
        """List of (feat_name, L, weight (8, C, L) float32) and bias (8,) to freeze the model in a network."""
        out, i = [], 0
        for (n, L), s, d in zip(self.blks, self.sig, self.dims):
            C = s.shape[1]
            out.append((n, L, W[i:i + d].reshape(C, L, 8).permute(2, 0, 1).contiguous().float()))
            i += d
        return out, W[-1].float()


def summary_cv(M):
    """M: (folds, 8) -> mean over outputs by fold, mean and SE across folds."""
    f = M.mean(1)
    return f.mean(), (f.std(ddof=1) / np.sqrt(len(f)) if len(f) > 1 else float("nan")), f


class Timer:
    def __init__(self): self.t = time.time()
    def __call__(self): return round(time.time() - self.t, 1)
