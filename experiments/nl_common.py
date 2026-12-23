"""Common base of the nonlinear models (section 5 of the notebook), with the configuration fixed in section 4.9.

- 12 inputs, memory of 300 samples and 118 lags per input (0–63 one by one, 64–127 two by two, 128–299 eight by eight).
- Only the first 100 000 samples (T1..T5) are loaded. The test block (T6) is NEVER read.
- Same instants as the notebook: in each block [a, b), n ≥ a + 300, both to train and to validate.
- Reference: Ridge_nu (Ridge on the binned features, λ = 1e-3), reproduced here in closed form.
- Results in nonlinear.csv: one row per model × fold × seed.
"""
import copy, csv, json, math, os, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

ROOT = Path(__file__).resolve().parent
NT, FS, L, M_MAX = 100_000, 2000, 300, 300
S_SEL = [0, 1, 2, 3, 5, 8, 9, 10, 11, 12, 13, 16]            # 01 02 03 04 06 09 10 11 12 15 16 19
SCH = [(64, 1), (128, 2), (300, 8)]                          # [(upto, size), ...]
LAM_NU = 1e-3
BLOCKS = [(20_000 * v, 20_000 * (v + 1)) for v in range(5)]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CSV = ROOT / "nonlinear.csv"
N_IN, Q = len(S_SEL), 8

_d = np.load(ROOT.parent / "audio_data.npz", allow_pickle=True)
ref = _d["ref"][:NT][:, S_SEL].astype(np.float64)
mic = _d["mic"][:NT].astype(np.float64)
del _d
assert len(ref) == NT
MX, SX, SY = ref.mean(0), ref.std(0), mic.std(0)
X = torch.tensor((ref - MX) / SX)                            # (N, 12) float64, fixed location and scale
Y = torch.tensor(mic / SY)                                   # (N, 8)  float64 (mean ≈ 0, the model has a bias)


def bin_starts(scheme):
    init, a = [], 0
    for upto, size in scheme:
        init += list(range(a, upto, size)); a = upto
    return np.array(init)


START = bin_starts(SCH); END = np.r_[START[1:], L]; K = len(START); P = K * N_IN   # 118 bins, 1416 features


def blks(xc):
    """Binned features of a signal (N, C): z[n, b·C + i] = Σ_{τ in bin b} x_i[n − τ].
    Valid for n ≥ L − 1. The previous ones are left at zero."""
    c = torch.cat([torch.zeros(1, xc.shape[1], dtype=xc.dtype, device=xc.device), xc.cumsum(0)])   # c[k] = Σ_{m<k} x[m]
    n = torch.arange(L - 1, xc.shape[0], device=xc.device)
    z = torch.zeros(xc.shape[0], K, xc.shape[1], dtype=xc.dtype, device=xc.device)
    for b in range(K):
        z[L - 1:, b] = c[n - int(START[b]) + 1] - c[n - int(END[b]) + 1]
    return z.reshape(xc.shape[0], -1)


Z = blks(X)                                               # (N, 1416) float64
ROWS = [np.arange(a + M_MAX, b) for a, b in BLOCKS]         # valid instants of each block


def nmse_db(y, yh):
    return 10 * np.log10(((y - yh) ** 2).sum(0) / (y ** 2).sum(0))


def nmse_fold(v, yh_std):
    """NMSE (8,) in the original scale of block v. yh_std (in units of SY) covers ROWS[v]."""
    return nmse_db(mic[ROWS[v]], np.asarray(yh_std, dtype=np.float64) * SY)


# ───────────────────────── Ridge in closed form (same convention as the notebook) ─────────────────────────
def gram(F, rows, Yt=Y, piece=4000):
    """(F̃ᵀF̃, F̃ᵀY, no. of rows) with F̃ = [F 1], accumulated on GPU in double precision."""
    p = F.shape[1]
    G = torch.zeros(p + 1, p + 1, dtype=torch.float64, device=DEV); r = torch.zeros(p + 1, Yt.shape[1], dtype=torch.float64, device=DEV)
    for s in range(0, len(rows), piece):
        i = torch.as_tensor(rows[s:s + piece])
        f = torch.cat([F[i].to(DEV).double(), torch.ones(len(i), 1, dtype=torch.float64, device=DEV)], 1)
        G += f.T @ f; r += f.T @ Yt[i].to(DEV)
    return G.cpu(), r.cpu(), len(rows)


def ridge(G, r, N, lam):
    """Ridge on features standardised with the moments of the Gram: W_s = (R + ΛI)⁻¹ r_s. `lam` is a scalar
    or a vector (one λ per feature). Returns W̃ (p + 1, Q) in the scale of F, with the bias in the last row."""
    mu, my = G[:-1, -1] / N, r[-1] / N
    C = G[:-1, :-1] / N - torch.outer(mu, mu); sd = C.diagonal().clamp_min(1e-30).sqrt()
    R = C / torch.outer(sd, sd); rs = (r[:-1] / N - torch.outer(mu, my)) / sd[:, None]
    lam = torch.as_tensor(lam, dtype=torch.float64) * torch.ones(len(sd), dtype=torch.float64)
    W = torch.linalg.solve((R + torch.diag(lam)).to(DEV), rs.to(DEV)).cpu() / sd[:, None]
    return torch.cat([W, (my - mu @ W)[None]])


def predict_linear(F, W, rows, piece=8000):
    return torch.cat([F[torch.as_tensor(rows[s:s + piece])].double() @ W[:-1] + W[-1] for s in range(0, len(rows), piece)]).numpy()


_GZ = {}


def gram_Z(v):
    if v not in _GZ: _GZ[v] = gram(Z, ROWS[v])
    return _GZ[v]


def sum_grams(gs):
    return sum(g[0] for g in gs), sum(g[1] for g in gs), sum(g[2] for g in gs)


_NU = {}


def ridge_nu(fold):
    """Ridge_nu of the fold: (W̃ (1417, 8) on Z and in units of SY, validation NMSE (8,))."""
    if fold not in _NU:
        W = ridge(*sum_grams([gram_Z(v) for v in range(5) if v != fold]), LAM_NU)
        _NU[fold] = (W, nmse_fold(fold, predict_linear(Z, W, ROWS[fold])))
    return _NU[fold]


# ───────────────────────── registry ─────────────────────────
FIELDS = ["family", "model", "hp", "fold", "seed", "nmse", "nmse_ref", "gain", "params", "ops", "steps", "time_s", "per_output"]


def register(**row):
    row = {k: row.get(k, "") for k in FIELDS}
    for k in ("nmse", "nmse_ref", "gain"):
        if row[k] != "": row[k] = round(float(row[k]), 4)
    if not isinstance(row["hp"], str): row["hp"] = json.dumps(row["hp"], ensure_ascii=False)
    if not isinstance(row["per_output"], str): row["per_output"] = json.dumps([round(float(t), 3) for t in row["per_output"]])
    new = not CSV.exists()
    with open(CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        w.writerow(row)


def register_cv(family, model, hp, cv, params, ops, folds=range(5), seed="", elapsed=""):
    """Registers a closed-form model: cv (len(folds), 8)."""
    for v, c in zip(folds, cv):
        ref_v = ridge_nu(v)[1].mean()
        register(family=family, model=model, hp=hp, fold=v, seed=seed, nmse=c.mean(), nmse_ref=ref_v,
                  gain=ref_v - c.mean(), params=params, ops=ops, time_s=elapsed, per_output=c)
    f = np.asarray(cv).mean(1); g = np.array([ridge_nu(v)[1].mean() for v in folds]) - f
    se = lambda u: u.std(ddof=1) / np.sqrt(len(u)) if len(u) > 1 else float("nan")
    print(f"==> {model}: {f.mean():.3f} ± {se(f):.3f} dB | gain {g.mean():+.3f} ± {se(g):.3f} | {params} params", flush=True)


# ───────────────────────── networks ─────────────────────────
ZM, ZS = Z[np.concatenate(ROWS)].mean(0), Z[np.concatenate(ROWS)].std(0)
Zg = ((Z - ZM) / ZS).float().to(DEV)                         # (N, 1416) standardised with fixed constants
Xg = X.float().T.contiguous().to(DEV)                        # (12, N)
Yg = Y.float().to(DEV)                                       # (N, 8)
_AR = torch.arange(-(L - 1), 1, device=DEV)


def window(idx):
    """Causal windows (B, 12, 300): x[n − 299 .. n]."""
    return Xg[:, idx[:, None] + _AR].permute(1, 0, 2)


N_INT = 3000                                                 # inner block for early stopping: end of each training block
_GI, _CTX = {}, {}


def context(fold, inner):
    """What a network can take from the linear fit of its training set: W of Ridge_nu (in units of Zg) and the
    whitening matrix of the features. With inner = True the inner early-stopping block is excluded."""
    if (fold, inner) not in _CTX:
        gs = [gram_Z(v) for v in range(5) if v != fold]
        if inner:
            for v in range(5):
                if v != fold and v not in _GI: _GI[v] = gram(Z, ROWS[v][-N_INT:])
            gs = [tuple(a - b for a, b in zip(gram_Z(v), _GI[v])) for v in range(5) if v != fold]
        G, r, N = sum_grams(gs); W = ridge(G, r, N, LAM_NU)
        mu = G[:-1, -1] / N; C = G[:-1, :-1] / N - torch.outer(mu, mu); sd = C.diagonal().sqrt()
        ev, V = torch.linalg.eigh((C / torch.outer(sd, sd)).to(DEV)); ev, V = ev.cpu(), V.cpu()
        T = V / (ev.clamp_min(0) + LAM_NU).sqrt()                                  # z_white = ((z − mu) / sd) T
        A = (ZS / sd)[:, None] * T; c = ((ZM - mu) / sd) @ T                       # on Zg: z_white = Zg A + c
        _CTX[(fold, inner)] = dict(Wz=(W[:-1] * ZS[:, None]).T.float(), bz=(W[-1] + ZM @ W[:-1]).float(), A=A.float(), c=c.float())
    return _CTX[(fold, inner)]


class Linear(nn.Module):
    """Linear path on the binned features, initialised at Ridge_nu."""
    def __init__(self, ctx):
        super().__init__()
        self.f = nn.Linear(P, Q)
        with torch.no_grad(): self.f.weight.copy_(ctx["Wz"]); self.f.bias.copy_(ctx["bz"])
    def forward(self, z): return self.f(z)
    ops = P * Q


class Net(nn.Module):
    """ŷ[n] = linear(z[n]) + core(·). The core receives z[n] (uses = 'z') or the window x[n−299..n] (uses = 'x').
    With a linear path, the core must start with zero output: at step 0 the model is Ridge_nu."""
    def __init__(self, core, ctx=None):
        super().__init__()
        self.core, self.lin = core, (Linear(ctx) if ctx is not None else None)
    def forward(self, idx, Zs=None, Xs=None):
        z = (Zg if Zs is None else Zs)[idx]
        e = z if self.core.uses == "z" else (window(idx) if Xs is None else Xs[:, idx[:, None] + _AR].permute(1, 0, 2))
        y = self.core(e)
        return y if self.lin is None else y + self.lin(z)
    @property
    def ops(self): return self.core.ops + (Linear.ops if self.lin is not None else 0)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def is_causal(net):
    """ŷ[n] does not change when perturbing x[m] with m > n or m ≤ n − 300 (declared memory)."""
    net.eval(); g = torch.Generator().manual_seed(0)
    xb = torch.randn(1200, N_IN, generator=g, dtype=torch.float64); n = 700
    def out_data(xp):
        zs = ((blks(xp) - ZM) / ZS).float().to(DEV)
        return net(torch.tensor([n], device=DEV), zs, xp.float().T.contiguous().to(DEV))
    x2 = xb.clone(); x2[n + 1:] += 1.0
    x3 = xb.clone(); x3[:n - L + 1] += 1.0
    x4 = xb.clone(); x4[n - L + 1] += 1.0                      # control: the last lag must have an effect
    y = out_data(xb)
    return bool(torch.allclose(out_data(x2), y, atol=1e-4) and torch.allclose(out_data(x3), y, atol=1e-4)), bool(not torch.allclose(out_data(x4), y, atol=1e-7))


@torch.no_grad()
def predict_out(net, rows, piece=2048):
    net.eval()
    return torch.cat([net(torch.as_tensor(rows[s:s + piece], device=DEV)).float() for s in range(0, len(rows), piece)])


def train_net(factory, *, family, model, hp=None, fold=4, seed=0, lr=1e-3, wd=1e-4, lr_lin=0.1, bs=512, steps=6000,
             eval_every=100, patience=10, clip=1.0, warmup=50, verbose=True, save_to=None):
    """Trains `factory(ctx)` on the blocks ≠ fold, in two phases:
      1. without the inner block (the last N_INT samples of each training block), which decides the no. of steps,
      2. from scratch on the whole training set, for that no. of steps.
    The validation block takes no part in any decision: it is evaluated only once, at the end."""
    steps = min(steps, int(os.environ.get("STEPS_MAX", steps)))
    rows_tr = [np.concatenate([ROWS[v][:-N_INT] for v in range(5) if v != fold]), np.concatenate([ROWS[v] for v in range(5) if v != fold])]
    iv = np.concatenate([ROWS[v][-N_INT:] for v in range(5) if v != fold]); y_iv = Yg[torch.as_tensor(iv, device=DEV)]
    t0 = time.time(); best_step = 0
    for phase in (1, 2):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        net = factory(context(fold, inner=(phase == 1))).to(DEV)
        if phase == 2 and best_step == 0: break
        tr = rows_tr[phase - 1]; tr_g = torch.as_tensor(tr, device=DEV)
        inner = lambda: float(((predict_out(net, iv) - y_iv) ** 2).mean())
        p_lin = list(net.lin.parameters()) if net.lin is not None else []
        p_core = [p for p in net.core.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": p_core, "lr": lr, "weight_decay": wd}] + ([{"params": p_lin, "lr": lr * lr_lin, "weight_decay": 0.0}] if p_lin else []))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
        if phase == 1:
            best, bad = inner(), 0; e0 = best
            if verbose: print(f"[{model} f{fold} s{seed}] params={n_params(net)} causal={is_causal(net)} inner step 0: {10*math.log10(best):.2f} dB", flush=True)
        step, accum, cap = 0, 0.0, (steps if phase == 1 else best_step)
        while step < cap:
            net.train()
            idx = tr_g[torch.as_tensor(rng.integers(0, len(tr), bs), device=DEV)]
            loss = ((net(idx) - Yg[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            if clip: nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step(); sched.step(); step += 1; accum += loss.item()
            if phase == 1 and (step % eval_every == 0 or step == steps):
                e = inner()
                if e < best * (1 - 1e-4): best, best_step, bad = e, step, 0
                else: bad += 1
                if verbose: print(f"   step {step:5d} train {10*math.log10(accum/eval_every):6.2f}  inner {10*math.log10(e):6.2f}  best @{best_step} ({time.time()-t0:.0f}s)", flush=True)
                accum = 0.0
                if bad >= patience: break
        if phase == 1: steps_f1, gain_int = step, 10 * math.log10(e0 / best)
    v = nmse_fold(fold, predict_out(net, ROWS[fold]).cpu().numpy()); ref_v = ridge_nu(fold)[1].mean()
    register(family=family, model=model, hp=dict(hp or {}, gain_inner=round(gain_int, 3)), fold=fold, seed=seed, nmse=v.mean(), nmse_ref=ref_v,
              gain=ref_v - v.mean(), params=n_params(net), ops=net.ops, steps=f"{best_step}/{steps_f1}", time_s=round(time.time() - t0), per_output=v)
    if save_to: torch.save(net.state_dict(), ROOT / "weights" / f"{save_to}_f{fold}_s{seed}.pt")
    print(f"==> {model} f{fold} s{seed}: {v.mean():.3f} dB (Ridge_nu {ref_v:.3f}, gain {ref_v - v.mean():+.3f}) | step {best_step}/{steps_f1} | "
          f"inner {gain_int:+.3f} dB | {n_params(net)} params | {time.time()-t0:.0f}s", flush=True)
    return v


if __name__ == "__main__":
    cv = np.array([ridge_nu(v)[1] for v in range(5)]); f = cv.mean(1)
    print("Ridge_nu by fold:", np.round(f, 4), f"mean {f.mean():.4f} ± {f.std(ddof=1)/np.sqrt(5):.4f} (notebook: -9.817 ± 0.283)")
    np.save(ROOT / "weights" / "cv_Ridge_nu.npy", cv)
