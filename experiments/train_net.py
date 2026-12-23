"""Common training loop of causal networks (GPU) and shared pieces.

Convention: a model receives standardised x (B, 18, T) and returns (B, 8, T - L + 1), with L = model.L the
declared memory: output j corresponds to instant j + L - 1 and depends only on x[j : j + L].
"""
import copy, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import *

FOLDS = [int(f) for f in os.environ.get("FOLDS", "4").split(",")]   # screening folds
IDX = [int(k) for k in os.environ.get("IDX", "").split(",") if k]   # subset of configurations, in that order
Xg = X.float().T.contiguous().to(DEV)      # (18, N)
Yg = Y.float().T.contiguous().to(DEV)      # (8, N)


class Ref(nn.Module):
    """Frozen model linear in the features (Ridge / Hammerstein), loaded from weights/…pt."""
    def __init__(self, name="Ridge", L=256, fold=4):
        super().__init__()
        d = torch.load(ROOT / "weights" / f"{name}_L{L}_f{fold}.pt")
        lin = Linear(d["blocks"])
        ws, b = lin.conv_weights(d["W"])
        self.names = [n for n, _, _ in ws]; self.Ls = [l for _, l, _ in ws]
        for i, (_, _, w) in enumerate(ws): self.register_buffer(f"w{i}", w)
        self.register_buffer("b", b)
        self.L = max(self.Ls)

    def forward(self, x):
        y = 0
        for i, (n, l) in enumerate(zip(self.names, self.Ls)):
            y = y + F.conv1d(feat_torch(n, x), getattr(self, f"w{i}"))[..., self.L - l:]
        return y + self.b[None, :, None]


class Residual(nn.Module):
    """ŷ = ref(x) + net(x). The network must initialise its output at zero."""
    def __init__(self, ref, subnet):
        super().__init__()
        self.ref, self.subnet = ref, subnet
        self.L = max(ref.L, subnet.L)

    def forward(self, x):
        a, b = self.ref(x), self.subnet(x)
        return a[..., self.L - self.ref.L:] + b[..., self.L - self.subnet.L:]


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def predict_block(net, v, piece=8192):
    a, b = BLOCKS[v]; L = net.L
    net.eval(); out = []
    for s in range(a + L - 1, b, piece):
        e = min(b, s + piece)
        out.append(net(Xg[None, :, s - L + 1:e])[0].T.float().cpu())
    return torch.cat(out).numpy()


def evaluate(net, v):
    return nmse_block(v, predict_block(net, v), net.L)


@torch.no_grad()
def is_causal(net, T=None):
    """Checks causality and declared memory: ŷ[n] depends only on x[n-L+1 .. n]."""
    net.eval(); L = net.L; T = T or (L + 300)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 18, T, generator=g).to(DEV)
    y = net(x); n = L - 1 + 150            # instant to check -> output index 150
    x2 = x.clone(); x2[..., n + 1:] += 1.0   # future
    x3 = x.clone(); x3[..., :n - L + 1] += 1.0  # past beyond the memory
    ok_f = torch.allclose(net(x2)[..., 150], y[..., 150], atol=1e-4)
    ok_p = torch.allclose(net(x3)[..., 150], y[..., 150], atol=1e-4)
    return bool(ok_f and ok_p)


def train_net(net, *, family, model, hp=None, fold=4, lr=1e-3, wd=0.0, bs=32, tw=512, steps=6000,
             eval_every=200, patience=8, seed=0, clip=1.0, warmup=100, nmse_ref=None, loss_fn=None,
             verbose=True, register_row=True, post_step=None):
    """Trains on the blocks != fold and validates on block `fold` every `eval_every` steps (early stopping).
    Returns a dict with the best validation NMSE (step 0 included)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    steps = min(steps, int(os.environ.get("STEPS_MAX", steps))); patience = int(os.environ.get("PATIENCE", patience))
    net = net.to(DEV); L = net.L
    ps = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    tr = [t for v, t in enumerate(BLOCKS) if v != fold]
    ar = torch.arange(tw + L - 1, device=DEV)
    t0 = time.time()
    v0 = evaluate(net, fold); best, best_v, best_step, bad = v0.mean(), v0, 0, 0
    state = copy.deepcopy(net.state_dict())
    if verbose: print(f"[{model}] params={n_params(net)} causal={is_causal(net)} step 0: {best:.2f} dB", flush=True)
    step, accum = 0, 0.0
    while step < steps:
        net.train()
        ts = rng.integers(0, len(tr), bs)
        st = np.array([rng.integers(tr[t][0], tr[t][1] - (tw + L - 1) + 1) for t in ts])
        idx = torch.as_tensor(st, device=DEV)[:, None] + ar            # (B, T)
        xb = Xg[:, idx].permute(1, 0, 2); yb = Yg[:, idx[:, L - 1:]].permute(1, 0, 2)
        yh = net(xb)
        loss = ((yh - yb) ** 2).mean() if loss_fn is None else loss_fn(yh, yb)
        opt.zero_grad(set_to_none=True); loss.backward()
        if clip: nn.utils.clip_grad_norm_(ps, clip)
        opt.step(); sched.step(); step += 1; accum += loss.item()
        if post_step is not None: post_step(net, step)
        if step % eval_every == 0 or step == steps:
            v = evaluate(net, fold)
            if v.mean() < best - 1e-3:
                best, best_v, best_step, bad = v.mean(), v, step, 0
                state = copy.deepcopy(net.state_dict())
            else:
                bad += 1
            if verbose: print(f"   step {step:5d} train {10*math.log10(accum/eval_every):6.2f} dB  val {v.mean():6.2f}  best {best:6.2f} @{best_step} ({time.time()-t0:.0f}s)", flush=True)
            accum = 0.0
            if bad >= patience: break
    net.load_state_dict(state)
    out = dict(nmse=float(best), per_output=best_v, step=best_step, steps=step, params=n_params(net), time_s=round(time.time() - t0))
    if register_row:
        register(family=family, model=model, hp=hp or {}, L=L, fold=fold, seed=seed, nmse=best,
                  nmse_ref="" if nmse_ref is None else nmse_ref, gain="" if nmse_ref is None else nmse_ref - best,
                  params=out["params"], steps=f"{best_step}/{step}", time_s=out["time_s"], per_output=best_v)
    print(f"==> {model}: {best:.2f} dB" + (f" best {nmse_ref:.2f}, gain {nmse_ref-best:+.2f})" if nmse_ref is not None else "") +
          f" | step {best_step}/{step} | {out['params']} params | {out['time_s']}s", flush=True)
    return out
