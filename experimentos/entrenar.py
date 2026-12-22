"""Bucle común de entrenamiento de redes causales (GPU) y piezas compartidas.

Convenio: un modelo recibe x (B, 18, T) estandarizado y devuelve (B, 8, T - L + 1), con L = model.L la
memoria declarada: la salida j corresponde al instante j + L - 1 y solo depende de x[j : j + L].
"""
import copy, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from comun import *

FOLDS = [int(f) for f in os.environ.get("FOLDS", "4").split(",")]   # folds de cribado
IDX = [int(k) for k in os.environ.get("IDX", "").split(",") if k]   # subconjunto de configuraciones, en ese orden
Xg = X.float().T.contiguous().to(DEV)      # (18, N)
Yg = Y.float().T.contiguous().to(DEV)      # (8, N)


class Ref(nn.Module):
    """Modelo lineal en características (Ridge / Hammerstein) congelado, cargado de pesos/…pt."""
    def __init__(self, nombre="Ridge", L=256, fold=4):
        super().__init__()
        d = torch.load(RAIZ / "pesos" / f"{nombre}_L{L}_f{fold}.pt")
        lin = Lineal(d["bloques"])
        ws, b = lin.pesos_conv(d["W"])
        self.nombres = [n for n, _, _ in ws]; self.Ls = [l for _, l, _ in ws]
        for i, (_, _, w) in enumerate(ws): self.register_buffer(f"w{i}", w)
        self.register_buffer("b", b)
        self.L = max(self.Ls)

    def forward(self, x):
        y = 0
        for i, (n, l) in enumerate(zip(self.nombres, self.Ls)):
            y = y + F.conv1d(feat_torch(n, x), getattr(self, f"w{i}"))[..., self.L - l:]
        return y + self.b[None, :, None]


class Residual(nn.Module):
    """ŷ = ref(x) + red(x); la red debe inicializar su salida a cero (prop. 6.4 de la guía)."""
    def __init__(self, ref, red):
        super().__init__()
        self.ref, self.red = ref, red
        self.L = max(ref.L, red.L)

    def forward(self, x):
        a, b = self.ref(x), self.red(x)
        return a[..., self.L - self.ref.L:] + b[..., self.L - self.red.L:]


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def predecir_tramo(model, v, trozo=8192):
    a, b = TRAMOS[v]; L = model.L
    model.eval(); out = []
    for s in range(a + L - 1, b, trozo):
        e = min(b, s + trozo)
        out.append(model(Xg[None, :, s - L + 1:e])[0].T.float().cpu())
    return torch.cat(out).numpy()


def evaluar(model, v):
    return nmse_tramo(v, predecir_tramo(model, v), model.L)


@torch.no_grad()
def es_causal(model, T=None):
    """Comprueba causalidad y memoria declarada: ŷ[n] solo depende de x[n-L+1 .. n]."""
    model.eval(); L = model.L; T = T or (L + 300)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 18, T, generator=g).to(DEV)
    y = model(x); n = L - 1 + 150            # instante a comprobar -> índice de salida 150
    x2 = x.clone(); x2[..., n + 1:] += 1.0   # futuro
    x3 = x.clone(); x3[..., :n - L + 1] += 1.0  # pasado más allá de la memoria
    ok_f = torch.allclose(model(x2)[..., 150], y[..., 150], atol=1e-4)
    ok_p = torch.allclose(model(x3)[..., 150], y[..., 150], atol=1e-4)
    return bool(ok_f and ok_p)


def entrenar(model, *, familia, modelo, hp=None, fold=4, lr=1e-3, wd=0.0, bs=32, tw=512, pasos=6000,
             eval_cada=200, paciencia=8, semilla=0, clip=1.0, warmup=100, nmse_ref=None, perdida=None,
             verbose=True, registrar_fila=True, post_paso=None):
    """Entrena en los tramos != fold y valida en el tramo `fold` cada `eval_cada` pasos (parada temprana).
    Devuelve dict con el mejor NMSE de validación (incluido el paso 0)."""
    torch.manual_seed(semilla); rng = np.random.default_rng(semilla)
    pasos = min(pasos, int(os.environ.get("PASOS_MAX", pasos))); paciencia = int(os.environ.get("PACIENCIA", paciencia))
    model = model.to(DEV); L = model.L
    ps = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / pasos))))
    tr = [t for v, t in enumerate(TRAMOS) if v != fold]
    ar = torch.arange(tw + L - 1, device=DEV)
    t0 = time.time()
    v0 = evaluar(model, fold); mejor, mejor_v, mejor_paso, malas = v0.mean(), v0, 0, 0
    estado = copy.deepcopy(model.state_dict())
    if verbose: print(f"[{modelo}] params={n_params(model)} causal={es_causal(model)} paso 0: {mejor:.2f} dB", flush=True)
    paso, acum = 0, 0.0
    while paso < pasos:
        model.train()
        ts = rng.integers(0, len(tr), bs)
        st = np.array([rng.integers(tr[t][0], tr[t][1] - (tw + L - 1) + 1) for t in ts])
        idx = torch.as_tensor(st, device=DEV)[:, None] + ar            # (B, T)
        xb = Xg[:, idx].permute(1, 0, 2); yb = Yg[:, idx[:, L - 1:]].permute(1, 0, 2)
        yh = model(xb)
        loss = ((yh - yb) ** 2).mean() if perdida is None else perdida(yh, yb)
        opt.zero_grad(set_to_none=True); loss.backward()
        if clip: nn.utils.clip_grad_norm_(ps, clip)
        opt.step(); sched.step(); paso += 1; acum += loss.item()
        if post_paso is not None: post_paso(model, paso)
        if paso % eval_cada == 0 or paso == pasos:
            v = evaluar(model, fold)
            if v.mean() < mejor - 1e-3:
                mejor, mejor_v, mejor_paso, malas = v.mean(), v, paso, 0
                estado = copy.deepcopy(model.state_dict())
            else:
                malas += 1
            if verbose: print(f"   paso {paso:5d} train {10*math.log10(acum/eval_cada):6.2f} dB  val {v.mean():6.2f}  mejor {mejor:6.2f} @{mejor_paso} ({time.time()-t0:.0f}s)", flush=True)
            acum = 0.0
            if malas >= paciencia: break
    model.load_state_dict(estado)
    out = dict(nmse=float(mejor), por_salida=mejor_v, paso=mejor_paso, pasos=paso, params=n_params(model), tiempo_s=round(time.time() - t0))
    if registrar_fila:
        registrar(familia=familia, modelo=modelo, hp=hp or {}, L=L, fold=fold, semilla=semilla, nmse=mejor,
                  nmse_ref="" if nmse_ref is None else nmse_ref, ganancia="" if nmse_ref is None else nmse_ref - mejor,
                  params=out["params"], pasos=f"{mejor_paso}/{paso}", tiempo_s=out["tiempo_s"], por_salida=mejor_v)
    print(f"==> {modelo}: {mejor:.2f} dB" + (f" (ref {nmse_ref:.2f}, ganancia {nmse_ref-mejor:+.2f})" if nmse_ref is not None else "") +
          f" | paso {mejor_paso}/{paso} | {out['params']} params | {out['tiempo_s']}s", flush=True)
    return out
