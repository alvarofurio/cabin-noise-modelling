"""Base común de los modelos no lineales (sección 5 del notebook), con la configuración fijada en la sección 4.9.

- 12 entradas, memoria de 300 muestras y 118 retardos por entrada (0–63 de 1 en 1, 64–127 de 2 en 2, 128–299 de 8 en 8).
- Solo se cargan las 100 000 primeras muestras (T1..T5). El tramo de test (T6) NUNCA se lee.
- Mismos instantes que el notebook: en cada tramo [a, b), n ≥ a + 300, tanto para entrenar como para validar.
- Referencia: Ridge_nu (Ridge sobre las características por bloques, λ = 1e-3), reproducido aquí en forma cerrada.
- Resultados en no_lineales.csv: una fila por modelo × fold × semilla.
"""
import copy, csv, json, math, os, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

RAIZ = Path(__file__).resolve().parent
NT, FS, L, M_MAX = 100_000, 2000, 300, 300
S_SEL = [0, 1, 2, 3, 5, 8, 9, 10, 11, 12, 13, 16]            # 01 02 03 04 06 09 10 11 12 15 16 19
ESQ = [(64, 1), (128, 2), (300, 8)]                          # [(hasta, tamaño), ...]
LAM_NU = 1e-3
TRAMOS = [(20_000 * v, 20_000 * (v + 1)) for v in range(5)]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CSV = RAIZ / "no_lineales.csv"
N_IN, Q = len(S_SEL), 8

_d = np.load(RAIZ.parent / "datos_audio.npz", allow_pickle=True)
ref = _d["ref"][:NT][:, S_SEL].astype(np.float64)
mic = _d["mic"][:NT].astype(np.float64)
del _d
assert len(ref) == NT
MX, SX, SY = ref.mean(0), ref.std(0), mic.std(0)
X = torch.tensor((ref - MX) / SX)                            # (N, 12) float64, posición y escala fijas
Y = torch.tensor(mic / SY)                                   # (N, 8)  float64 (media ≈ 0; el modelo lleva sesgo)


def inicios_bloques(esquema):
    ini, a = [], 0
    for hasta, tam in esquema:
        ini += list(range(a, hasta, tam)); a = hasta
    return np.array(ini)


INI = inicios_bloques(ESQ); FIN = np.r_[INI[1:], L]; K = len(INI); P = K * N_IN   # 118 bloques, 1416 características


def bloques(xc):
    """Características por bloques de una señal (N, C): z[n, b·C + i] = Σ_{τ en el bloque b} x_i[n − τ].
    Válidas para n ≥ L − 1; las anteriores se dejan a cero."""
    c = torch.cat([torch.zeros(1, xc.shape[1], dtype=xc.dtype, device=xc.device), xc.cumsum(0)])   # c[k] = Σ_{m<k} x[m]
    n = torch.arange(L - 1, xc.shape[0], device=xc.device)
    z = torch.zeros(xc.shape[0], K, xc.shape[1], dtype=xc.dtype, device=xc.device)
    for b in range(K):
        z[L - 1:, b] = c[n - int(INI[b]) + 1] - c[n - int(FIN[b]) + 1]
    return z.reshape(xc.shape[0], -1)


Z = bloques(X)                                               # (N, 1416) float64
FILAS = [np.arange(a + M_MAX, b) for a, b in TRAMOS]         # instantes válidos de cada tramo


def nmse_db(y, yh):
    return 10 * np.log10(((y - yh) ** 2).sum(0) / (y ** 2).sum(0))


def nmse_fold(v, yh_std):
    """NMSE (8,) en escala original del tramo v; yh_std (en unidades de SY) cubre FILAS[v]."""
    return nmse_db(mic[FILAS[v]], np.asarray(yh_std, dtype=np.float64) * SY)


# ───────────────────────── Ridge en forma cerrada (misma convención que el notebook) ─────────────────────────
def gram(F, filas, Yt=Y, trozo=4000):
    """(F̃ᵀF̃, F̃ᵀY, nº de filas) con F̃ = [F 1], acumulado en GPU en doble precisión."""
    p = F.shape[1]
    G = torch.zeros(p + 1, p + 1, dtype=torch.float64, device=DEV); r = torch.zeros(p + 1, Yt.shape[1], dtype=torch.float64, device=DEV)
    for s in range(0, len(filas), trozo):
        i = torch.as_tensor(filas[s:s + trozo])
        f = torch.cat([F[i].to(DEV).double(), torch.ones(len(i), 1, dtype=torch.float64, device=DEV)], 1)
        G += f.T @ f; r += f.T @ Yt[i].to(DEV)
    return G.cpu(), r.cpu(), len(filas)


def ridge(G, r, N, lam):
    """Ridge sobre características estandarizadas con los momentos de la Gram: W_s = (R + ΛI)⁻¹ r_s. `lam` es un escalar
    o un vector (una λ por característica). Devuelve W̃ (p + 1, Q) en la escala de F, con el sesgo en la última fila."""
    mu, my = G[:-1, -1] / N, r[-1] / N
    C = G[:-1, :-1] / N - torch.outer(mu, mu); sd = C.diagonal().clamp_min(1e-30).sqrt()
    R = C / torch.outer(sd, sd); rs = (r[:-1] / N - torch.outer(mu, my)) / sd[:, None]
    lam = torch.as_tensor(lam, dtype=torch.float64) * torch.ones(len(sd), dtype=torch.float64)
    W = torch.linalg.solve((R + torch.diag(lam)).to(DEV), rs.to(DEV)).cpu() / sd[:, None]
    return torch.cat([W, (my - mu @ W)[None]])


def predecir_lineal(F, W, filas, trozo=8000):
    return torch.cat([F[torch.as_tensor(filas[s:s + trozo])].double() @ W[:-1] + W[-1] for s in range(0, len(filas), trozo)]).numpy()


_GZ = {}


def gram_Z(v):
    if v not in _GZ: _GZ[v] = gram(Z, FILAS[v])
    return _GZ[v]


def suma_grams(gs):
    return sum(g[0] for g in gs), sum(g[1] for g in gs), sum(g[2] for g in gs)


_NU = {}


def ridge_nu(fold):
    """Ridge_nu del fold: (W̃ (1417, 8) sobre Z y en unidades de SY, NMSE (8,) de validación)."""
    if fold not in _NU:
        W = ridge(*suma_grams([gram_Z(v) for v in range(5) if v != fold]), LAM_NU)
        _NU[fold] = (W, nmse_fold(fold, predecir_lineal(Z, W, FILAS[fold])))
    return _NU[fold]


# ───────────────────────── registro ─────────────────────────
CAMPOS = ["familia", "modelo", "hp", "fold", "semilla", "nmse", "nmse_ref", "ganancia", "params", "ops", "pasos", "tiempo_s", "por_salida"]


def registrar(**fila):
    fila = {k: fila.get(k, "") for k in CAMPOS}
    for k in ("nmse", "nmse_ref", "ganancia"):
        if fila[k] != "": fila[k] = round(float(fila[k]), 4)
    if not isinstance(fila["hp"], str): fila["hp"] = json.dumps(fila["hp"], ensure_ascii=False)
    if not isinstance(fila["por_salida"], str): fila["por_salida"] = json.dumps([round(float(t), 3) for t in fila["por_salida"]])
    nuevo = not CSV.exists()
    with open(CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        if nuevo: w.writeheader()
        w.writerow(fila)


def registrar_cv(familia, modelo, hp, cv, params, ops, folds=range(5), semilla="", tiempo=""):
    """Registra un modelo en forma cerrada: cv (len(folds), 8)."""
    for v, c in zip(folds, cv):
        ref_v = ridge_nu(v)[1].mean()
        registrar(familia=familia, modelo=modelo, hp=hp, fold=v, semilla=semilla, nmse=c.mean(), nmse_ref=ref_v,
                  ganancia=ref_v - c.mean(), params=params, ops=ops, tiempo_s=tiempo, por_salida=c)
    f = np.asarray(cv).mean(1); g = np.array([ridge_nu(v)[1].mean() for v in folds]) - f
    ee = lambda u: u.std(ddof=1) / np.sqrt(len(u)) if len(u) > 1 else float("nan")
    print(f"==> {modelo}: {f.mean():.3f} ± {ee(f):.3f} dB | ganancia {g.mean():+.3f} ± {ee(g):.3f} | {params} params", flush=True)


# ───────────────────────── redes ─────────────────────────
ZM, ZS = Z[np.concatenate(FILAS)].mean(0), Z[np.concatenate(FILAS)].std(0)
Zg = ((Z - ZM) / ZS).float().to(DEV)                         # (N, 1416) estandarizada con constantes fijas
Xg = X.float().T.contiguous().to(DEV)                        # (12, N)
Yg = Y.float().to(DEV)                                       # (N, 8)
_AR = torch.arange(-(L - 1), 1, device=DEV)


def ventana(idx):
    """Ventanas causales (B, 12, 300): x[n − 299 .. n]."""
    return Xg[:, idx[:, None] + _AR].permute(1, 0, 2)


N_INT = 3000                                                 # bloque interno de parada temprana: final de cada tramo de entrenamiento
_GI, _CTX = {}, {}


def contexto(fold, interno):
    """Lo que una red puede tomar del ajuste lineal de su entrenamiento: W de Ridge_nu (en unidades de Zg) y la matriz
    de blanqueo de las características. Con interno = True se excluye el bloque interno de parada temprana."""
    if (fold, interno) not in _CTX:
        gs = [gram_Z(v) for v in range(5) if v != fold]
        if interno:
            for v in range(5):
                if v != fold and v not in _GI: _GI[v] = gram(Z, FILAS[v][-N_INT:])
            gs = [tuple(a - b for a, b in zip(gram_Z(v), _GI[v])) for v in range(5) if v != fold]
        G, r, N = suma_grams(gs); W = ridge(G, r, N, LAM_NU)
        mu = G[:-1, -1] / N; C = G[:-1, :-1] / N - torch.outer(mu, mu); sd = C.diagonal().sqrt()
        ev, V = torch.linalg.eigh((C / torch.outer(sd, sd)).to(DEV)); ev, V = ev.cpu(), V.cpu()
        T = V / (ev.clamp_min(0) + LAM_NU).sqrt()                                  # z_blanca = ((z − mu) / sd) T
        A = (ZS / sd)[:, None] * T; c = ((ZM - mu) / sd) @ T                       # sobre Zg: z_blanca = Zg A + c
        _CTX[(fold, interno)] = dict(Wz=(W[:-1] * ZS[:, None]).T.float(), bz=(W[-1] + ZM @ W[:-1]).float(), A=A.float(), c=c.float())
    return _CTX[(fold, interno)]


class Lineal(nn.Module):
    """Camino lineal sobre las características por bloques, inicializado en Ridge_nu."""
    def __init__(self, ctx):
        super().__init__()
        self.f = nn.Linear(P, Q)
        with torch.no_grad(): self.f.weight.copy_(ctx["Wz"]); self.f.bias.copy_(ctx["bz"])
    def forward(self, z): return self.f(z)
    ops = P * Q


class Red(nn.Module):
    """ŷ[n] = lineal(z[n]) + nucleo(·). El núcleo recibe z[n] (usa = 'z') o la ventana x[n−299..n] (usa = 'x').
    Con camino lineal, el núcleo debe empezar con salida nula: en el paso 0 el modelo es Ridge_nu."""
    def __init__(self, nucleo, ctx=None):
        super().__init__()
        self.nucleo, self.lin = nucleo, (Lineal(ctx) if ctx is not None else None)
    def forward(self, idx, Zs=None, Xs=None):
        z = (Zg if Zs is None else Zs)[idx]
        e = z if self.nucleo.usa == "z" else (ventana(idx) if Xs is None else Xs[:, idx[:, None] + _AR].permute(1, 0, 2))
        y = self.nucleo(e)
        return y if self.lin is None else y + self.lin(z)
    @property
    def ops(self): return self.nucleo.ops + (Lineal.ops if self.lin is not None else 0)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def es_causal(model):
    """ŷ[n] no cambia al perturbar x[m] con m > n ni con m ≤ n − 300 (memoria declarada)."""
    model.eval(); g = torch.Generator().manual_seed(0)
    xb = torch.randn(1200, N_IN, generator=g, dtype=torch.float64); n = 700
    def sal(xp):
        zs = ((bloques(xp) - ZM) / ZS).float().to(DEV)
        return model(torch.tensor([n], device=DEV), zs, xp.float().T.contiguous().to(DEV))
    x2 = xb.clone(); x2[n + 1:] += 1.0
    x3 = xb.clone(); x3[:n - L + 1] += 1.0
    x4 = xb.clone(); x4[n - L + 1] += 1.0                      # control: el último retardo sí debe influir
    y = sal(xb)
    return bool(torch.allclose(sal(x2), y, atol=1e-4) and torch.allclose(sal(x3), y, atol=1e-4)), bool(not torch.allclose(sal(x4), y, atol=1e-7))


@torch.no_grad()
def predecir(model, filas, trozo=2048):
    model.eval()
    return torch.cat([model(torch.as_tensor(filas[s:s + trozo], device=DEV)).float() for s in range(0, len(filas), trozo)])


def entrenar(fabrica, *, familia, modelo, hp=None, fold=4, semilla=0, lr=1e-3, wd=1e-4, lr_lin=0.1, bs=512, pasos=6000,
             eval_cada=100, paciencia=10, clip=1.0, warmup=50, verbose=True, guardar=None):
    """Entrena `fabrica(ctx)` con los tramos ≠ fold, en dos fases:
      1. sin el bloque interno (las últimas N_INT muestras de cada tramo de entrenamiento), que decide el nº de pasos;
      2. desde cero con todo el entrenamiento, ese nº de pasos.
    El tramo de validación no interviene en ninguna decisión: solo se evalúa una vez, al final."""
    pasos = min(pasos, int(os.environ.get("PASOS_MAX", pasos)))
    filas_tr = [np.concatenate([FILAS[v][:-N_INT] for v in range(5) if v != fold]), np.concatenate([FILAS[v] for v in range(5) if v != fold])]
    iv = np.concatenate([FILAS[v][-N_INT:] for v in range(5) if v != fold]); y_iv = Yg[torch.as_tensor(iv, device=DEV)]
    t0 = time.time(); mejor_paso = 0
    for fase in (1, 2):
        torch.manual_seed(semilla); rng = np.random.default_rng(semilla)
        model = fabrica(contexto(fold, interno=(fase == 1))).to(DEV)
        if fase == 2 and mejor_paso == 0: break
        tr = filas_tr[fase - 1]; tr_g = torch.as_tensor(tr, device=DEV)
        interno = lambda: float(((predecir(model, iv) - y_iv) ** 2).mean())
        p_lin = list(model.lin.parameters()) if model.lin is not None else []
        p_nuc = [p for p in model.nucleo.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params": p_nuc, "lr": lr, "weight_decay": wd}] + ([{"params": p_lin, "lr": lr * lr_lin, "weight_decay": 0.0}] if p_lin else []))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / pasos))))
        if fase == 1:
            mejor, malas = interno(), 0; e0 = mejor
            if verbose: print(f"[{modelo} f{fold} s{semilla}] params={n_params(model)} causal={es_causal(model)} interno paso 0: {10*math.log10(mejor):.2f} dB", flush=True)
        paso, acum, tope = 0, 0.0, (pasos if fase == 1 else mejor_paso)
        while paso < tope:
            model.train()
            idx = tr_g[torch.as_tensor(rng.integers(0, len(tr), bs), device=DEV)]
            loss = ((model(idx) - Yg[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            if clip: nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step(); sched.step(); paso += 1; acum += loss.item()
            if fase == 1 and (paso % eval_cada == 0 or paso == pasos):
                e = interno()
                if e < mejor * (1 - 1e-4): mejor, mejor_paso, malas = e, paso, 0
                else: malas += 1
                if verbose: print(f"   paso {paso:5d} train {10*math.log10(acum/eval_cada):6.2f}  interno {10*math.log10(e):6.2f}  mejor @{mejor_paso} ({time.time()-t0:.0f}s)", flush=True)
                acum = 0.0
                if malas >= paciencia: break
        if fase == 1: pasos_f1, gan_int = paso, 10 * math.log10(e0 / mejor)
    v = nmse_fold(fold, predecir(model, FILAS[fold]).cpu().numpy()); ref_v = ridge_nu(fold)[1].mean()
    registrar(familia=familia, modelo=modelo, hp=dict(hp or {}, gan_interna=round(gan_int, 3)), fold=fold, semilla=semilla, nmse=v.mean(), nmse_ref=ref_v,
              ganancia=ref_v - v.mean(), params=n_params(model), ops=model.ops, pasos=f"{mejor_paso}/{pasos_f1}", tiempo_s=round(time.time() - t0), por_salida=v)
    if guardar: torch.save(model.state_dict(), RAIZ / "pesos" / f"{guardar}_f{fold}_s{semilla}.pt")
    print(f"==> {modelo} f{fold} s{semilla}: {v.mean():.3f} dB (Ridge_nu {ref_v:.3f}, ganancia {ref_v - v.mean():+.3f}) | paso {mejor_paso}/{pasos_f1} | "
          f"interno {gan_int:+.3f} dB | {n_params(model)} params | {time.time()-t0:.0f}s", flush=True)
    return v


if __name__ == "__main__":
    cv = np.array([ridge_nu(v)[1] for v in range(5)]); f = cv.mean(1)
    print("Ridge_nu por fold:", np.round(f, 4), f"media {f.mean():.4f} ± {f.std(ddof=1)/np.sqrt(5):.4f} (notebook: -9.817 ± 0.283)")
    np.save(RAIZ / "pesos" / "cv_Ridge_nu.npy", cv)
