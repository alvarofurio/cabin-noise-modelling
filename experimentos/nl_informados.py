"""Modelos informados (sección 5.6), todos con la configuración fijada.

  A  Prior de decaimiento: Ridge con penalización creciente con el retardo, λ_τ = λ0·exp(α·τ).
  B  Base modal compartida: filtros = combinación de K senoides amortiguadas (polos comunes a todos los caminos).
  C  Hammerstein acotado: [x, sat_c(x)] con λ propia en la rama no lineal; nivel de saturación c por CV.
  D  (descartados) regresión kernel aproximada con características aleatorias de Fourier.

Uso:  python nl_informados.py A B C D
"""
import sys
from nl_comun import *

TAU = np.repeat((INI + FIN - 1) / 2, N_IN)                    # retardo central de cada característica
EE = lambda u: u.std(ddof=1) / np.sqrt(len(u))


def cv_lams(grams, lams, F, folds=range(5)):
    """CV de Ridge con varias λ (escalares o vectores) a partir de una Gram por tramo de las características F."""
    res = np.zeros((len(lams), len(folds), Q))
    for j, v in enumerate(folds):
        Gf = suma_grams([grams[w] for w in range(5) if w != v])
        for i, lam in enumerate(lams):
            res[i, j] = nmse_fold(v, predecir_lineal(F, ridge(*Gf, lam), FILAS[v]))
    return res


def A():
    grams = [gram_Z(v) for v in range(5)]
    conf = [(a, l) for a in (0.0, 0.003, 0.006, 0.012, 0.024) for l in (1e-4, 3.2e-4, 1e-3, 3.2e-3)]
    cv = cv_lams(grams, [l * np.exp(a * TAU) for a, l in conf], Z)
    for (a, l), c in zip(conf, cv):
        registrar_cv("informado", f"Decaimiento_a{a:g}_l{l:g}", dict(alpha=a, lam0=l), c, params=(P + 1) * Q, ops=P * Q)


# ───────────────────────── B: base modal ─────────────────────────
class Modal(nn.Module):
    def __init__(self, Kp):
        super().__init__()
        self.lf = nn.Parameter(torch.log(torch.logspace(math.log10(8), math.log10(450), Kp, dtype=torch.float64)))   # Hz
        self.ld = nn.Parameter(torch.log(torch.full((Kp,), 1 / 60, dtype=torch.float64)))                         # 1/muestras
    def base(self):
        t = torch.arange(L, dtype=torch.float64, device=self.lf.device)
        env = torch.exp(-self.ld.exp()[:, None] * t); w = 2 * math.pi * self.lf.exp()[:, None] / FS * t
        B = torch.cat([env * torch.cos(w), env * torch.sin(w)])                     # (2K, 300): respuesta en τ = 0..299
        return B / B.norm(dim=1, keepdim=True)
    def forward(self, xs):
        """xs (12, T) → características (T − 299, 12·2K): u[n] = Σ_τ B[τ] x[n − τ]."""
        B = self.base(); w = B.flip(1)[:, None, :].repeat(N_IN, 1, 1)               # (12·2K, 1, 300)
        return torch.nn.functional.conv1d(xs[None], w, groups=N_IN)[0].T


def ridge_t(F, Yt, lam):
    """Ridge diferenciable (doble precisión) sobre F estandarizada; devuelve (W, sesgo, media, desv)."""
    mu, sd = F.mean(0), F.std(0) + 1e-12
    Fs = (F - mu) / sd; my = Yt.mean(0)
    A_ = Fs.T @ Fs / len(F); A_ = A_ + lam * torch.eye(A_.shape[0], dtype=A_.dtype, device=A_.device)
    return torch.linalg.solve(A_, Fs.T @ (Yt - my) / len(F)), my, mu, sd


def ventanas(filas):
    """Retardos uniformes (n, 3600): columna i·300 + τ = x_i[n − τ]."""
    i = torch.as_tensor(filas)[:, None] - torch.arange(L)
    return X[i].permute(0, 2, 1).reshape(len(filas), -1)


class _U:                                                                           # F[filas] perezoso, para gram() y predecir_lineal()
    shape = (NT, N_IN * L)
    def __getitem__(self, i): return ventanas(i)


def B(pasos=300):
    """Las características modales son F = U Tᵀ (U: retardos uniformes; T = I₁₂ ⊗ base), así que el Ridge interno y la pérdida
    de entrenamiento se calculan exactamente con la Gram de U (3601 × 3601), sin pasar por las muestras en cada paso."""
    U = _U(); gU = [gram(U, FILAS[v]) for v in range(5)]
    yy = [float((Y[FILAS[v]] ** 2).sum()) for v in range(5)]; print(f"   Gram de retardos uniformes lista ({DEV})", flush=True)
    for Kp in (8, 16, 32):
        for lam in (1e-4,):
            cv0, cv1 = [], []; t0 = time.time()
            for fold in range(5):
                torch.manual_seed(0); m = Modal(Kp).to(DEV)
                G, r, N = suma_grams([gU[v] for v in range(5) if v != fold]); G, r = G.to(DEV), r.to(DEV)
                syy = sum(yy[v] for v in range(5) if v != fold)
                def perdida():
                    T = torch.block_diag(torch.kron(torch.eye(N_IN, dtype=torch.float64, device=DEV), m.base()), torch.ones(1, 1, dtype=torch.float64, device=DEV))
                    GF, rF = T @ G @ T.T, T @ r
                    mu, my = GF[:-1, -1] / N, rF[-1] / N
                    C = GF[:-1, :-1] / N - torch.outer(mu, mu); sd = C.diagonal().clamp_min(1e-30).sqrt()
                    W = torch.linalg.solve(C / torch.outer(sd, sd) + lam * torch.eye(len(sd), dtype=torch.float64, device=DEV),
                                           (rF[:-1] / N - torch.outer(mu, my)) / sd[:, None]) / sd[:, None]
                    Wt = torch.cat([W, (my - mu @ W)[None]])
                    return (((Wt.T @ GF) * Wt.T).sum() - 2 * (Wt * rF).sum() + syy) / (N * Q), T.T @ Wt      # ECM y FIR equivalente (3601, 8)
                def validar(h):
                    return nmse_fold(fold, predecir_lineal(U, h.detach().cpu(), FILAS[fold]))
                with torch.no_grad(): cv0.append(validar(perdida()[1]))
                opt = torch.optim.Adam(m.parameters(), lr=0.03)
                for paso in range(pasos):
                    loss, _ = perdida(); opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad(): cv1.append(validar(perdida()[1]))
                print(f"   K={Kp} f{fold}: {cv0[-1].mean():.3f} -> {cv1[-1].mean():.3f} dB ({time.time()-t0:.0f}s)", flush=True)
                if fold == 4: torch.save({"f": m.lf.exp().cpu(), "d": m.ld.exp().cpu()}, RAIZ / "pesos" / f"modal_K{Kp}.pt")
            n_par, ops = 2 * Kp + (N_IN * 2 * Kp + 1) * Q, N_IN * 2 * Kp * 3 + N_IN * 2 * Kp * Q
            registrar_cv("informado", f"Modal_K{Kp}", dict(K=Kp, lam=lam, polos="aprendidos"), np.array(cv1), n_par, ops, tiempo=round(time.time() - t0))


# ───────────────────────── C y D: rama no lineal añadida a las características lineales ─────────────────────────
def con_rama(E, nombre_fn, lams_nl, familia, params, ops, folds=range(5)):
    """Ridge sobre [Z, E] con λ = 1e-3 en Z y λ_nl en E."""
    F = torch.cat([Z, E], 1); pe = E.shape[1]
    grams = {v: gram(F, FILAS[v]) for v in range(5)}
    cv = cv_lams(grams, [np.r_[np.full(P, LAM_NU), np.full(pe, l)] for l in lams_nl], F, folds)
    for l, c in zip(lams_nl, cv):
        registrar_cv(familia, nombre_fn(l), dict(lam_nl=l), c, params, ops, folds)
    del F, grams


def C():
    for c in (1.0, 2.0, 3.0):
        E = bloques(X.clamp(-c, c))
        con_rama(E, lambda l: f"Hammerstein_sat{c:g}_l{l:g}", (0.032, 0.32, 3.2), "informado", (2 * P + 1) * Q, 2 * P * Q)
        del E


def D():
    """Kernel RBF aproximado: 2000 características aleatorias de Fourier sobre 40 componentes principales de Z."""
    g = suma_grams([gram_Z(v) for v in range(5)]); N = g[2]
    mu = g[0][:-1, -1] / N; Cm = g[0][:-1, :-1] / N - torch.outer(mu, mu); sd = Cm.diagonal().sqrt()
    ev, V = torch.linalg.eigh(Cm / torch.outer(sd, sd))
    U = ((Z - mu) / sd) @ (V[:, -40:] / ev[-40:].sqrt())                              # 40 componentes, varianza 1
    gen = torch.Generator().manual_seed(0); Om = torch.randn(40, 2000, generator=gen, dtype=torch.float64); b0 = 2 * math.pi * torch.rand(2000, generator=gen, dtype=torch.float64)
    for sig in (6.0, 12.0):                                                           # ancho del kernel (≈ 1 y 2 veces √40)
        E = math.sqrt(2 / 2000) * torch.cos(U @ Om / sig + b0)
        con_rama(E, lambda l: f"KernelRFF_sig{sig:g}_l{l:g}", (0.01, 0.1, 1.0), "descartado", (P + 2000 + 1) * Q, P * Q + 40 * P + 2000 * 40 + 2000 * Q, folds=(0, 4))
        # solo el kernel, sin la parte lineal
        grams = {v: gram(E, FILAS[v]) for v in range(5)}
        for l, cvk in zip((1e-3, 1e-2), cv_lams(grams, (1e-3, 1e-2), E, (0, 4))):
            registrar_cv("descartado", f"KernelRFF_solo_sig{sig:g}_l{l:g}", dict(lam=l), cvk, 2001 * Q, 40 * P + 2000 * 40 + 2000 * Q, (0, 4))
        del E, grams


if __name__ == "__main__":
    for k in sys.argv[1:]:
        print("──", k, flush=True); {"A": A, "B": B, "C": C, "D": D}[k]()
