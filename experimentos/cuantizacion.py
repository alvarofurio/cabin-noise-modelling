"""Cuantización posterior al entrenamiento de los modelos del frente de Pareto (sección 6 del notebook).

Los coeficientes de cada modelo (sobre entradas estandarizadas) se redondean a b bits con cuantización uniforme simétrica
y un paso por salida, sin reentrenar. No se cuantizan el término independiente ni los polos de la base modal. Para cada
modelo, fold y nº de bits se guarda el NMSE de validación en cuantizacion.csv (bits = 32: sin cuantizar). Solo se leen
las 100 000 primeras muestras (T1..T5).
Uso:  python cuantizacion.py A   (Ridge_nu, Hammerstein, Ridge y Hammerstein_18)   ·   python cuantizacion.py B   (base modal)
"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import pandas as pd
from nl_comun import *

BITS = (16, 8); SAL = RAIZ / "cuantizacion.csv"


def cuantizar(W, b):
    """W̃ (p + 1, Q) → coeficientes en 2^b niveles (un paso por salida); la última fila (término independiente) no cambia."""
    d = W[:-1].abs().max(0).values / (2 ** (b - 1) - 1)
    return torch.cat([torch.round(W[:-1] / d) * d, W[-1:]])


def anotar(modelo, fold, n_coef, n_resto, evaluar, W):
    """`evaluar(W̃)` → NMSE (8,) de validación del fold. n_coef coeficientes cuantizados y n_resto parámetros sin cuantizar."""
    filas = []
    for b in (32,) + BITS:
        e = evaluar(W if b == 32 else cuantizar(W, b))
        filas.append(dict(modelo=modelo, bits=b, fold=fold, nmse=e.mean(), coef=n_coef, resto=n_resto, por_salida=json.dumps(np.round(e, 4).tolist())))
        print(f"{modelo} f{fold} {b:>2} bits: {e.mean():.3f} dB", flush=True)
    pd.DataFrame(filas).to_csv(SAL, mode="a", header=not SAL.exists(), index=False)


def A():
    for fold in range(5):                                                           # Ridge_nu
        anotar("Ridge_nu", fold, P * Q, Q, lambda W: nmse_fold(fold, predecir_lineal(Z, W, FILAS[fold])), ridge_nu(fold)[0])
    F = torch.cat([Z, bloques(X.clamp(-2.0, 2.0))], 1); gs = [gram(F, FILAS[v]) for v in range(5)]      # Hammerstein (12 entradas, c = 2σ, λ_nl = 0,32)
    for fold in range(5):
        W = ridge(*suma_grams([gs[v] for v in range(5) if v != fold]), np.r_[np.full(P, LAM_NU), np.full(P, 0.32)])
        anotar("Hammerstein", fold, 2 * P * Q, Q, lambda W: nmse_fold(fold, predecir_lineal(F, W, FILAS[fold])), W)
    del F, gs
    # Ridge y Hammerstein_18: coeficientes por fold guardados por final_hammerstein18.py (fila τ·n + c)
    pf = np.load(RAIZ / "pesos" / "final_hammerstein18.npz"); NL = 301
    r18 = np.load(RAIZ.parent / "datos_audio.npz", allow_pickle=True)["ref"][:NT].astype(np.float64)
    X18 = torch.tensor((r18 - pf["mx"]) / pf["sx"]); XX = torch.cat([X18, X18.clamp(-2.0, 2.0)], 1)
    class Ret:                                                                      # columna τ·n + c = x_c[n − τ]
        def __init__(self, x): self.x = x; self.shape = (NT, x.shape[1] * NL)
        def __getitem__(self, i): return self.x[torch.as_tensor(i)[:, None] - torch.arange(NL)].reshape(len(i), -1)
    for nombre, x, esc in [("Ridge", X18, np.tile(pf["sx"], NL)), ("Hammerstein_18", XX, np.ones(36 * NL))]:
        Fr = Ret(x)
        for fold in range(5):
            W = pf[nombre + "_folds"][fold] / SY; W[:-1] *= esc[:, None]            # a entradas estandarizadas y unidades de SY
            anotar(nombre, fold, (len(W) - 1) * Q, Q, lambda W: nmse_fold(fold, predecir_lineal(Fr, W, FILAS[fold], trozo=2000)), torch.tensor(W))


def B():
    import nl_informados as ni
    U = ni._U(); gU = [gram(U, FILAS[v]) for v in range(5)]; yy = [float((Y[FILAS[v]] ** 2).sum()) for v in range(5)]
    polos = {}
    for Kp in (16, 8, 32):
        for fold in range(5):
            torch.manual_seed(0); m = ni.Modal(Kp).to(DEV); t0 = time.time()
            G, r, N = suma_grams([gU[v] for v in range(5) if v != fold]); syy = sum(yy[v] for v in range(5) if v != fold)
            def ajustar():
                T = torch.block_diag(torch.kron(torch.eye(N_IN, dtype=torch.float64), m.base()), torch.ones(1, 1, dtype=torch.float64))
                GF, rF = T @ G @ T.T, T @ r
                mu, my = GF[:-1, -1] / N, rF[-1] / N
                C = GF[:-1, :-1] / N - torch.outer(mu, mu); sd = C.diagonal().clamp_min(1e-30).sqrt()
                W = torch.linalg.solve(C / torch.outer(sd, sd) + 1e-4 * torch.eye(len(sd), dtype=torch.float64), (rF[:-1] / N - torch.outer(mu, my)) / sd[:, None]) / sd[:, None]
                Wt = torch.cat([W, (my - mu @ W)[None]])
                return (((Wt.T @ GF) * Wt.T).sum() - 2 * (Wt * rF).sum() + syy) / (N * Q), T, Wt
            opt = torch.optim.Adam(m.parameters(), lr=0.03)
            for _ in range(300):
                loss = ajustar()[0]; opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): _, T, Wt = ajustar()
            polos[f"K{Kp}_f{fold}"] = np.stack([m.lf.exp().detach().numpy(), m.ld.exp().detach().numpy()]); np.savez(RAIZ / "pesos" / "modal_folds.npz", **polos)
            print(f"   K={Kp} f{fold} entrenado ({time.time() - t0:.0f} s)", flush=True)
            anotar(f"Modal_K{Kp}", fold, N_IN * 2 * Kp * Q, Q + 2 * Kp, lambda W: nmse_fold(fold, predecir_lineal(U, T.T @ W, FILAS[fold])), Wt)


if __name__ == "__main__":
    for k in sys.argv[1:]: {"A": A, "B": B}[k]()
    print("FIN", flush=True)
