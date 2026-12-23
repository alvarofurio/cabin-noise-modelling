"""Post-training quantisation of the models on the Pareto front (section 6 of the notebook).

The coefficients of each model (on standardised inputs) are rounded to b bits with symmetric uniform quantisation
and one step per output, without retraining. The intercept and the poles of the modal basis are not quantised. For each
model, fold and no. of bits the validation NMSE is stored in quantisation.csv (bits = 32: not quantised). Only
the first 100 000 samples (T1..T5) are read.
Usage:  python quantisation.py A   (Ridge_nu, Hammerstein, Ridge and Hammerstein_18)   ·   python quantisation.py B   (modal basis)
"""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import pandas as pd
from nl_common import *

BITS = (16, 8); OUT_CSV = ROOT / "quantisation.csv"


def quantise(W, b):
    """W̃ (p + 1, Q) → coefficients at 2^b levels (one step per output). The last row (intercept) does not change."""
    d = W[:-1].abs().max(0).values / (2 ** (b - 1) - 1)
    return torch.cat([torch.round(W[:-1] / d) * d, W[-1:]])


def record(model, fold, n_coef, n_rest, evaluate, W):
    """`evaluate(W̃)` → validation NMSE (8,) of the fold. n_coef quantised coefficients and n_rest parameters not quantised."""
    rows = []
    for b in (32,) + BITS:
        e = evaluate(W if b == 32 else quantise(W, b))
        rows.append(dict(model=model, bits=b, fold=fold, nmse=e.mean(), coef=n_coef, rest=n_rest, per_output=json.dumps(np.round(e, 4).tolist())))
        print(f"{model} f{fold} {b:>2} bits: {e.mean():.3f} dB", flush=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, mode="a", header=not OUT_CSV.exists(), index=False)


def A():
    for fold in range(5):                                                           # Ridge_nu
        record("Ridge_nu", fold, P * Q, Q, lambda W: nmse_fold(fold, predict_linear(Z, W, ROWS[fold])), ridge_nu(fold)[0])
    F = torch.cat([Z, blks(X.clamp(-2.0, 2.0))], 1); gs = [gram(F, ROWS[v]) for v in range(5)]      # Hammerstein (12 inputs, c = 2σ, λ_nl = 0.32)
    for fold in range(5):
        W = ridge(*sum_grams([gs[v] for v in range(5) if v != fold]), np.r_[np.full(P, LAM_NU), np.full(P, 0.32)])
        record("Hammerstein", fold, 2 * P * Q, Q, lambda W: nmse_fold(fold, predict_linear(F, W, ROWS[fold])), W)
    del F, gs
    # Ridge and Hammerstein_18: coefficients by fold saved by final_hammerstein18.py (row τ·n + c)
    pf = np.load(ROOT / "weights" / "final_hammerstein18.npz"); NL = 301
    r18 = np.load(ROOT.parent / "audio_data.npz", allow_pickle=True)["ref"][:NT].astype(np.float64)
    X18 = torch.tensor((r18 - pf["mx"]) / pf["sx"]); XX = torch.cat([X18, X18.clamp(-2.0, 2.0)], 1)
    class Lags:                                                                      # column τ·n + c = x_c[n − τ]
        def __init__(self, x): self.x = x; self.shape = (NT, x.shape[1] * NL)
        def __getitem__(self, i): return self.x[torch.as_tensor(i)[:, None] - torch.arange(NL)].reshape(len(i), -1)
    for name, x, scl in [("Ridge", X18, np.tile(pf["sx"], NL)), ("Hammerstein_18", XX, np.ones(36 * NL))]:
        Fr = Lags(x)
        for fold in range(5):
            W = pf[name + "_folds"][fold] / SY; W[:-1] *= scl[:, None]            # to standardised inputs and units of SY
            record(name, fold, (len(W) - 1) * Q, Q, lambda W: nmse_fold(fold, predict_linear(Fr, W, ROWS[fold], piece=2000)), torch.tensor(W))


def B():
    import nl_informed as ni
    U = ni._U(); gU = [gram(U, ROWS[v]) for v in range(5)]; yy = [float((Y[ROWS[v]] ** 2).sum()) for v in range(5)]
    poles = {}
    for Kp in (16, 8, 32):
        for fold in range(5):
            torch.manual_seed(0); m = ni.Modal(Kp).to(DEV); t0 = time.time()
            G, r, N = sum_grams([gU[v] for v in range(5) if v != fold]); syy = sum(yy[v] for v in range(5) if v != fold)
            def fit_model():
                T = torch.block_diag(torch.kron(torch.eye(N_IN, dtype=torch.float64), m.base()), torch.ones(1, 1, dtype=torch.float64))
                GF, rF = T @ G @ T.T, T @ r
                mu, my = GF[:-1, -1] / N, rF[-1] / N
                C = GF[:-1, :-1] / N - torch.outer(mu, mu); sd = C.diagonal().clamp_min(1e-30).sqrt()
                W = torch.linalg.solve(C / torch.outer(sd, sd) + 1e-4 * torch.eye(len(sd), dtype=torch.float64), (rF[:-1] / N - torch.outer(mu, my)) / sd[:, None]) / sd[:, None]
                Wt = torch.cat([W, (my - mu @ W)[None]])
                return (((Wt.T @ GF) * Wt.T).sum() - 2 * (Wt * rF).sum() + syy) / (N * Q), T, Wt
            opt = torch.optim.Adam(m.parameters(), lr=0.03)
            for _ in range(300):
                loss = fit_model()[0]; opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): _, T, Wt = fit_model()
            poles[f"K{Kp}_f{fold}"] = np.stack([m.lf.exp().detach().numpy(), m.ld.exp().detach().numpy()]); np.savez(ROOT / "weights" / "modal_folds.npz", **poles)
            print(f"   K={Kp} f{fold} trained ({time.time() - t0:.0f} s)", flush=True)
            record(f"Modal_K{Kp}", fold, N_IN * 2 * Kp * Q, Q + 2 * Kp, lambda W: nmse_fold(fold, predict_linear(U, T.T @ W, ROWS[fold])), Wt)


if __name__ == "__main__":
    for k in sys.argv[1:]: {"A": A, "B": B}[k]()
    print("END", flush=True)
