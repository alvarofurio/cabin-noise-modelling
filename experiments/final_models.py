"""Models of the final evaluation (section 6 of the notebook): Ridge_nu and Modal_K16.

For each one it saves the equivalent FIR filter in the format of the notebook (LinearModel with M = 299 and the 18 inputs:
row τ·18 + i, on x − c_x, intercept in the last row), fitted on each fold (without the validation
block) and on the whole training set (T1..T5). The test block (T6) is NOT read here: it is evaluated by the notebook.
Usage:  CUDA_VISIBLE_DEVICES=-1 python final_models.py
"""
import numpy as np, torch
from nl_common import *
import nl_informed as ni

K_MODAL, LAM_MODAL, STEPS = 16, 1e-4, 300
N18 = 18


def to_notebook(h):
    """FIR (3601, 8) on standardised X (column i·300 + τ) and in units of SY → format of the notebook."""
    h = np.asarray(h, dtype=np.float64)
    W = np.zeros((L, N18, Q)); W[:, S_SEL] = (h[:-1].reshape(N_IN, L, Q) / SX[:, None, None] * SY).transpose(1, 0, 2)
    return np.vstack([W.reshape(L * N18, Q), (h[-1] * SY)[None]])


def fir_blocks(W):
    """Ridge_nu on Z (feature b·12 + i) → uniform FIR (column i·300 + τ)."""
    b = np.searchsorted(START, np.arange(L), side="right") - 1
    return torch.cat([W[:-1].reshape(K, N_IN, Q)[b].permute(1, 0, 2).reshape(N_IN * L, Q), W[-1:]])


def modal(gU, yy, blocks):
    """Modal basis with the poles learned on `blocks` (same as nl_informed.B): equivalent FIR (3601, 8)."""
    torch.manual_seed(0); m = ni.Modal(K_MODAL).to(DEV)
    G, r, N = sum_grams([gU[v] for v in blocks]); G, r = G.to(DEV), r.to(DEV); syy = sum(yy[v] for v in blocks)
    def loss_fn():
        T = torch.block_diag(torch.kron(torch.eye(N_IN, dtype=torch.float64, device=DEV), m.base()), torch.ones(1, 1, dtype=torch.float64, device=DEV))
        GF, rF = T @ G @ T.T, T @ r
        mu, my = GF[:-1, -1] / N, rF[-1] / N
        C = GF[:-1, :-1] / N - torch.outer(mu, mu); sd = C.diagonal().clamp_min(1e-30).sqrt()
        W = torch.linalg.solve(C / torch.outer(sd, sd) + LAM_MODAL * torch.eye(len(sd), dtype=torch.float64, device=DEV),
                               (rF[:-1] / N - torch.outer(mu, my)) / sd[:, None]) / sd[:, None]
        Wt = torch.cat([W, (my - mu @ W)[None]])
        return (((Wt.T @ GF) * Wt.T).sum() - 2 * (Wt * rF).sum() + syy) / (N * Q), T.T @ Wt
    opt = torch.optim.Adam(m.parameters(), lr=0.03)
    for _ in range(STEPS):
        loss, _ = loss_fn(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return loss_fn()[1].cpu(), m.lf.exp().cpu().numpy(), m.ld.exp().cpu().numpy()


if __name__ == "__main__":
    U = ni._U(); gU = [gram(U, ROWS[v]) for v in range(5)]; yy = [float((Y[ROWS[v]] ** 2).sum()) for v in range(5)]
    out_data = {}
    for name in ("Ridge_nu", f"Modal_K{K_MODAL}"):
        Ws, cv = [], []
        for fold in list(range(5)) + [None]:                       # None: the whole training set
            blocks = [v for v in range(5) if v != fold]
            if name == "Ridge_nu": h = fir_blocks(ridge(*sum_grams([gram_Z(v) for v in blocks]), LAM_NU))
            else:
                h, f, d = modal(gU, yy, blocks)
                if fold is None: out_data["poles_f"], out_data["poles_d"] = f, d
            Ws.append(to_notebook(h))
            if fold is not None:
                cv.append(nmse_fold(fold, predict_linear(U, h, ROWS[fold]))); print(f"{name} f{fold}: {cv[-1].mean():.3f} dB", flush=True)
        out_data[name + "_folds"], out_data[name + "_final"], out_data[name + "_cv"] = np.array(Ws[:5]), Ws[5], np.array(cv)
        print(f"{name}: CV NMSE {np.mean(cv):.3f} dB", flush=True)
    np.savez_compressed(ROOT / "weights" / "final_models.npz", **out_data); print("saved", flush=True)
