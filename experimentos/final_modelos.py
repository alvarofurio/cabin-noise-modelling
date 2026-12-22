"""Modelos de la evaluación final (sección 6 del notebook): Ridge_nu y Modal_K16.

Para cada uno guarda el filtro FIR equivalente en el formato del notebook (ModeloLineal con M = 299 y las 18 entradas:
fila τ·18 + i, sobre x − c_x, término independiente en la última fila), ajustado en cada fold (sin el tramo de
validación) y con todo el entrenamiento (T1..T5). El tramo de test (T6) NO se lee aquí: lo evalúa el notebook.
Uso:  CUDA_VISIBLE_DEVICES=-1 python final_modelos.py
"""
import numpy as np, torch
from nl_comun import *
import nl_informados as ni

K_MODAL, LAM_MODAL, PASOS = 16, 1e-4, 300
N18 = 18


def a_notebook(h):
    """FIR (3601, 8) sobre X estandarizada (columna i·300 + τ) y en unidades de SY → formato del notebook."""
    h = np.asarray(h, dtype=np.float64)
    W = np.zeros((L, N18, Q)); W[:, S_SEL] = (h[:-1].reshape(N_IN, L, Q) / SX[:, None, None] * SY).transpose(1, 0, 2)
    return np.vstack([W.reshape(L * N18, Q), (h[-1] * SY)[None]])


def fir_bloques(W):
    """Ridge_nu sobre Z (característica b·12 + i) → FIR uniforme (columna i·300 + τ)."""
    b = np.searchsorted(INI, np.arange(L), side="right") - 1
    return torch.cat([W[:-1].reshape(K, N_IN, Q)[b].permute(1, 0, 2).reshape(N_IN * L, Q), W[-1:]])


def modal(gU, yy, tramos):
    """Base modal con los polos aprendidos sobre `tramos` (igual que nl_informados.B): FIR equivalente (3601, 8)."""
    torch.manual_seed(0); m = ni.Modal(K_MODAL).to(DEV)
    G, r, N = suma_grams([gU[v] for v in tramos]); G, r = G.to(DEV), r.to(DEV); syy = sum(yy[v] for v in tramos)
    def perdida():
        T = torch.block_diag(torch.kron(torch.eye(N_IN, dtype=torch.float64, device=DEV), m.base()), torch.ones(1, 1, dtype=torch.float64, device=DEV))
        GF, rF = T @ G @ T.T, T @ r
        mu, my = GF[:-1, -1] / N, rF[-1] / N
        C = GF[:-1, :-1] / N - torch.outer(mu, mu); sd = C.diagonal().clamp_min(1e-30).sqrt()
        W = torch.linalg.solve(C / torch.outer(sd, sd) + LAM_MODAL * torch.eye(len(sd), dtype=torch.float64, device=DEV),
                               (rF[:-1] / N - torch.outer(mu, my)) / sd[:, None]) / sd[:, None]
        Wt = torch.cat([W, (my - mu @ W)[None]])
        return (((Wt.T @ GF) * Wt.T).sum() - 2 * (Wt * rF).sum() + syy) / (N * Q), T.T @ Wt
    opt = torch.optim.Adam(m.parameters(), lr=0.03)
    for _ in range(PASOS):
        loss, _ = perdida(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return perdida()[1].cpu(), m.lf.exp().cpu().numpy(), m.ld.exp().cpu().numpy()


if __name__ == "__main__":
    U = ni._U(); gU = [gram(U, FILAS[v]) for v in range(5)]; yy = [float((Y[FILAS[v]] ** 2).sum()) for v in range(5)]
    sal = {}
    for nombre in ("Ridge_nu", f"Modal_K{K_MODAL}"):
        Ws, cv = [], []
        for fold in list(range(5)) + [None]:                       # None: todo el entrenamiento
            tramos = [v for v in range(5) if v != fold]
            if nombre == "Ridge_nu": h = fir_bloques(ridge(*suma_grams([gram_Z(v) for v in tramos]), LAM_NU))
            else:
                h, f, d = modal(gU, yy, tramos)
                if fold is None: sal["polos_f"], sal["polos_d"] = f, d
            Ws.append(a_notebook(h))
            if fold is not None:
                cv.append(nmse_fold(fold, predecir_lineal(U, h, FILAS[fold]))); print(f"{nombre} f{fold}: {cv[-1].mean():.3f} dB", flush=True)
        sal[nombre + "_folds"], sal[nombre + "_final"], sal[nombre + "_cv"] = np.array(Ws[:5]), Ws[5], np.array(cv)
        print(f"{nombre}: NMSE de CV {np.mean(cv):.3f} dB", flush=True)
    np.savez_compressed(RAIZ / "pesos" / "final_modelos.npz", **sal); print("guardado", flush=True)
