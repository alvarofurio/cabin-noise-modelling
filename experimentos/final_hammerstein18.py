"""Evaluación final (sección 6 del notebook): Hammerstein acotado con las 18 entradas (c = 2σ, λ_nl = 0,32) y su
referencia lineal, el Ridge de 18 entradas y M = 300.

Guarda los coeficientes en el formato del notebook (fila τ·n + i, término independiente en la última), ajustados en
cada fold y con todo el entrenamiento (T1..T5). El Ridge va sobre x − c_x; el Hammerstein, sobre [xs, sat_c(xs)] con
xs la entrada estandarizada. El tramo de test (T6) NO se lee aquí: lo evalúa el notebook.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from nl_comun import *

M = 300; NL = M + 1; LAM = 10 ** -2.5; C_SAT = 2.0; LAM_NL = 0.32
_d = np.load(RAIZ.parent / "datos_audio.npz", allow_pickle=True)
r18 = _d["ref"][:NT].astype(np.float64); del _d
MX18, SX18 = r18.mean(0), r18.std(0)
X18 = torch.tensor((r18 - MX18) / SX18); N18 = X18.shape[1]; P18 = N18 * NL
XX = torch.cat([X18, X18.clamp(-C_SAT, C_SAT)], 1)


class Retardos:                                                # columna c·301 + τ = XX_c[n − τ]
    shape = (NT, 2 * P18)
    def __getitem__(self, i):
        j = torch.as_tensor(i)[:, None] - torch.arange(NL)
        return XX[j].permute(0, 2, 1).reshape(len(j), -1)


def a_notebook(h, n_c, escala):
    """(n_c·301 + 1, 8) con columna c·301 + τ y en unidades de SY → fila τ·n_c + c, en unidades de y."""
    h = h.numpy(); W = (h[:-1].reshape(n_c, NL, Q) / escala[:, None, None] * SY).transpose(1, 0, 2)
    return np.vstack([W.reshape(NL * n_c, Q), (h[-1] * SY)[None]])


F = Retardos(); t0 = time.time(); tmp = RAIZ / "pesos" / "tmp_h18"; tmp.mkdir(exist_ok=True)
Gt = None                                                      # las Gram por tramo se guardan en disco: las cinco no caben en memoria
for v in range(5):
    G, r, n = gram(F, FILAS[v], trozo=2000); np.save(tmp / f"G{v}.npy", G.numpy()); np.save(tmp / f"r{v}.npy", r.numpy())
    Gt = (G, r, n) if Gt is None else (Gt[0] + G, Gt[1] + r, Gt[2] + n); del G
print(f"Gram lista ({time.time() - t0:.0f} s)", flush=True)
lin = torch.cat([torch.arange(P18), torch.tensor([2 * P18])])
sal = {"mx": MX18, "sx": SX18, "c_sat": C_SAT}
Wr, Wh, cvr, cvh = [], [], [], []
for fold in list(range(5)) + [None]:
    if fold is None: G, r, n = Gt
    else: G = Gt[0] - torch.from_numpy(np.load(tmp / f"G{fold}.npy")); r = Gt[1] - torch.from_numpy(np.load(tmp / f"r{fold}.npy")); n = Gt[2] - len(FILAS[fold])
    W = ridge(G[lin][:, lin], r[lin], n, LAM); Wc = torch.zeros(2 * P18 + 1, Q, dtype=torch.float64); Wc[lin] = W
    H = ridge(G, r, n, np.r_[np.full(P18, LAM), np.full(P18, LAM_NL)])
    Wr.append(a_notebook(W, N18, SX18)); Wh.append(a_notebook(H, 2 * N18, np.ones(2 * N18)))
    if fold is not None:
        cvr.append(nmse_fold(fold, predecir_lineal(F, Wc, FILAS[fold], trozo=2000))); cvh.append(nmse_fold(fold, predecir_lineal(F, H, FILAS[fold], trozo=2000)))
        print(f"f{fold}: Ridge {cvr[-1].mean():.3f} dB · Hammerstein {cvh[-1].mean():.3f} dB ({time.time() - t0:.0f} s)", flush=True)
sal.update({"Ridge_folds": np.array(Wr[:5]), "Ridge_final": Wr[5], "Ridge_cv": np.array(cvr),
            "Hammerstein_18_folds": np.array(Wh[:5]), "Hammerstein_18_final": Wh[5], "Hammerstein_18_cv": np.array(cvh)})
print(f"Ridge: {np.mean(cvr):.3f} dB · Hammerstein_18: {np.mean(cvh):.3f} dB", flush=True)
np.savez_compressed(RAIZ / "pesos" / "final_hammerstein18.npz", **sal)
for f in tmp.glob("*.npy"): f.unlink()
tmp.rmdir(); print("guardado", flush=True)
