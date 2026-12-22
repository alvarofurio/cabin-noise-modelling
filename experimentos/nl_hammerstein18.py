"""Hammerstein acotado con las 18 entradas y M = 300 (301 retardos uniformes), frente al Ridge de la sección 4.3.

Ridge sobre [x, sat_c(x)] con λ = 3,2e-3 en la rama lineal y λ_nl en la saturada. Mismos instantes y convención que el
notebook. Solo se leen las 100 000 primeras muestras (T1..T5). Resultados en hammerstein18.csv.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"                      # doble precisión: en este equipo la CPU es más rápida
import pandas as pd
from nl_comun import *

M = 300; NL = M + 1; LAM = 10 ** -2.5; C_SAT = 2.0; LAMS_NL = (0.32, 3.2)
_d = np.load(RAIZ.parent / "datos_audio.npz", allow_pickle=True)
r18 = _d["ref"][:NT].astype(np.float64); del _d
X18 = torch.tensor((r18 - r18.mean(0)) / r18.std(0)); N18 = X18.shape[1]; P18 = N18 * NL
XX = torch.cat([X18, X18.clamp(-C_SAT, C_SAT)], 1)             # (N, 36): entradas y entradas saturadas


class Retardos:                                                # filas perezosas: columna c·301 + τ = XX_c[n − τ]
    shape = (NT, 2 * P18)
    def __getitem__(self, i):
        j = torch.as_tensor(i)[:, None] - torch.arange(NL)
        return XX[j].permute(0, 2, 1).reshape(len(j), -1)


F = Retardos(); tmp = RAIZ / "pesos" / "tmp_h18"; tmp.mkdir(exist_ok=True); t0 = time.time()
Gt = None
for v in range(5):
    G, r, n = gram(F, FILAS[v], trozo=2000); np.save(tmp / f"G{v}.npy", G.numpy()); np.save(tmp / f"r{v}.npy", r.numpy())
    Gt = (G, r, n) if Gt is None else (Gt[0] + G, Gt[1] + r, Gt[2] + n); del G
    print(f"Gram del tramo {v + 1} ({time.time() - t0:.0f} s)", flush=True)

lin = torch.cat([torch.arange(P18), torch.tensor([2 * P18])])  # rama lineal + columna de unos
filas_csv = []
for v in range(5):
    G = Gt[0] - torch.from_numpy(np.load(tmp / f"G{v}.npy")); r = Gt[1] - torch.from_numpy(np.load(tmp / f"r{v}.npy")); n = Gt[2] - len(FILAS[v])
    W = ridge(G[lin][:, lin], r[lin], n, LAM)
    Wc = torch.zeros(2 * P18 + 1, Q, dtype=torch.float64); Wc[lin] = W
    base = nmse_fold(v, predecir_lineal(F, Wc, FILAS[v], trozo=2000))
    filas_csv.append(dict(modelo="Ridge18", fold=v, lam_nl="", nmse=base.mean(), por_salida=json.dumps(np.round(base, 3).tolist())))
    print(f"f{v} Ridge 18 entradas: {base.mean():.3f} dB ({time.time() - t0:.0f} s)", flush=True)
    for l in LAMS_NL:
        W = ridge(G, r, n, np.r_[np.full(P18, LAM), np.full(P18, l)])
        h = nmse_fold(v, predecir_lineal(F, W, FILAS[v], trozo=2000))
        filas_csv.append(dict(modelo=f"Hammerstein18_sat{C_SAT:g}", fold=v, lam_nl=l, nmse=h.mean(), por_salida=json.dumps(np.round(h, 3).tolist())))
        print(f"f{v} Hammerstein λ_nl = {l}: {h.mean():.3f} dB (ganancia {base.mean() - h.mean():+.3f}) ({time.time() - t0:.0f} s)", flush=True)
    del G
    pd.DataFrame(filas_csv).to_csv(RAIZ / "hammerstein18.csv", index=False)

d = pd.DataFrame(filas_csv); b = d[d.modelo == "Ridge18"].set_index("fold").nmse
print(f"==> Ridge 18 entradas, M = 300: {b.mean():.3f} ± {b.std(ddof=1) / 5 ** .5:.3f} dB (notebook: -10.013)")
for l in LAMS_NL:
    h = d[d.lam_nl == l].set_index("fold").nmse; g = b - h
    print(f"==> Hammerstein 18 entradas, c = {C_SAT:g}σ, λ_nl = {l}: {h.mean():.3f} ± {h.std(ddof=1) / 5 ** .5:.3f} dB | ganancia {g.mean():+.3f} ± {g.std(ddof=1) / 5 ** .5:.3f} | por fold {np.round(g.values, 3).tolist()}")
for f in tmp.glob("*.npy"): f.unlink()
tmp.rmdir(); print("FIN")
