"""Bounded Hammerstein with the 18 inputs and M = 300 (301 uniform lags), against the Ridge of section 4.3.

Ridge on [x, sat_c(x)] with λ = 3.2e-3 in the linear branch and λ_nl in the saturated one. Same instants and convention as
the notebook. Only the first 100 000 samples (T1..T5) are read. Results in hammerstein18.csv.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"                      # double precision: on this machine the CPU is faster
import pandas as pd
from nl_common import *

M = 300; NL = M + 1; LAM = 10 ** -2.5; C_SAT = 2.0; LAMS_NL = (0.32, 3.2)
_d = np.load(ROOT.parent / "audio_data.npz", allow_pickle=True)
r18 = _d["ref"][:NT].astype(np.float64); del _d
X18 = torch.tensor((r18 - r18.mean(0)) / r18.std(0)); N18 = X18.shape[1]; P18 = N18 * NL
XX = torch.cat([X18, X18.clamp(-C_SAT, C_SAT)], 1)             # (N, 36): inputs and saturated inputs


class LagFeatures:                                                # lazy rows: column c·301 + τ = XX_c[n − τ]
    shape = (NT, 2 * P18)
    def __getitem__(self, i):
        j = torch.as_tensor(i)[:, None] - torch.arange(NL)
        return XX[j].permute(0, 2, 1).reshape(len(j), -1)


F = LagFeatures(); tmp = ROOT / "weights" / "tmp_h18"; tmp.mkdir(exist_ok=True); t0 = time.time()
Gt = None
for v in range(5):
    G, r, n = gram(F, ROWS[v], piece=2000); np.save(tmp / f"G{v}.npy", G.numpy()); np.save(tmp / f"r{v}.npy", r.numpy())
    Gt = (G, r, n) if Gt is None else (Gt[0] + G, Gt[1] + r, Gt[2] + n); del G
    print(f"Gram of block {v + 1} ({time.time() - t0:.0f} s)", flush=True)

lin = torch.cat([torch.arange(P18), torch.tensor([2 * P18])])  # linear branch + column of ones
rows_csv = []
for v in range(5):
    G = Gt[0] - torch.from_numpy(np.load(tmp / f"G{v}.npy")); r = Gt[1] - torch.from_numpy(np.load(tmp / f"r{v}.npy")); n = Gt[2] - len(ROWS[v])
    W = ridge(G[lin][:, lin], r[lin], n, LAM)
    Wc = torch.zeros(2 * P18 + 1, Q, dtype=torch.float64); Wc[lin] = W
    base = nmse_fold(v, predict_linear(F, Wc, ROWS[v], piece=2000))
    rows_csv.append(dict(model="Ridge18", fold=v, lam_nl="", nmse=base.mean(), per_output=json.dumps(np.round(base, 3).tolist())))
    print(f"f{v} Ridge 18 inputs: {base.mean():.3f} dB ({time.time() - t0:.0f} s)", flush=True)
    for l in LAMS_NL:
        W = ridge(G, r, n, np.r_[np.full(P18, LAM), np.full(P18, l)])
        h = nmse_fold(v, predict_linear(F, W, ROWS[v], piece=2000))
        rows_csv.append(dict(model=f"Hammerstein18_sat{C_SAT:g}", fold=v, lam_nl=l, nmse=h.mean(), per_output=json.dumps(np.round(h, 3).tolist())))
        print(f"f{v} Hammerstein λ_nl = {l}: {h.mean():.3f} dB (gain {base.mean() - h.mean():+.3f}) ({time.time() - t0:.0f} s)", flush=True)
    del G
    pd.DataFrame(rows_csv).to_csv(ROOT / "hammerstein18.csv", index=False)

d = pd.DataFrame(rows_csv); b = d[d.model == "Ridge18"].set_index("fold").nmse
print(f"==> Ridge 18 inputs, M = 300: {b.mean():.3f} ± {b.std(ddof=1) / 5 ** .5:.3f} dB (notebook: -10.013)")
for l in LAMS_NL:
    h = d[d.lam_nl == l].set_index("fold").nmse; g = b - h
    print(f"==> Hammerstein 18 inputs, c = {C_SAT:g}σ, λ_nl = {l}: {h.mean():.3f} ± {h.std(ddof=1) / 5 ** .5:.3f} dB | gain {g.mean():+.3f} ± {g.std(ddof=1) / 5 ** .5:.3f} | by fold {np.round(g.values, 3).tolist()}")
for f in tmp.glob("*.npy"): f.unlink()
tmp.rmdir(); print("END")
