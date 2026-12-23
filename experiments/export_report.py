"""Exports to report/data the data of the figures of the report. Reuses the code of cabin_noise_modelling.ipynb
(without the slow cells of Elastic Net and PLS + network) and the weights saved in experiments/weights.
Usage, from the project folder:  python experiments/export_report.py"""
import json, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "data"
OUT.mkdir(parents=True, exist_ok=True)
import os
os.chdir(ROOT)

nb = json.load(open(ROOT / "cabin_noise_modelling.ipynb", encoding="utf-8"))
CELLS = {c["id"]: "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}
ns = {"display": lambda *a, **k: None}
plt.show = lambda *a, **k: plt.close("all")

def run_all(cid):
    t0 = time.time()
    src = CELLS[cid].replace("from IPython.display import display", "")
    exec(compile(src, cid, "exec"), ns)
    ns["display"] = lambda *a, **k: None
    print(f"cell {cid}: {time.time() - t0:.1f} s", flush=True)

def save_to(name, cols):
    """Table of columns with a header, separated by spaces."""
    keys = list(cols)
    A = np.column_stack([np.asarray(cols[k], float) for k in keys])
    with open(OUT / f"{name}.dat", "w", encoding="utf-8") as f:
        f.write(" ".join(keys) + "\n")
        for row in A:
            f.write(" ".join(f"{v:.5g}" for v in row) + "\n")

def envelope(s, nb_):
    """Min/max zigzag of s in nb_ equal stretches: (2·nb_,) positions (mean index) and values."""
    n = len(s) // nb_
    B = s[: n * nb_].reshape(nb_, n)
    pos = (np.arange(nb_) + 0.5) * n
    return np.repeat(pos, 2), np.column_stack([B.min(1), B.max(1)]).ravel()

# ── EDA ───────────────────────────────────────────────────────────────────────────────────────────
for cid in ["e719304f", "ad3ec8d1", "4c4ee3ba", "76715a95", "56e0e858"]:
    run_all(cid)
ns["TAU"] = int(ns["TAU_MAX_MS"] * ns["FS"] / 1000)
for cid in ["3889f3f9", "0966f6b0", "1ac25174"]:
    run_all(cid)
g = ns
FS, xcv, ycv, N_IN, Q, N, END_CV = g["FS"], g["xcv"], g["ycv"], g["N_IN"], g["Q"], g["N"], g["END_CV"]
json.dump({"x": g["NAMES_X"], "y": g["NAMES_Y"]}, open(OUT / "names.json", "w", encoding="utf-8"), ensure_ascii=False)

# Normalised series (envelope) and histograms
NB = 140
for label, S in [("x", xcv), ("y", ycv)]:
    Z = (S - S.mean(0)) / S.std(0)
    cols = {}
    for i in range(S.shape[1]):
        pos, v = envelope(Z[:, i], NB)
        cols["t"] = pos / FS; cols[f"c{i + 1}"] = v
    save_to(f"series_{label}", cols)
    cols = {}
    for i in range(S.shape[1]):
        n_, ed = np.histogram(S[:, i], bins=30)
        cols[f"e{i + 1}"] = ed * 1000                      # ×10⁻³, for readable axes
        cols[f"n{i + 1}"] = np.r_[n_, n_[-1]] / 1000       # thousands of samples
    save_to(f"hist_{label}", cols)

# Amplitude spectrum (FFT, up to 200 Hz, envelope) and autocorrelation of each series
run_all("0fd493e3")
_fr = np.fft.rfftfreq(END_CV, d=1 / FS); _vis = _fr <= 200
for label, S in [("x", xcv), ("y", ycv)]:
    cols = {}
    for i in range(S.shape[1]):
        a = np.abs(np.fft.rfft((S[:, i] - S[:, i].mean()) / S[:, i].std()))[_vis]
        pos, v = envelope(a, 100)
        cols["f"] = _fr[_vis][pos.astype(int)]; cols[f"c{i + 1}"] = v / 1000
    save_to(f"fft_{label}", cols)
    acf = g["acf_" + label]
    save_to(f"acf_{label}", {"ms": g["t_ms"][::2], **{f"c{i + 1}": acf[::2, i] for i in range(S.shape[1])}})

# PSD
f, Sx, Sy, db = g["f"], g["Sx"], g["Sy"], g["db"]
idx = np.unique(np.round(np.logspace(0, np.log10(len(f) - 1), 150)).astype(int))
save_to("psd_y", {"f": f[idx], **{f"c{i + 1}": db(Sy[idx, i]) for i in range(Q)}})
save_to("psd_x", {"f": f[idx], "med": np.median(db(Sx[idx]), axis=1), **{f"c{i + 1}": db(Sx[idx, i]) for i in range(N_IN)}})

# Maps: R² of the best lag and correlations (row, column, value)
def mapping(name, A, axes_=("col", "row")):
    """Matrix as a list (column, row, value), with the column varying fastest."""
    ii, jj = np.indices(A.shape)
    save_to(name, {axes_[0]: jj.ravel(), axes_[1]: ii.ravel(), "v": A.ravel()})
mapping("r2max", g["R2_max"].T, ("input", "output")); mapping("corr_x", g["R_x"]); mapping("corr_y", g["R_y"])

# Sensitivity profile (dB relative to its maximum), decimated every 4 samples
lag_m, vs = g["lag_m"], g["vs"]
sel = (lag_m >= -500) & (lag_m < 1200)
V = (vs / vs.max(0))[sel]; L = lag_m[sel]
V = V[: len(V) // 4 * 4].reshape(-1, 4, Q).mean(1); L = L[: len(L) // 4 * 4].reshape(-1, 4).mean(1)
save_to("sensitivity", {"ms": 1000 * L / FS, **{f"c{i + 1}": np.maximum(db(V[:, i]), -45) for i in range(Q)}})
print("median M90:", float(np.median(g["mem"]["M90"])), flush=True)

# ── Linear models: OLS and Ridge ─────────────────────────────────────────────────────────────────
for cid in ["8acf9456", "4f00c778", "bfaa8c2c", "99da0891", "525db41e", "6cb2a164"]:
    run_all(cid)
M_GRID, LAMBDAS = g["M_GRID"], g["LAMBDAS"]
save_to("ols", {"k": np.arange(len(M_GRID)), "M": M_GRID, "nmse": g["m_ols"], "se": g["se_ols"],
                **{f"f{v + 1}": g["cv_ols"][:, v] for v in range(5)}})
save_to("ridge", {"loglam": np.log10(LAMBDAS), **{f"M{M}": g["m_r"][a] for a, M in enumerate(M_GRID)}})
save_to("ridge_se", {"k": np.arange(len(M_GRID)), "M": M_GRID, "nmse": g["m_r"][:, int(np.argmin(np.abs(LAMBDAS - 10 ** -2.5)))],
                     "se": g["se_r"][:, int(np.argmin(np.abs(LAMBDAS - 10 ** -2.5)))]})
# Standardised coefficients of the example output, by input and lag (envelope every 7)
cols = {}
for name in ["OLS", "Ridge"]:
    m = g["models"][name]["final"]
    w = g["coef_std"](m)[:, g["j_ex"]].reshape(m.M + 1, N_IN).T.ravel()
    pos, v = envelope(w, len(w) // 7)
    cols["x"] = pos / (m.M + 1); cols[name] = v
save_to("coef", cols)
print("example output:", g["NAMES_Y"][g["j_ex"]], flush=True)

# ── Input selection: the three rankings ──────────────────────────────────────────────────
exec("""
M_SEL = 255
S_Y = ycv.std(0)
def model_with_weights(M, W):
    m = LinearModel(M); m.c, m.W = c_x, W
    return m
D_SEL = {v: decompose(*sub_gram(gram_training(G, v), N_IN, M_MAX, M_SEL), S_Y) for v in range(len(G))}
D_SEL["total"] = decompose(*sub_gram(G_tot, N_IN, M_MAX, M_SEL), S_Y)
""", ns)
run_all("6eb44a29")
for cid in ["a6000003", "a6000006", "a6000009", "a6000012"]:
    run_all(cid)
save_to("selection", {"n": g["n_inp"], "backward": g["m_bw"], "se": g["se_bw"], "coh": g["cv_coh"].mean((1, 2)),
                      "gl": g["cv_glr"].mean((1, 2))})
print("S_SEL:", g["S_SEL"], flush=True)
# Path of the Group Elastic Net: norm of each block (0 = set to zero) and CV NMSE along the path
_xg = np.log10(g["FRAC_GL"]); _nor = g["norms_gl"][:, g["ord_gl_tot"]]
_v = np.where(_nor > 0, 0.15 + 0.85 * np.sqrt(_nor / _nor.max()), 0.0)
_kk, _ff = np.meshgrid(np.arange(_nor.shape[0]), np.arange(_nor.shape[1]))
save_to("path", {"x": _xg[_kk.ravel()], "row": _ff.ravel(), "v": _v.T.ravel()})
save_to("path_cv", {"x": _xg, "nmse": g["m_gl"], "se": g["se_gl"], "act": g["act_gl"].mean(1), "acttot": (g["norms_gl"] > 0).sum(1)})
print("path order (row 0..17):", [g["NAMES_X"][i] for i in g["ord_gl_tot"]], "max norm", _nor.max(), flush=True)

# ── Poles of the modal basis ────────────────────────────────────────────────────────────────────────
import torch
poles = torch.load(ROOT / "experiments" / "weights" / "modal_K16.pt")
save_to("poles", {"f": poles["f"].detach().numpy(), "tau": 1000 / poles["d"].detach().numpy() / FS,
                  "f0": np.logspace(np.log10(8), np.log10(450), 16), "tau0": np.full(16, 1000 * 60 / FS)})

# ── Test: reconstruction of output 1 with Modal_K16 and Hammerstein_18 (weights already fitted) ───────
x, y = g["x"], g["y"]
M_MAX, L_SEL, TEST = g["M_MAX"], 300, g["TEST"]
rows, indices, LinearModel, nmse_db = g["rows"], g["indices"], g["LinearModel"], g["nmse_db"]
pf = {k: v for fname in ("final_models.npz", "final_hammerstein18.npz") for k, v in np.load(ROOT / "experiments" / "weights" / fname).items()}
xs = (x - xcv.mean(0)) / xcv.std(0); x_ham = np.hstack([xs, np.clip(xs, -2.0, 2.0)])
runs = rows([TEST], L_SEL - 1, M_MAX)
y_te = y[indices(runs)]
m = LinearModel(L_SEL - 1); m.c, m.W = g["c_x"], pf["Modal_K16_final"]; Yh_mod = m.predict(x, runs)
m = LinearModel(M_MAX); m.c, m.W = np.zeros(x_ham.shape[1]), pf["Hammerstein_18_final"]; Yh_ham = m.predict(x_ham, runs)
print("test Modal_K16:", nmse_db(y_te, Yh_mod).round(3), nmse_db(y_te, Yh_mod).mean().round(3))
print("test Hammerstein_18:", nmse_db(y_te, Yh_ham).round(3), nmse_db(y_te, Yh_ham).mean().round(3), flush=True)
t = (TEST[0] + M_MAX + np.arange(len(y_te))) / FS
SCALE = 1000                                                    # amplitude ×10⁻³
pos, vr = envelope(y_te[:, 0], 300); _, vm = envelope(Yh_mod[:, 0], 300)
save_to("test_block", {"t": t[0] + pos / FS, "real": SCALE * vr, "modal": SCALE * vm})
c = slice(len(y_te) // 2, len(y_te) // 2 + int(0.25 * FS))
save_to("test_detail", {"t": t[c], "real": SCALE * y_te[c, 0], "modal": SCALE * Yh_mod[c, 0], "ham": SCALE * Yh_ham[c, 0]})
# 250 ms detail of the 8 outputs on the test set with Modal_K16
save_to("test8", {"t": t[c], **{f"r{j + 1}": SCALE * y_te[c, j] for j in range(Q)}, **{f"m{j + 1}": SCALE * Yh_mod[c, j] for j in range(Q)},
                  **{f"h{j + 1}": SCALE * Yh_ham[c, j] for j in range(Q)}})
# Additional maps
mapping("cmax", g["Cmax"]); mapping("lag", np.abs(g["lags"]))
mapping("ealone", g["E_alone"].T, ("input", "output"))
save_to("ecoh", {"n": g["n_inp"], "nexp": g["db"](1 - np.array(g["E_coh"])),
                 "drop1": [0] + [int(g["NAMES_X"][i][:2]) for i in g["order_coh"][:-1]]})
print("max E_alone", g["E_alone"].max(), "max lag", np.abs(g["lags"]).max(), flush=True)
print("END", flush=True)
