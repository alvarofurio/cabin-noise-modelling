"""Exporta a Memoria/datos los datos de las figuras de la memoria. Reutiliza el código de MODEL_Trabajo.ipynb
(sin las celdas lentas de Elastic Net y PLS + red) y los pesos guardados en experimentos/pesos.
Uso, desde la carpeta del proyecto:  python experimentos/exportar_memoria.py"""
import json, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parent.parent
OUT = RAIZ / "Memoria" / "datos"
OUT.mkdir(parents=True, exist_ok=True)
import os
os.chdir(RAIZ)

nb = json.load(open(RAIZ / "MODEL_Trabajo.ipynb", encoding="utf-8"))
CELDAS = {c["id"]: "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}
ns = {"display": lambda *a, **k: None}
plt.show = lambda *a, **k: plt.close("all")

def ejecutar(cid):
    t0 = time.time()
    src = CELDAS[cid].replace("from IPython.display import display", "")
    exec(compile(src, cid, "exec"), ns)
    ns["display"] = lambda *a, **k: None
    print(f"celda {cid}: {time.time() - t0:.1f} s", flush=True)

def guardar(nombre, cols):
    """Tabla de columnas con cabecera, separada por espacios."""
    claves = list(cols)
    A = np.column_stack([np.asarray(cols[k], float) for k in claves])
    with open(OUT / f"{nombre}.dat", "w", encoding="utf-8") as f:
        f.write(" ".join(claves) + "\n")
        for fila in A:
            f.write(" ".join(f"{v:.5g}" for v in fila) + "\n")

def envolvente(s, nb_):
    """Zigzag mín/máx de s en nb_ tramos iguales: (2·nb_,) posiciones (índice medio) y valores."""
    n = len(s) // nb_
    B = s[: n * nb_].reshape(nb_, n)
    pos = (np.arange(nb_) + 0.5) * n
    return np.repeat(pos, 2), np.column_stack([B.min(1), B.max(1)]).ravel()

# ── EDA ───────────────────────────────────────────────────────────────────────────────────────────
for cid in ["e719304f", "ad3ec8d1", "4c4ee3ba", "76715a95", "56e0e858"]:
    ejecutar(cid)
ns["TAU"] = int(ns["TAU_MAX_MS"] * ns["FS"] / 1000)
for cid in ["3889f3f9", "0966f6b0", "1ac25174"]:
    ejecutar(cid)
g = ns
FS, xcv, ycv, N_IN, Q, N, FIN_CV = g["FS"], g["xcv"], g["ycv"], g["N_IN"], g["Q"], g["N"], g["FIN_CV"]
json.dump({"x": g["NOM_X"], "y": g["NOM_Y"]}, open(OUT / "nombres.json", "w", encoding="utf-8"), ensure_ascii=False)

# Series normalizadas (envolvente) e histogramas
NB = 140
for nom, S in [("x", xcv), ("y", ycv)]:
    Z = (S - S.mean(0)) / S.std(0)
    cols = {}
    for i in range(S.shape[1]):
        pos, v = envolvente(Z[:, i], NB)
        cols["t"] = pos / FS; cols[f"c{i + 1}"] = v
    guardar(f"series_{nom}", cols)
    cols = {}
    for i in range(S.shape[1]):
        n_, ed = np.histogram(S[:, i], bins=30)
        cols[f"e{i + 1}"] = ed * 1000                      # ×10⁻³, para ejes legibles
        cols[f"n{i + 1}"] = np.r_[n_, n_[-1]] / 1000       # miles de muestras
    guardar(f"hist_{nom}", cols)

# Espectro de amplitud (FFT, hasta 200 Hz, envolvente) y autocorrelación de cada serie
ejecutar("0fd493e3")
_fr = np.fft.rfftfreq(FIN_CV, d=1 / FS); _vis = _fr <= 200
for nom, S in [("x", xcv), ("y", ycv)]:
    cols = {}
    for i in range(S.shape[1]):
        a = np.abs(np.fft.rfft((S[:, i] - S[:, i].mean()) / S[:, i].std()))[_vis]
        pos, v = envolvente(a, 100)
        cols["f"] = _fr[_vis][pos.astype(int)]; cols[f"c{i + 1}"] = v / 1000
    guardar(f"fft_{nom}", cols)
    acf = g["acf_" + nom]
    guardar(f"acf_{nom}", {"ms": g["t_ms"][::2], **{f"c{i + 1}": acf[::2, i] for i in range(S.shape[1])}})

# PSD
f, Sx, Sy, db = g["f"], g["Sx"], g["Sy"], g["db"]
idx = np.unique(np.round(np.logspace(0, np.log10(len(f) - 1), 150)).astype(int))
guardar("psd_y", {"f": f[idx], **{f"c{i + 1}": db(Sy[idx, i]) for i in range(Q)}})
guardar("psd_x", {"f": f[idx], "med": np.median(db(Sx[idx]), axis=1), **{f"c{i + 1}": db(Sx[idx, i]) for i in range(N_IN)}})

# Mapas: R² del mejor retardo y correlaciones (fila, columna, valor)
def mapa(nombre, A, ejes=("col", "fila")):
    """Matriz como lista (columna, fila, valor), con la columna variando más rápido."""
    ii, jj = np.indices(A.shape)
    guardar(nombre, {ejes[0]: jj.ravel(), ejes[1]: ii.ravel(), "v": A.ravel()})
mapa("r2max", g["R2_max"].T, ("entrada", "salida")); mapa("corr_x", g["R_x"]); mapa("corr_y", g["R_y"])

# Perfil de sensibilidad (dB respecto a su máximo), diezmado de 4 en 4 muestras
lag_m, vs = g["lag_m"], g["vs"]
sel = (lag_m >= -500) & (lag_m < 1200)
V = (vs / vs.max(0))[sel]; L = lag_m[sel]
V = V[: len(V) // 4 * 4].reshape(-1, 4, Q).mean(1); L = L[: len(L) // 4 * 4].reshape(-1, 4).mean(1)
guardar("sensibilidad", {"ms": 1000 * L / FS, **{f"c{i + 1}": np.maximum(db(V[:, i]), -45) for i in range(Q)}})
print("M90 mediana:", float(np.median(g["mem"]["M90"])), flush=True)

# ── Modelos lineales: MCO y Ridge ─────────────────────────────────────────────────────────────────
for cid in ["8acf9456", "4f00c778", "bfaa8c2c", "99da0891", "525db41e", "6cb2a164"]:
    ejecutar(cid)
M_GRID, LAMBDAS = g["M_GRID"], g["LAMBDAS"]
guardar("mco", {"k": np.arange(len(M_GRID)), "M": M_GRID, "nmse": g["m_mco"], "ee": g["ee_mco"],
                **{f"f{v + 1}": g["cv_mco"][:, v] for v in range(5)}})
guardar("ridge", {"loglam": np.log10(LAMBDAS), **{f"M{M}": g["m_r"][a] for a, M in enumerate(M_GRID)}})
guardar("ridge_ee", {"k": np.arange(len(M_GRID)), "M": M_GRID, "nmse": g["m_r"][:, int(np.argmin(np.abs(LAMBDAS - 10 ** -2.5)))],
                     "ee": g["ee_r"][:, int(np.argmin(np.abs(LAMBDAS - 10 ** -2.5)))]})
# Coeficientes estandarizados de la salida de ejemplo, por entrada y retardo (envolvente de 7 en 7)
cols = {}
for nombre in ["MCO", "Ridge"]:
    m = g["modelos"][nombre]["final"]
    w = g["coef_std"](m)[:, g["j_ej"]].reshape(m.M + 1, N_IN).T.ravel()
    pos, v = envolvente(w, len(w) // 7)
    cols["x"] = pos / (m.M + 1); cols[nombre] = v
guardar("coef", cols)
print("salida de ejemplo:", g["NOM_Y"][g["j_ej"]], flush=True)

# ── Selección de entradas: las tres ordenaciones ──────────────────────────────────────────────────
exec("""
M_SEL = 255
S_Y = ycv.std(0)
def modelo_con_pesos(M, W):
    m = ModeloLineal(M); m.c, m.W = c_x, W
    return m
D_SEL = {v: descomponer(*sub_gram(gram_entrenamiento(G, v), N_IN, M_MAX, M_SEL), S_Y) for v in range(len(G))}
D_SEL["total"] = descomponer(*sub_gram(G_tot, N_IN, M_MAX, M_SEL), S_Y)
""", ns)
ejecutar("6eb44a29")
for cid in ["a6000003", "a6000006", "a6000009", "a6000012"]:
    ejecutar(cid)
guardar("seleccion", {"n": g["n_ent"], "atras": g["m_bw"], "ee": g["ee_bw"], "coh": g["cv_coh"].mean((1, 2)),
                      "gl": g["cv_glr"].mean((1, 2))})
print("S_SEL:", g["S_SEL"], flush=True)
# Camino del Group Elastic Net: norma de cada bloque (0 = anulado) y NMSE de CV a lo largo del camino
_xg = np.log10(g["FRAC_GL"]); _nor = g["normas_gl"][:, g["ord_gl_tot"]]
_v = np.where(_nor > 0, 0.15 + 0.85 * np.sqrt(_nor / _nor.max()), 0.0)
_kk, _ff = np.meshgrid(np.arange(_nor.shape[0]), np.arange(_nor.shape[1]))
guardar("camino", {"x": _xg[_kk.ravel()], "fila": _ff.ravel(), "v": _v.T.ravel()})
guardar("camino_cv", {"x": _xg, "nmse": g["m_gl"], "ee": g["ee_gl"], "act": g["act_gl"].mean(1), "acttot": (g["normas_gl"] > 0).sum(1)})
print("orden camino (fila 0..17):", [g["NOM_X"][i] for i in g["ord_gl_tot"]], "norma max", _nor.max(), flush=True)

# ── Polos de la base modal ────────────────────────────────────────────────────────────────────────
import torch
polos = torch.load(RAIZ / "experimentos" / "pesos" / "modal_K16.pt")
guardar("polos", {"f": polos["f"].detach().numpy(), "tau": 1000 / polos["d"].detach().numpy() / FS,
                  "f0": np.logspace(np.log10(8), np.log10(450), 16), "tau0": np.full(16, 1000 * 60 / FS)})

# ── Test: reconstrucción de la salida 1 con Modal_K16 y Hammerstein_18 (pesos ya ajustados) ───────
x, y = g["x"], g["y"]
M_MAX, L_SEL, TEST = g["M_MAX"], 300, g["TEST"]
filas, indices, ModeloLineal, nmse_db = g["filas"], g["indices"], g["ModeloLineal"], g["nmse_db"]
pf = {k: v for fch in ("final_modelos.npz", "final_hammerstein18.npz") for k, v in np.load(RAIZ / "experimentos" / "pesos" / fch).items()}
xs = (x - xcv.mean(0)) / xcv.std(0); x_ham = np.hstack([xs, np.clip(xs, -2.0, 2.0)])
runs = filas([TEST], L_SEL - 1, M_MAX)
y_te = y[indices(runs)]
m = ModeloLineal(L_SEL - 1); m.c, m.W = g["c_x"], pf["Modal_K16_final"]; Yh_mod = m.predict(x, runs)
m = ModeloLineal(M_MAX); m.c, m.W = np.zeros(x_ham.shape[1]), pf["Hammerstein_18_final"]; Yh_ham = m.predict(x_ham, runs)
print("test Modal_K16:", nmse_db(y_te, Yh_mod).round(3), nmse_db(y_te, Yh_mod).mean().round(3))
print("test Hammerstein_18:", nmse_db(y_te, Yh_ham).round(3), nmse_db(y_te, Yh_ham).mean().round(3), flush=True)
t = (TEST[0] + M_MAX + np.arange(len(y_te))) / FS
ESC = 1000                                                    # amplitud ×10⁻³
pos, vr = envolvente(y_te[:, 0], 300); _, vm = envolvente(Yh_mod[:, 0], 300)
guardar("test_tramo", {"t": t[0] + pos / FS, "real": ESC * vr, "modal": ESC * vm})
c = slice(len(y_te) // 2, len(y_te) // 2 + int(0.25 * FS))
guardar("test_detalle", {"t": t[c], "real": ESC * y_te[c, 0], "modal": ESC * Yh_mod[c, 0], "ham": ESC * Yh_ham[c, 0]})
# Detalle de 250 ms de las 8 salidas en test con Modal_K16
guardar("test8", {"t": t[c], **{f"r{j + 1}": ESC * y_te[c, j] for j in range(Q)}, **{f"m{j + 1}": ESC * Yh_mod[c, j] for j in range(Q)},
                  **{f"h{j + 1}": ESC * Yh_ham[c, j] for j in range(Q)}})
# Mapas añadidos
mapa("cmax", g["Cmax"]); mapa("retardo", np.abs(g["retardos"]))
mapa("esola", g["E_sola"].T, ("entrada", "salida"))
guardar("ecoh", {"n": g["n_ent"], "nexp": g["db"](1 - np.array(g["E_coh"])),
                 "quita": [0] + [int(g["NOM_X"][i][:2]) for i in g["orden_coh"][:-1]]})
print("E_sola max", g["E_sola"].max(), "retardo max", np.abs(g["retardos"]).max(), flush=True)
print("FIN", flush=True)
