"""Prueba de humo: construye cada arquitectura, comprueba causalidad/memoria y da unos pocos pasos."""
import comun, entrenar
from entrenar import *
from modelos import *
import espectro, otros_redes
kw = dict(familia="humo", pasos=6, eval_cada=3, bs=4, tw=64, registrar_fila=False, verbose=True)
casos = {
 "MLP res": lambda: con_ref(MLP(8, cero=True), "Ridge", 256, 4),
 "MLP fact+ham": lambda: MLP(8, fact=2, feats=("x", "xax")),
 "MLP res Ham": lambda: con_ref(MLP(8, cero=True), "Ham[x,xax]", 256, 4),
 "TCN": lambda: TCN(8),
 "TCN K3 doble": lambda: TCN(8, K=3, dil=(1, 2, 4, 8, 16, 32, 64), doble=True),
 "TCN res R=64": lambda: con_ref(TCN(8, dil=(1, 2, 4, 8, 16, 32), cero=True), "Ridge", 256, 4),
 "SpecCNN": lambda: espectro.SpecCNN(C=8),
 "SpecCNN mag 128": lambda: espectro.SpecCNN(Wn=128, H=32, capas=espectro.B128, C=8, modo="mag"),
 "SpecGRU res": lambda: con_ref(espectro.SpecGRU(cero=True, Hd=16), "Ridge", 256, 4),
 "SpecGRU larga": lambda: espectro.SpecGRU(H=32, Tf=32, Hd=16, modo="mag"),
 "GatedFIR": lambda: espectro.GatedFIR(K=2, Hd=8),
 "GatedFIR ctx": lambda: espectro.GatedFIR(K=2, Hd=8, H=32, Tf=32, Ld=64),
 "GRU": lambda: otros_redes.RNNw(16),
}
import sys
for n, f in casos.items():
    if len(sys.argv) > 1 and sys.argv[1] not in n: continue
    try:
        m = f().to(DEV); print(f"--- {n}: L={m.L} causal={es_causal(m)}", flush=True)
        entrenar(m, modelo=n, **kw)
    except Exception as e:
        import traceback; traceback.print_exc()
