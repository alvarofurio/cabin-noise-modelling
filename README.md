# Modelización causal del ruido acústico en el habitáculo de un vehículo a partir de señales de vibración

Francesca Ceravolo Ramos, Álvaro Furió Agustí, Daniela Gardey de Carvalho, Nicolás Iserte Tarazón

Modelización, Universitat Politècnica de València, curso 2026/2027

[Memoria](memoria.pdf) · [Presentación](presentacion.pdf) · [Notebook](MODEL_Trabajo.ipynb)

Este trabajo aborda el modelado causal multisalida de la señal acústica captada por 8 micrófonos en el habitáculo de un vehículo a partir de 18 señales de vibración (acelerómetros triaxiales) muestreadas a 2 kHz, un problema característico del control activo del ruido de rodadura. Se formula como una regresión sobre una matriz de retardos, y los modelos se comparan mediante validación cruzada por tramos consecutivos, el error cuadrático medio normalizado en decibelios (NMSE) y la regla 1-SE para elegir los hiperparámetros. El análisis de los datos revela que la memoria necesaria es de cientos de muestras (unos 140 ms para recoger el 90 % de la sensibilidad) y que existe multicolinealidad grave entre sensores. Con las 18 entradas y M = 300, los modelos de mínimos cuadrados y Ridge alcanzan un NMSE de validación cruzada de −9,94 dB y −10,01 dB, una diferencia mucho menor que el error estándar (≈ 0,3 dB). Con 12 entradas y retardos no uniformes se conserva el error (−9,82 dB) con el 26 % de los coeficientes. Ningún modelo no lineal (MLP, TCN, GRU, boosting) se separa de esa referencia lineal. El frente de Pareto lo dominan los modelos informados: una base modal compartida alcanza −9,73 dB con 3112 parámetros. En test, los modelos elegidos dan un NMSE entre −8,7 y −8,8 dB.

`experimentos/` contiene los entrenamientos de los modelos no lineales y sus resultados, y `Memoria/` la fuente LaTeX de la memoria. Los datos (`datos_audio.npz`) no se incluyen.
