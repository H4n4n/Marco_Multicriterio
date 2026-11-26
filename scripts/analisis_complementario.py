"""Análisis complementarios del artículo (Fase 5 de la DSRM).

1. Prueba de Wilcoxon con su estadístico W y su aproximación z, e intervalo de
   confianza bootstrap al 95 % de la mediana de las diferencias pareadas de MCC
   entre el modelo del marco y el de la línea base.
2. Peso mínimo del rendimiento a partir del cual la línea base pasa al primer lugar.
3. Sensibilidad: criterio de rendimiento medido solo con el MCC.

Uso:  python scripts/analisis_complementario.py resultados/final
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marco.multicriterio import topsis  # noqa: E402

carpeta = Path(sys.argv[1] if len(sys.argv) > 1 else "resultados/final")
bit = pd.read_csv(carpeta / "bitacora.csv").sort_values("intento")
bit = bit.drop_duplicates(["modelo", "iteracion"], keep="last")
comp = pd.read_csv(carpeta / "comparacion.csv")
marco_m, base_m = comp.loc[0, "recomendado_marco"], comp.loc[0, "recomendado_linea_base"]

mcc = bit.pivot(index="iteracion", columns="modelo", values="mcc")
d = (mcc[marco_m] - mcc[base_m]).to_numpy()
w = wilcoxon(mcc[marco_m], mcc[base_m])
n = int((d != 0).sum())
z = (w.statistic - n * (n + 1) / 4) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
rng = np.random.default_rng(2026)
medianas = [np.median(rng.choice(d, len(d), replace=True)) for _ in range(10_000)]
li, ls = np.percentile(medianas, [2.5, 97.5])
rec = bit.pivot(index="iteracion", columns="modelo", values="recall")
dr = (rec[marco_m] - rec[base_m]).to_numpy()
print(f"{marco_m} frente a {base_m}: W = {w.statistic:.0f}, z = {z:.2f}, p = {w.pvalue:.2e}, n = {n}")
print(f"Mediana de la diferencia de MCC = {np.median(d):.3f}; IC 95 % bootstrap = [{li:.3f}, {ls:.3f}]")
print(f"{base_m} supera a {marco_m} en MCC en {(d < 0).sum()} de {len(d)} iteraciones")
print(f"Recall: mediana de la diferencia = {np.median(dr):.3f}; {marco_m} mayor en {(dr > 0).sum()} iteraciones")

matriz = pd.read_csv(carpeta / "matriz_decision.csv", index_col=0)
pesos = pd.read_csv(carpeta / "pesos.csv", index_col=0)
print("\nPeso del rendimiento a partir del cual cambia el primer lugar:")
for e, fila in pesos.iterrows():
    otros = {k: v for k, v in fila.items() if k != "rendimiento"}
    s = sum(otros.values())
    for wr in np.arange(0, 1.0001, 0.001):
        p = {k: (1 - wr) * v / s for k, v in otros.items()} | {"rendimiento": wr}
        primero = topsis(matriz, p).idxmax()
        if primero != marco_m:
            print(f"  {e}: {wr:.3f} ({primero})")
            break

print("\nSensibilidad con el rendimiento medido solo por el MCC:")
med = bit.groupby("modelo")["mcc"].median()
m2 = matriz.copy()
m2["rendimiento"] = (med - med.min()) / (med.max() - med.min())
for e, fila in pesos.iterrows():
    c = topsis(m2, fila.to_dict()).sort_values(ascending=False)
    print(f"  {e}: " + ", ".join(f"{k} {v:.3f}" for k, v in c.items()))
