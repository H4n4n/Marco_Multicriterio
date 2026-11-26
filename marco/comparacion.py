"""M5. Línea base, comparación con el marco y estabilidad (RF5 y RF6).

- Línea base: ordena los modelos por su MCC mediano (todo el peso en el rendimiento).
- Comparación por escenario: coincidencia del primer lugar, tau de Kendall entre
  los dos órdenes y, si el marco recomienda otro modelo, prueba de Wilcoxon de
  rangos con signo y tamaño del efecto A12 sobre el MCC de las mismas iteraciones.
- Estabilidad: 1 000 simulaciones Monte Carlo con pesos que varían hasta ±20 %;
  se mide cuántas veces se mantiene el primer lugar y la rho de Spearman con el orden original.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .multicriterio import ordenar, topsis


def linea_base(indicadores: pd.DataFrame) -> list[str]:
    """Orden por MCC mediano; si hay empate, decide el AUC mediano."""
    return sorted(indicadores.index, key=lambda m: (-indicadores.loc[m, "mcc"], -indicadores.loc[m, "auc"], m))


def rangos(orden: list[str], modelos: list[str]) -> list[int]:
    posicion = {m: i + 1 for i, m in enumerate(orden)}
    return [posicion[m] for m in modelos]


def kendall(orden_a: list[str], orden_b: list[str]) -> float:
    modelos = sorted(orden_a)
    tau, _ = stats.kendalltau(rangos(orden_a, modelos), rangos(orden_b, modelos))
    return float(tau)


def spearman(orden_a: list[str], orden_b: list[str]) -> float:
    modelos = sorted(orden_a)
    rho, _ = stats.spearmanr(rangos(orden_a, modelos), rangos(orden_b, modelos))
    return float(rho)


def a12(x, y) -> float:
    """Tamaño del efecto de Vargha y Delaney: probabilidad de que x supere a y."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mayor = (x[:, None] > y[None, :]).sum()
    igual = (x[:, None] == y[None, :]).sum()
    return float((mayor + 0.5 * igual) / (len(x) * len(y)))


def magnitud_a12(valor: float) -> str:
    d = abs(valor - 0.5)
    if d < 0.06:
        return "insignificante"
    if d < 0.14:
        return "pequeño"
    if d < 0.21:
        return "mediano"
    return "grande"


def mcc_por_iteracion(bitacora: pd.DataFrame, modelo: str) -> pd.Series:
    return bitacora[bitacora["modelo"] == modelo].set_index("iteracion")["mcc"].sort_index()


def comparar(matriz: pd.DataFrame, indicadores: pd.DataFrame, bitacora: pd.DataFrame,
             escenarios: dict, pesos: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = linea_base(indicadores)
    mejor = base[0]
    filas, ordenes = [], []
    for e, datos in escenarios.items():
        c = topsis(matriz, pesos[e])
        orden = ordenar(c)
        recomendado = orden[0]
        fila = {
            "escenario": e, "nombre": datos["nombre"],
            "recomendado_marco": recomendado, "recomendado_linea_base": mejor,
            "coincide_primer_lugar": recomendado == mejor,
            "kendall_tau": kendall(orden, base),
            "mcc_recomendado": indicadores.loc[recomendado, "mcc"],
            "mcc_linea_base": indicadores.loc[mejor, "mcc"],
        }
        if recomendado != mejor:
            a = mcc_por_iteracion(bitacora, recomendado)
            b = mcc_por_iteracion(bitacora, mejor)
            comunes = a.index.intersection(b.index)
            a, b = a.loc[comunes], b.loc[comunes]
            prueba = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            efecto = a12(a, b)
            fila.update(wilcoxon_p=float(prueba.pvalue), a12=efecto, magnitud=magnitud_a12(efecto),
                        diferencia_mediana_mcc=float((a - b).median()), pares=len(comunes))
        filas.append(fila)
        for pos, m in enumerate(orden, start=1):
            ordenes.append({"escenario": e, "posicion": pos, "modelo": m, "C": float(c[m])})
    for pos, m in enumerate(base, start=1):
        ordenes.append({"escenario": "Linea base", "posicion": pos, "modelo": m,
                        "C": float(indicadores.loc[m, "mcc"])})
    return pd.DataFrame(filas), pd.DataFrame(ordenes)


def estabilidad(matriz: pd.DataFrame, escenarios: dict, pesos: dict, simulaciones: int,
                variacion: float, semilla: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(semilla)
    resumen, frecuencias = [], []
    for e in escenarios:
        base = pesos[e]
        orden_original = ordenar(topsis(matriz, base))
        primeros, rhos = [], []
        for _ in range(simulaciones):
            factores = 1 + rng.uniform(-variacion, variacion, size=len(base))
            nuevos = {c: w * f for (c, w), f in zip(base.items(), factores)}
            total = sum(nuevos.values())
            nuevos = {c: w / total for c, w in nuevos.items()}
            orden = ordenar(topsis(matriz, nuevos))
            primeros.append(orden[0])
            rhos.append(spearman(orden_original, orden))
        primeros = pd.Series(primeros)
        rhos = np.array(rhos)
        resumen.append({
            "escenario": e, "primer_lugar_original": orden_original[0],
            "porcentaje_mantiene_primer_lugar": 100 * float((primeros == orden_original[0]).mean()),
            "spearman_media": float(rhos.mean()), "spearman_minima": float(rhos.min()),
            "porcentaje_orden_identico": 100 * float((rhos >= 1 - 1e-12).mean()),
        })
        for m, n in primeros.value_counts().items():
            frecuencias.append({"escenario": e, "modelo": m, "porcentaje_primer_lugar": 100 * n / simulaciones})
    return pd.DataFrame(resumen), pd.DataFrame(frecuencias)
