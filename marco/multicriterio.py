"""M4. Normalización, pesos ROC y TOPSIS (RF4).

1. Cada indicador se lleva a una escala de 0 a 1 con min–max (invertida si es un costo).
2. La puntuación de cada criterio es el promedio de sus indicadores normalizados.
3. Los pesos de cada escenario se calculan con el centroide de rango (ROC) a partir
   del orden de los criterios: w_k = (1/n) * sum_{i=k..n} 1/i.
4. TOPSIS: v_ij = w_j * r_ij; solución ideal = mejor valor de cada criterio;
   anti-ideal = peor valor; C_i = D_i^- / (D_i^+ + D_i^-).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import CRITERIOS
from .indicadores import INDICADORES


def normalizar(valores, sentido: str) -> np.ndarray:
    """Min–max a [0, 1]. Si todos los modelos tienen el mismo valor, el indicador
    no los distingue y todos reciben 1."""
    x = np.asarray(valores, dtype=float)
    minimo, maximo = np.nanmin(x), np.nanmax(x)
    if np.isclose(maximo, minimo):
        return np.ones_like(x)
    r = (x - minimo) / (maximo - minimo)
    return 1.0 - r if sentido == "costo" else r


def matriz_normalizada(indicadores: pd.DataFrame) -> pd.DataFrame:
    salida = pd.DataFrame(index=indicadores.index)
    for col, _, sentido, _ in INDICADORES:
        salida[col] = normalizar(indicadores[col].to_numpy(), sentido)
    return salida


def puntuaciones_criterios(indicadores: pd.DataFrame) -> pd.DataFrame:
    """Matriz de decisión: una fila por modelo y una columna por criterio (0 a 1)."""
    normal = matriz_normalizada(indicadores)
    matriz = pd.DataFrame(index=indicadores.index)
    for criterio in CRITERIOS:
        columnas = [c for c, crit, _, _ in INDICADORES if crit == criterio]
        matriz[criterio] = normal[columnas].mean(axis=1)
    return matriz


def pesos_roc(orden: list[str]) -> dict[str, float]:
    """Pesos del centroide de rango para un orden de criterios (del más al menos importante)."""
    n = len(orden)
    return {c: sum(1.0 / i for i in range(k, n + 1)) / n for k, c in enumerate(orden, start=1)}


def topsis(matriz: pd.DataFrame, pesos: dict[str, float]) -> pd.Series:
    """Índice de cercanía C_i de cada alternativa (todas las columnas son de beneficio)."""
    w = np.array([pesos[c] for c in matriz.columns], dtype=float)
    w = w / w.sum()
    v = matriz.to_numpy(dtype=float) * w
    ideal, anti = v.max(axis=0), v.min(axis=0)
    d_mas = np.sqrt(((v - ideal) ** 2).sum(axis=1))
    d_menos = np.sqrt(((v - anti) ** 2).sum(axis=1))
    total = d_mas + d_menos
    c = np.divide(d_menos, total, out=np.full_like(total, 0.5), where=total > 0)
    return pd.Series(c, index=matriz.index, name="C")


def ordenar(puntajes: pd.Series) -> list[str]:
    """Orden de mayor a menor; los empates se resuelven por orden alfabético para ser reproducibles."""
    return sorted(puntajes.index, key=lambda m: (-round(float(puntajes[m]), 12), m))


def pesos_escenarios(cfg: dict) -> dict[str, dict[str, float]]:
    return {e: pesos_roc(datos["orden"]) for e, datos in cfg["escenarios"].items()}
