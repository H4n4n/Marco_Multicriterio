"""M3. Indicadores de los cinco criterios y matriz de decisión (RF3).

Lee la bitácora del bootstrap y resume cada indicador con su mediana y su rango
intercuartílico (RIC). Añade la transparencia de cada modelo, la estabilidad de
sus explicaciones (índice de Jaccard), la escalabilidad y el puntaje de la
lista de integración I4.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluacion import entrenar
from .integracion import aplicar_lista
from .modelos import NOMBRES, TRANSPARENCIA

# (indicador, criterio, sentido, descripción y unidad)
INDICADORES = [
    ("mcc", "rendimiento", "beneficio", "MCC (−1 a 1)"),
    ("auc", "rendimiento", "beneficio", "AUC-ROC (0 a 1)"),
    ("recall", "rendimiento", "beneficio", "Recall de la clase defectuosa (0 a 1)"),
    ("transparencia", "interpretabilidad", "beneficio", "Transparencia intrínseca (1 a 3)"),
    ("shap_n_80", "interpretabilidad", "costo", "Atributos con el 80 % de la importancia SHAP"),
    ("jaccard", "interpretabilidad", "beneficio", "Estabilidad de los 5 atributos principales (Jaccard)"),
    ("t_entrenamiento_s", "costo", "costo", "Tiempo de entrenamiento (s)"),
    ("t_inferencia_ms_1000", "costo", "costo", "Tiempo de inferencia por 1 000 clases (ms)"),
    ("memoria_mb", "costo", "costo", "Memoria máxima (MB)"),
    ("razon_tiempo", "escalabilidad", "costo", "Crecimiento del tiempo de 25 % a 100 % (razón)"),
    ("razon_memoria", "escalabilidad", "costo", "Crecimiento de la memoria de 25 % a 100 % (razón)"),
    ("integracion", "integracion", "beneficio", "Puntaje de la lista de integración I4 (0 a 10)"),
]

MINIMO_MB = 0.1  # resolución mínima para la razón de memoria


def jaccard_promedio(conjuntos: list[set]) -> float:
    """Promedio del índice de Jaccard entre todos los pares de iteraciones."""
    if len(conjuntos) < 2:
        return 1.0
    valores = [len(a & b) / len(a | b) for a, b in itertools.combinations(conjuntos, 2)]
    return float(np.mean(valores))


def leer_bitacora(carpeta: Path) -> pd.DataFrame:
    return pd.read_csv(Path(carpeta) / "bitacora.csv")


def cuartiles(serie: pd.Series) -> tuple[float, float, float]:
    return float(serie.median()), float(serie.quantile(0.25)), float(serie.quantile(0.75))


def hiperparametros_frecuentes(bitacora: pd.DataFrame, modelo: str) -> dict:
    texto = bitacora.loc[bitacora["modelo"] == modelo, "hiperparametros"].mode().iloc[0]
    parametros = json.loads(texto)
    convertidos = {}
    for k, v in parametros.items():
        if isinstance(v, list):
            v = tuple(v)
        if v == "None":
            v = None
        convertidos[f"clf__{k}"] = v
    return convertidos


def calcular_indicadores(carpeta: Path, X, y, semilla: int, modelos: list[str]):
    """Devuelve (indicadores por modelo, resumen con mediana y RIC, lista I4 con evidencias)."""
    carpeta = Path(carpeta)
    b = leer_bitacora(carpeta)
    filas, resumen, lista = [], [], []
    for m in modelos:
        d = b[b["modelo"] == m]
        if d.empty:
            continue
        fila = {"modelo": m, "nombre": NOMBRES[m], "iteraciones": len(d)}
        for col in ["mcc", "auc", "recall", "t_entrenamiento_s", "t_inferencia_ms_1000", "memoria_mb",
                    "shap_n_80"]:
            med, q1, q3 = cuartiles(d[col])
            fila[col] = med
            resumen.append({"modelo": m, "indicador": col, "mediana": med, "q1": q1, "q3": q3})
        fila["transparencia"] = TRANSPARENCIA[m]
        fila["jaccard"] = jaccard_promedio([set(json.loads(t)) for t in d["shap_top"]])
        fila["razon_tiempo"] = d["t_entrenamiento_s"].median() / d["t_entrenamiento_25_s"].median()
        fila["razon_memoria"] = (max(d["memoria_mb"].median(), MINIMO_MB)
                                 / max(d["memoria_25_mb"].median(), MINIMO_MB))
        for col in ["transparencia", "jaccard", "razon_tiempo", "razon_memoria"]:
            resumen.append({"modelo": m, "indicador": col, "mediana": fila[col], "q1": np.nan, "q3": np.nan})

        # Lista de integración I4 sobre el modelo entrenado con todos los datos
        parametros = hiperparametros_frecuentes(b, m)
        modelo_final, _, _ = entrenar(m, parametros, X, y, semilla)
        ciclo = float((d["t_ajuste_s"] + d["t_entrenamiento_s"]).median())
        items, total = aplicar_lista(m, modelo_final, X, carpeta / "modelos", ciclo)
        for item, puntos, evidencia in items:
            lista.append({"modelo": m, "item": item, "puntos": puntos, "evidencia": evidencia})
        lista.append({"modelo": m, "item": "Total", "puntos": total, "evidencia": ""})
        fila["integracion"] = total
        resumen.append({"modelo": m, "indicador": "integracion", "mediana": total, "q1": np.nan, "q3": np.nan})
        filas.append(fila)

    indicadores = pd.DataFrame(filas).set_index("modelo")
    return indicadores, pd.DataFrame(resumen), pd.DataFrame(lista)
