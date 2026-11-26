"""Explicaciones SHAP de cada modelo entrenado.

- Regresión logística: explicador lineal.
- Random Forest y XGBoost: explicador de árboles (exacto).
- SVM y perceptrón multicapa: explicador por permutación, que sirve para
  cualquier modelo.

La importancia de cada atributo es el promedio del valor absoluto de SHAP en
las clases explicadas.
"""

from __future__ import annotations

import numpy as np
import shap


def transformar(pipeline, X):
    """Aplica los pasos previos al clasificador, sin SMOTE (que solo actúa al entrenar)."""
    for _, paso in pipeline.steps[:-1]:
        if hasattr(paso, "fit_resample"):
            continue
        X = paso.transform(X)
    return X


def importancias_shap(nombre, pipeline, X_fondo, X_explicar, evaluaciones=205, semilla=0):
    clf = pipeline.steps[-1][1]
    fondo = transformar(pipeline, X_fondo)
    datos = transformar(pipeline, X_explicar)
    if nombre == "lr":
        valores = shap.LinearExplainer(clf, fondo).shap_values(datos)
    elif nombre in ("rf", "xgb"):
        valores = shap.TreeExplainer(clf).shap_values(datos, check_additivity=False)
    else:
        def f(Z):
            return clf.predict_proba(Z)[:, 1]
        explicador = shap.PermutationExplainer(
            f, shap.maskers.Independent(fondo, max_samples=len(fondo)), seed=semilla
        )
        valores = explicador(datos, max_evals=evaluaciones, silent=True).values
    valores = np.asarray(valores)
    if valores.ndim == 3:          # (instancias, atributos, clases): se toma la clase defectuosa
        valores = valores[:, :, 1]
    return np.abs(valores).mean(axis=0)


def resumen_importancias(importancias, nombres, top=5, umbral=0.80):
    """Devuelve los `top` atributos principales y cuántos reúnen el `umbral` de la importancia."""
    orden = np.argsort(-importancias)
    principales = [nombres[i] for i in orden[:top]]
    total = importancias.sum()
    if total <= 0:
        return principales, len(nombres)
    acumulado = np.cumsum(importancias[orden]) / total
    n_umbral = int(np.searchsorted(acumulado, umbral - 1e-12) + 1)
    return principales, n_umbral
