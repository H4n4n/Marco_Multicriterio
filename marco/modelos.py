"""Definición de los cinco modelos y de sus rejillas de hiperparámetros.

Cada modelo es un pipeline: [escalado] -> SMOTE -> clasificador.
SMOTE vive dentro del pipeline, así que solo se aplica a los datos con que se
entrena (nunca al conjunto de prueba). Los modelos basados en árboles no
necesitan escalado.

Durante la medición de tiempos todos los clasificadores usan un solo hilo,
para que sus tiempos sean comparables entre sí.
"""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

NOMBRES = {
    "lr": "Regresión logística",
    "svm": "SVM",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "mlp": "Perceptrón multicapa",
}

# Transparencia intrínseca (Tabla de operacionalización): 3 lineal, 2 árboles, 1 caja negra
TRANSPARENCIA = {"lr": 3, "svm": 1, "rf": 2, "xgb": 2, "mlp": 1}

# Rejillas pequeñas, para que el estudio sea viable en una computadora común
REJILLAS = {
    "lr": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
    "svm": {"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.01]},
    "rf": {"clf__max_depth": [None, 10], "clf__min_samples_leaf": [1, 5]},
    "xgb": {"clf__max_depth": [3, 6], "clf__learning_rate": [0.05, 0.1]},
    "mlp": {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-4, 1e-2]},
}


def _clasificador(nombre: str, semilla: int):
    if nombre == "lr":
        return LogisticRegression(max_iter=5000, random_state=semilla)
    if nombre == "svm":
        return SVC(kernel="rbf", probability=True, random_state=semilla)
    if nombre == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=semilla)
    if nombre == "xgb":
        return XGBClassifier(
            n_estimators=200, tree_method="hist", n_jobs=1, random_state=semilla,
            eval_metric="logloss",
        )
    if nombre == "mlp":
        return MLPClassifier(max_iter=1000, random_state=semilla)
    raise ValueError(f"Modelo desconocido: {nombre}")


def necesita_escalado(nombre: str) -> bool:
    return nombre in ("lr", "svm", "mlp")


def crear_pipeline(nombre: str, semilla: int) -> Pipeline:
    pasos = []
    if necesita_escalado(nombre):
        pasos.append(("escalado", StandardScaler()))
    pasos.append(("smote", SMOTE(random_state=semilla)))
    pasos.append(("clf", _clasificador(nombre, semilla)))
    return Pipeline(pasos)
