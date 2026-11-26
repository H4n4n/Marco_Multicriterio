"""M2. Evaluación de los modelos (RF2) y bitácora de ejecuciones (instrumento I3).

Protocolo de cada iteración i (semilla = semilla_base + i):
1. Bootstrap fuera de muestra: se sortean n clases con reemplazo para entrenar y
   se prueba con las que no salieron sorteadas. Todos los modelos usan la misma
   muestra en la misma iteración, así que sus resultados se pueden comparar en pares.
2. Ajuste de hiperparámetros con validación cruzada interna, solo con los datos
   de entrenamiento (escalado y SMOTE incluidos en el pipeline).
3. Entrenamiento final con los hiperparámetros elegidos, midiendo tiempo y memoria.
4. Rendimiento (MCC, AUC, recall), tiempo de inferencia y explicación SHAP.
5. Escalabilidad: se repite el entrenamiento con el 25 % de los datos de entrenamiento.

Cada resultado se escribe de inmediato en bitacora.csv. Si la ejecución se
interrumpe, al volver a lanzarla continúa donde se quedó.
"""

from __future__ import annotations

import csv
import json
import os
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import make_scorer, matthews_corrcoef, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from . import datos as M1
from .explicacion import importancias_shap, resumen_importancias
from .medicion import Medidor, medir_inferencia
from .memoria import medir_memoria_aislada
from .modelos import REJILLAS, crear_pipeline

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore")  # también en los procesos del ajuste en paralelo

CAMPOS = [
    "modelo", "iteracion", "semilla", "intento", "n_entrenamiento", "n_prueba",
    "defectuosas_prueba", "hiperparametros", "mcc", "auc", "recall",
    "t_ajuste_s", "t_entrenamiento_s", "t_inferencia_ms_1000", "memoria_mb",
    "t_entrenamiento_25_s", "memoria_25_mb", "shap_top", "shap_n_80", "shap_importancias",
    "fecha_hora",
]

PUNTAJE_MCC = make_scorer(matthews_corrcoef)


def muestra_bootstrap(y: np.ndarray, semilla: int, minimo_clase: int = 6):
    """Índices de entrenamiento (con reemplazo) y de prueba (fuera de muestra)."""
    rng = np.random.default_rng(semilla)
    n = len(y)
    for _ in range(1000):
        entrenamiento = rng.integers(0, n, n)
        prueba = np.setdiff1d(np.arange(n), entrenamiento)
        ok_prueba = len(np.unique(y[prueba])) == 2
        ok_entrenamiento = np.bincount(y[entrenamiento], minlength=2).min() >= minimo_clase
        if ok_prueba and ok_entrenamiento:
            return entrenamiento, prueba
    raise RuntimeError("No se pudo obtener una muestra bootstrap válida.")


def submuestra_estratificada(y: np.ndarray, fraccion: float, semilla: int) -> np.ndarray:
    """Posiciones de una submuestra que conserva la proporción de clases."""
    rng = np.random.default_rng(semilla)
    seleccion = []
    for clase in (0, 1):
        posiciones = np.flatnonzero(y == clase)
        k = max(int(round(fraccion * len(posiciones))), 1)
        seleccion.append(rng.choice(posiciones, size=k, replace=False))
    return np.sort(np.concatenate(seleccion))


def _ajustar_smote(pipeline, y):
    """SMOTE necesita más vecinos que ejemplos minoritarios; se ajusta si la muestra es pequeña."""
    minoritarios = np.bincount(y, minlength=2).min()
    if minoritarios <= 5:
        pipeline.set_params(smote__k_neighbors=max(minoritarios - 1, 1))
    return pipeline


def elegir_hiperparametros(nombre, X, y, semilla, cfg):
    busqueda = GridSearchCV(
        crear_pipeline(nombre, semilla),
        REJILLAS[nombre],
        scoring=PUNTAJE_MCC,
        cv=StratifiedKFold(cfg["evaluacion"]["pliegues_ajuste"], shuffle=True, random_state=semilla),
        n_jobs=cfg["evaluacion"]["n_jobs_ajuste"],
        refit=False,
        error_score=np.nan,
    )
    busqueda.fit(X, y)
    return busqueda.best_params_


def entrenar(nombre, parametros, X, y, semilla):
    pipeline = _ajustar_smote(crear_pipeline(nombre, semilla).set_params(**parametros), y)
    with Medidor() as m:
        pipeline.fit(X, y)
    return pipeline, m.segundos, m.mb


def metricas(y_real, probabilidad, umbral):
    prediccion = (probabilidad >= umbral).astype(int)
    return {
        "mcc": float(matthews_corrcoef(y_real, prediccion)),
        "auc": float(roc_auc_score(y_real, probabilidad)),
        "recall": float(recall_score(y_real, prediccion, zero_division=0)),
    }


def evaluar_iteracion(nombre, X, y, entrenamiento, prueba, semilla, cfg, nombres_atributos):
    ev, sh = cfg["evaluacion"], cfg["shap"]
    Xtr, ytr, Xte, yte = X[entrenamiento], y[entrenamiento], X[prueba], y[prueba]

    t0 = time.perf_counter()
    parametros = elegir_hiperparametros(nombre, Xtr, ytr, semilla, cfg)
    t_ajuste = time.perf_counter() - t0

    modelo, t_entrenamiento, memoria = entrenar(nombre, parametros, Xtr, ytr, semilla)
    if ev.get("memoria_aislada", True):
        memoria = medir_memoria_aislada(nombre, parametros, Xtr, ytr, semilla)
    probabilidad = modelo.predict_proba(Xte)[:, 1]
    resultado = metricas(yte, probabilidad, ev["umbral"])
    t_inferencia = medir_inferencia(modelo.predict_proba, Xte, ev["repeticiones_inferencia"])

    pos25 = submuestra_estratificada(ytr, ev["fraccion_escalabilidad"], semilla)
    _, t25, mem25 = entrenar(nombre, parametros, Xtr[pos25], ytr[pos25], semilla)
    if ev.get("memoria_aislada", True):
        mem25 = medir_memoria_aislada(nombre, parametros, Xtr[pos25], ytr[pos25], semilla)

    rng = np.random.default_rng(semilla)
    fondo = Xtr[rng.choice(len(Xtr), size=min(sh["fondo"], len(Xtr)), replace=False)]
    explicar = Xte[rng.choice(len(Xte), size=min(sh["instancias"], len(Xte)), replace=False)]
    imp = importancias_shap(nombre, modelo, fondo, explicar, sh["evaluaciones"], semilla)
    principales, n80 = resumen_importancias(imp, nombres_atributos, sh["top"], sh["umbral_importancia"])

    return {
        "n_entrenamiento": len(entrenamiento),
        "n_prueba": len(prueba),
        "defectuosas_prueba": int(yte.sum()),
        "hiperparametros": json.dumps({k.replace("clf__", ""): v for k, v in parametros.items()},
                                      default=str),
        **resultado,
        "t_ajuste_s": t_ajuste,
        "t_entrenamiento_s": t_entrenamiento,
        "t_inferencia_ms_1000": t_inferencia,
        "memoria_mb": memoria,
        "t_entrenamiento_25_s": t25,
        "memoria_25_mb": mem25,
        "shap_top": json.dumps(principales),
        "shap_n_80": n80,
        "shap_importancias": json.dumps({a: round(float(v), 6) for a, v in zip(nombres_atributos, imp)}),
    }


class Bitacora:
    """Archivo CSV donde cada fila es un modelo en una iteración."""

    def __init__(self, ruta: Path, campos: list[str], clave: str = "iteracion"):
        self.ruta, self.campos, self.clave = Path(ruta), campos, clave
        self.hechos = set()
        if self.ruta.exists():
            previo = pd.read_csv(self.ruta)
            self.hechos = {(m, int(k)) for m, k in zip(previo["modelo"], previo[clave])}

    def agregar(self, fila: dict):
        nuevo = not self.ruta.exists()
        with open(self.ruta, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.campos)
            if nuevo:
                w.writeheader()
            w.writerow({c: fila.get(c, "") for c in self.campos})
        self.hechos.add((fila["modelo"], int(fila[self.clave])))


def registrar_error(carpeta: Path, modelo, iteracion, semilla, intento, error: str):
    ruta = carpeta / "errores.csv"
    nuevo = not ruta.exists()
    with open(ruta, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["modelo", "iteracion", "semilla", "intento", "error", "fecha_hora"])
        w.writerow([modelo, iteracion, semilla, intento, error, pd.Timestamp.now().isoformat()])


def _con_reintento(carpeta, modelo, iteracion, semilla, funcion):
    """Ejecuta; si falla, repite una vez con la misma semilla. Ambos intentos quedan registrados."""
    for intento in (1, 2):
        try:
            return intento, funcion()
        except Exception:  # noqa: BLE001
            registrar_error(carpeta, modelo, iteracion, semilla, intento, traceback.format_exc(limit=3))
    return None, None


def _hms(segundos: float) -> str:
    segundos = int(segundos)
    return f"{segundos // 3600:d} h {segundos % 3600 // 60:02d} min"


def ejecutar_bootstrap(cfg, carpeta: Path, X, y, nombres_atributos):
    bitacora = Bitacora(carpeta / "bitacora.csv", CAMPOS)
    modelos, n_iter = cfg["modelos"], cfg["iteraciones"]
    total = n_iter * len(modelos)
    pendientes = total - len(bitacora.hechos)
    hechos_ahora, t_inicio = 0, time.perf_counter()
    print(f"[M2] Bootstrap: {n_iter} iteraciones x {len(modelos)} modelos "
          f"({len(bitacora.hechos)} ya registradas, {pendientes} pendientes)")
    for i in range(n_iter):
        semilla = cfg["semilla_base"] + i
        entrenamiento, prueba = muestra_bootstrap(y, semilla)
        for nombre in modelos:
            if (nombre, i) in bitacora.hechos:
                continue
            intento, fila = _con_reintento(
                carpeta, nombre, i, semilla,
                lambda: evaluar_iteracion(nombre, X, y, entrenamiento, prueba, semilla, cfg,
                                          nombres_atributos),
            )
            if fila is None:
                print(f"  ! {nombre} iteración {i}: falló dos veces (ver errores.csv)")
                continue
            fila.update(modelo=nombre, iteracion=i, semilla=semilla, intento=intento,
                        fecha_hora=pd.Timestamp.now().isoformat(timespec="seconds"))
            bitacora.agregar(fila)
            hechos_ahora += 1
            transcurrido = time.perf_counter() - t_inicio
            restante = transcurrido / hechos_ahora * (pendientes - hechos_ahora)
            print(f"  iteración {i + 1:3d}/{n_iter}  {nombre:4s}  MCC={fila['mcc']:.3f}  "
                  f"transcurrido {_hms(transcurrido)}, restante aprox. {_hms(restante)}", flush=True)


CAMPOS_VERSIONES = ["modelo", "repeticion", "semilla", "hiperparametros", "mcc", "auc", "recall",
                    "t_entrenamiento_s", "fecha_hora"]


def ejecutar_entre_versiones(cfg, carpeta: Path, X_hist, y_hist, X_nueva, y_nueva):
    """Entrena con las versiones 1.3–1.6 y prueba con la 1.7 (uso real del modelo)."""
    bitacora = Bitacora(carpeta / "entre_versiones.csv", CAMPOS_VERSIONES, clave="repeticion")
    repeticiones = cfg["evaluacion"]["repeticiones_entre_versiones"]
    print(f"[M2] Prueba entre versiones: {repeticiones} repeticiones x {len(cfg['modelos'])} modelos")
    for r in range(repeticiones):
        semilla = cfg["semilla_base"] + 10_000 + r
        for nombre in cfg["modelos"]:
            if (nombre, r) in bitacora.hechos:
                continue

            def correr():
                parametros = elegir_hiperparametros(nombre, X_hist, y_hist, semilla, cfg)
                modelo, t, _ = entrenar(nombre, parametros, X_hist, y_hist, semilla)
                res = metricas(y_nueva, modelo.predict_proba(X_nueva)[:, 1], cfg["evaluacion"]["umbral"])
                return {"hiperparametros": json.dumps(
                    {k.replace("clf__", ""): v for k, v in parametros.items()}, default=str),
                    **res, "t_entrenamiento_s": t}

            _, fila = _con_reintento(carpeta, nombre, f"versiones-{r}", semilla, correr)
            if fila is None:
                continue
            fila.update(modelo=nombre, repeticion=r, semilla=semilla,
                        fecha_hora=pd.Timestamp.now().isoformat(timespec="seconds"))
            bitacora.agregar(fila)
            print(f"  repetición {r + 1}/{repeticiones}  {nombre:4s}  MCC={fila['mcc']:.3f}", flush=True)


def preparar_datos(cfg, carpeta: Path):
    """M1 dentro de la ejecución: depura los datos y guarda su resumen y huellas."""
    d = cfg["datos"]
    evaluacion, res_eval = M1.preparar(d["carpeta"], [d["version_evaluacion"]])
    historicas = [v for v in d["versiones_entrenamiento"] if v < d["version_evaluacion"]]
    if cfg["modo"] == "prueba":
        historicas = []
    hist, res_hist = (M1.preparar(d["carpeta"], historicas) if historicas else (None, []))
    pd.DataFrame(res_hist + res_eval).to_csv(carpeta / "datos_resumen.csv", index=False)
    return evaluacion, hist
