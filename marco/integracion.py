"""Instrumento I4: lista de verificación de integración (0 a 10 puntos).

Se aplica a cada modelo entrenado con todos los datos de la versión de
evaluación y con los hiperparámetros que más veces se eligieron en el bootstrap.
Cada ítem guarda su evidencia (archivo exportado, tamaño, tiempo, etc.).

Ítems (Tabla de la lista de verificación del artículo):
1. Uso desde Java: 2 si se exporta a ONNX y sus predicciones coinciden con las
   originales (ONNX Runtime tiene versión para Java); 1 si solo podría usarse
   mediante un servicio externo; 0 si no puede usarse.
2. Dependencias: bibliotecas de Python necesarias para usar el modelo
   (2: dos o menos; 1: de tres a cinco; 0: más de cinco).
3. Tamaño del modelo guardado (2: < 10 MB; 1: 10–100 MB; 0: > 100 MB).
4. Preprocesamiento por replicar al usar el modelo (2: ninguno o solo escalado;
   1: dos o tres pasos; 0: más de tres).
5. Automatización (2: se entrena y evalúa con un solo script, sin intervención,
   en menos de 10 minutos; 1: requiere ajustes manuales o más tiempo; 0: no se puede).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline as PipelineSklearn


# ---------- reglas de puntuación (funciones puras, probadas con pytest) ----------

def puntos_java(exportado: bool, verificado: bool, servicio_posible: bool = True) -> int:
    if exportado and verificado:
        return 2
    return 1 if servicio_posible else 0


def puntos_dependencias(n: int) -> int:
    return 2 if n <= 2 else (1 if n <= 5 else 0)


def puntos_tamano(mb: float) -> int:
    return 2 if mb < 10 else (1 if mb <= 100 else 0)


def puntos_preprocesamiento(pasos: int, solo_escalado: bool) -> int:
    if pasos == 0 or (pasos == 1 and solo_escalado):
        return 2
    return 1 if pasos <= 3 else 0


def puntos_automatizacion(segundos: float, automatico: bool = True) -> int:
    if not automatico:
        return 0
    return 2 if segundos < 600 else 1


# ---------- aplicación de la lista a un modelo ----------

def pipeline_de_uso(pipeline) -> PipelineSklearn:
    """Pipeline que se usaría en producción: el mismo, sin SMOTE (solo actúa al entrenar)."""
    pasos = [(n, p) for n, p in pipeline.steps if not hasattr(p, "fit_resample")]
    return PipelineSklearn(pasos)


def _registrar_convertidor_xgboost():
    from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
    from skl2onnx import update_registered_converter
    from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
    from xgboost import XGBClassifier

    update_registered_converter(
        XGBClassifier, "XGBoostXGBClassifier", calculate_linear_classifier_output_shapes,
        convert_xgboost, options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
    )


def exportar_onnx(pipeline_uso, X, ruta: Path):
    """Exporta a ONNX y comprueba que las probabilidades coinciden con las del modelo original."""
    import onnxruntime as ort
    from skl2onnx import to_onnx

    _registrar_convertidor_xgboost()
    X32 = X.astype(np.float32)
    modelo_onnx = to_onnx(pipeline_uso, X32[:1], options={"zipmap": False}, target_opset={"": 15, "ai.onnx.ml": 3})
    ruta.write_bytes(modelo_onnx.SerializeToString())
    sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    salidas = sesion.run(None, {sesion.get_inputs()[0].name: X32})
    prob_onnx = np.asarray(salidas[1])[:, 1]
    prob_original = pipeline_uso.predict_proba(X)[:, 1]
    diferencia = float(np.max(np.abs(prob_onnx - prob_original)))
    return diferencia


def bibliotecas_de_uso(pipeline_uso) -> list[str]:
    modulos = {"numpy"}
    for _, paso in pipeline_uso.steps:
        modulos.add(type(paso).__module__.split(".")[0])
    nombres = {"sklearn": "scikit-learn"}
    return sorted(nombres.get(m, m) for m in modulos)


def aplicar_lista(nombre, pipeline, X, carpeta: Path, segundos_ciclo: float, tolerancia=1e-3):
    """Devuelve una lista de ítems con puntaje y evidencia, y el puntaje total."""
    carpeta.mkdir(parents=True, exist_ok=True)
    uso = pipeline_de_uso(pipeline)
    items = []

    ruta_onnx = carpeta / f"{nombre}.onnx"
    try:
        diferencia = exportar_onnx(uso, X, ruta_onnx)
        exportado, verificado = True, diferencia <= tolerancia
        evidencia = (f"{ruta_onnx.name} ({ruta_onnx.stat().st_size / 1024:.0f} KB); diferencia máxima "
                     f"de probabilidad frente al original = {diferencia:.2e}")
    except Exception as e:  # noqa: BLE001
        exportado, verificado = False, False
        evidencia = f"No se pudo exportar a ONNX: {type(e).__name__}: {e}"[:300]
    items.append(("1. Uso desde Java", puntos_java(exportado, verificado), evidencia))

    libs = bibliotecas_de_uso(uso)
    items.append(("2. Dependencias", puntos_dependencias(len(libs)),
                  f"{len(libs)} bibliotecas: {', '.join(libs)}"))

    ruta_joblib = carpeta / f"{nombre}.joblib"
    joblib.dump(uso, ruta_joblib)
    mb = ruta_joblib.stat().st_size / 1024**2
    items.append(("3. Tamaño del modelo guardado", puntos_tamano(mb), f"{ruta_joblib.name}: {mb:.2f} MB"))

    previos = [type(p).__name__ for _, p in uso.steps[:-1]]
    solo_escalado = previos == ["StandardScaler"]
    items.append(("4. Preprocesamiento por replicar", puntos_preprocesamiento(len(previos), solo_escalado),
                  f"{len(previos)} paso(s): {', '.join(previos) if previos else 'ninguno'}"))

    items.append(("5. Automatización", puntos_automatizacion(segundos_ciclo),
                  f"Un solo comando (python -m marco ejecutar); ciclo de ajuste, entrenamiento y "
                  f"evaluación: mediana de {segundos_ciclo:.1f} s"))

    total = int(sum(p for _, p, _ in items))
    return items, total
