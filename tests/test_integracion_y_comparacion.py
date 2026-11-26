"""Pruebas de la lista de integración (I4) y de las medidas de comparación (M5)."""

import pandas as pd
import pytest

from marco.comparacion import a12, kendall, linea_base, spearman
from marco.indicadores import jaccard_promedio
from marco.integracion import (
    puntos_automatizacion, puntos_dependencias, puntos_java, puntos_preprocesamiento, puntos_tamano,
)


def test_reglas_de_la_lista_de_integracion():
    assert puntos_java(True, True) == 2
    assert puntos_java(True, False) == 1
    assert puntos_java(False, False, servicio_posible=False) == 0
    assert [puntos_dependencias(n) for n in (2, 3, 5, 6)] == [2, 1, 1, 0]
    assert [puntos_tamano(mb) for mb in (9.9, 10, 100, 100.1)] == [2, 1, 1, 0]
    assert puntos_preprocesamiento(0, False) == 2
    assert puntos_preprocesamiento(1, True) == 2
    assert puntos_preprocesamiento(2, False) == 1
    assert puntos_preprocesamiento(4, False) == 0
    assert puntos_automatizacion(599) == 2
    assert puntos_automatizacion(601) == 1
    assert puntos_automatizacion(10, automatico=False) == 0


def test_a12():
    assert a12([3, 4, 5], [0, 1, 2]) == 1.0
    assert a12([1, 2], [1, 2]) == 0.5
    assert a12([0, 1], [2, 3]) == 0.0


def test_kendall_y_spearman():
    assert kendall(["a", "b", "c"], ["a", "b", "c"]) == pytest.approx(1.0)
    assert kendall(["a", "b", "c"], ["c", "b", "a"]) == pytest.approx(-1.0)
    assert spearman(["a", "b", "c"], ["a", "c", "b"]) == pytest.approx(0.5)


def test_jaccard():
    assert jaccard_promedio([{1, 2}, {1, 2}]) == 1.0
    assert jaccard_promedio([{1, 2}, {2, 3}]) == pytest.approx(1 / 3)


def test_linea_base_ordena_por_mcc():
    ind = pd.DataFrame({"mcc": [0.3, 0.5, 0.5], "auc": [0.7, 0.6, 0.8]}, index=["x", "y", "z"])
    assert linea_base(ind) == ["z", "y", "x"]   # empate en MCC: decide el AUC


def test_exportacion_onnx_funciona_en_este_equipo(tmp_path):
    """Si falla, la lista I4 daría 1 punto en vez de 2 en el ítem 1 por un problema del equipo,
    no del modelo. En Windows suele resolverse instalando el Visual C++ Redistributable."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from marco.integracion import exportar_onnx

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = (X[:, 0] > 0).astype(int)
    modelo = Pipeline([("escalado", StandardScaler()), ("clf", LogisticRegression())]).fit(X, y)
    assert exportar_onnx(modelo, X, tmp_path / "m.onnx") < 1e-3
