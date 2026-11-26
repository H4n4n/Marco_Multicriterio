"""Pruebas de la depuración de datos (M1) y del protocolo de evaluación (M2)."""

import numpy as np
import pandas as pd

from marco import datos as M1
from marco.evaluacion import muestra_bootstrap, submuestra_estratificada


def test_depuracion_reproduce_la_tabla_del_articulo():
    esperado = {"1.3": 125, "1.4": 175, "1.5": 290, "1.6": 347, "1.7": 724}
    for v, n in esperado.items():
        _, res = M1.depurar(M1.cargar_version("data/raw", v))
        assert res["tras_depurar"] == n, v
    historicas, _ = M1.preparar("data/raw", ["1.3", "1.4", "1.5", "1.6"])
    assert len(historicas) == 937


def test_depuracion_sin_repetidos_ni_contradicciones():
    limpio, _ = M1.depurar(M1.cargar_version("data/raw", "1.7"))
    assert not limpio.duplicated(subset=M1.METRICAS).any()
    assert len(M1.METRICAS) == 20


def test_regla_de_etiquetas_contradictorias():
    base = {m: 1.0 for m in M1.METRICAS}
    df = pd.DataFrame([
        {**base, "name": "A", "bug": 0}, {**base, "name": "B", "bug": 2},   # contradictorias: se eliminan
        {**base, "wmc": 5.0, "name": "C", "bug": 1}, {**base, "wmc": 5.0, "name": "D", "bug": 3},  # se deja una
        {**base, "wmc": 9.0, "name": "E", "bug": 0},
    ])
    df["defectuosa"] = (df["bug"] > 0).astype(int)
    df["version"] = "x"
    limpio, res = M1.depurar(df)
    assert sorted(limpio["name"]) == ["C", "E"]
    assert res["clases_en_grupos_contradictorios"] == 2


def test_bootstrap_fuera_de_muestra():
    y = np.array([0] * 80 + [1] * 20)
    entrenamiento, prueba = muestra_bootstrap(y, semilla=1)
    assert len(entrenamiento) == len(y)
    assert set(prueba).isdisjoint(set(entrenamiento))
    assert set(np.unique(y[prueba])) == {0, 1}
    # misma semilla, misma muestra (reproducibilidad)
    e2, p2 = muestra_bootstrap(y, semilla=1)
    assert np.array_equal(entrenamiento, e2) and np.array_equal(prueba, p2)


def test_submuestra_conserva_proporcion():
    y = np.array([0] * 400 + [1] * 100)
    pos = submuestra_estratificada(y, 0.25, semilla=3)
    assert len(pos) == 125
    assert y[pos].sum() == 25
