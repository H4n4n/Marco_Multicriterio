"""Pruebas de la normalización, los pesos ROC y TOPSIS (incluye el caso calculado a mano)."""

import numpy as np
import pandas as pd
import pytest

from marco.multicriterio import normalizar, ordenar, pesos_roc, topsis


def test_normalizacion_beneficio_y_costo():
    assert np.allclose(normalizar([2, 4, 6], "beneficio"), [0, 0.5, 1])
    assert np.allclose(normalizar([2, 4, 6], "costo"), [1, 0.5, 0])


def test_normalizacion_indicador_constante():
    # si todos los modelos empatan, el indicador no los distingue
    assert np.allclose(normalizar([10, 10, 10], "beneficio"), [1, 1, 1])


def test_pesos_roc_cinco_criterios():
    w = pesos_roc(["a", "b", "c", "d", "e"])
    # w1 = (1 + 1/2 + 1/3 + 1/4 + 1/5) / 5 = 0.4567 ; w5 = (1/5) / 5 = 0.04
    assert w["a"] == pytest.approx(0.456667, abs=1e-6)
    assert w["b"] == pytest.approx(0.256667, abs=1e-6)
    assert w["c"] == pytest.approx(0.156667, abs=1e-6)
    assert w["d"] == pytest.approx(0.090000, abs=1e-6)
    assert w["e"] == pytest.approx(0.040000, abs=1e-6)
    assert sum(w.values()) == pytest.approx(1.0)


def test_topsis_caso_calculado_a_mano():
    """Tres modelos, dos criterios ya normalizados y pesos 0.6 / 0.4.

    v = w * r:   A = (0.6, 0.0)   B = (0.0, 0.4)   C = (0.3, 0.2)
    ideal = (0.6, 0.4)   anti-ideal = (0.0, 0.0)
    A: D+ = 0.4,  D- = 0.6           -> C = 0.6 / 1.0 = 0.60
    B: D+ = 0.6,  D- = 0.4           -> C = 0.4 / 1.0 = 0.40
    C: D+ = D- = sqrt(0.09 + 0.04)   -> C = 0.50
    Orden: A, C, B
    """
    m = pd.DataFrame({"c1": [1.0, 0.0, 0.5], "c2": [0.0, 1.0, 0.5]}, index=["A", "B", "C"])
    c = topsis(m, {"c1": 0.6, "c2": 0.4})
    assert c["A"] == pytest.approx(0.60)
    assert c["B"] == pytest.approx(0.40)
    assert c["C"] == pytest.approx(0.50)
    assert ordenar(c) == ["A", "C", "B"]


def test_topsis_todo_el_peso_en_un_criterio_sigue_ese_criterio():
    m = pd.DataFrame({"c1": [0.2, 0.9, 0.5], "c2": [1.0, 0.0, 0.3]}, index=["A", "B", "C"])
    assert ordenar(topsis(m, {"c1": 1.0, "c2": 0.0})) == ["B", "C", "A"]
