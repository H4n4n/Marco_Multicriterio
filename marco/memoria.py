"""Medición de memoria en un proceso nuevo.

Dentro de un proceso que ya entrenó otros modelos, la memoria liberada se
reutiliza y el aumento de memoria se subestima. Por eso cada medición de
memoria se hace en un proceso de Python recién creado, que solo carga las
bibliotecas, recibe los datos, entrena el modelo una vez y devuelve el pico.

Uso interno:  python -m marco.memoria   (lee los datos por la entrada estándar)
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys


def _pico_sistema() -> int | None:
    """Pico de memoria del proceso según el sistema operativo, en bytes."""
    try:
        if sys.platform == "win32":
            import psutil  # noqa: PLC0415
            return psutil.Process().memory_info().peak_wset
        import resource  # noqa: PLC0415
        pico = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return pico if sys.platform == "darwin" else pico * 1024
    except Exception:  # noqa: BLE001
        return None


def _trabajador():
    from .evaluacion import _ajustar_smote  # noqa: PLC0415
    from .medicion import MB, Medidor  # noqa: PLC0415
    from .modelos import crear_pipeline  # noqa: PLC0415

    tarea = pickle.load(sys.stdin.buffer)
    pipeline = _ajustar_smote(
        crear_pipeline(tarea["nombre"], tarea["semilla"]).set_params(**tarea["parametros"]),
        tarea["y"],
    )
    # Calentamiento: un entrenamiento con 24 clases carga las partes de las bibliotecas que se
    # inicializan al primer uso, para que la medición refleje solo el costo de los datos.
    import numpy as np  # noqa: PLC0415
    y = tarea["y"]
    rng = np.random.default_rng(0)
    pequena = np.concatenate([rng.choice(np.flatnonzero(y == c), 12, replace=False) for c in (0, 1)])
    calentamiento = _ajustar_smote(
        crear_pipeline(tarea["nombre"], tarea["semilla"]).set_params(**tarea["parametros"]), y[pequena])
    calentamiento.fit(tarea["X"][pequena], y[pequena])
    del calentamiento
    pico_antes = _pico_sistema()
    with Medidor() as m:
        pipeline.fit(tarea["X"], tarea["y"])
    pico_despues = _pico_sistema()
    mb = m.mb
    if pico_antes is not None and pico_despues is not None:
        mb = max(mb, (pico_despues - pico_antes) / MB)
    print(json.dumps({"memoria_mb": mb}))


def medir_memoria_aislada(nombre, parametros, X, y, semilla) -> float:
    datos = pickle.dumps({"nombre": nombre, "parametros": parametros, "X": X, "y": y,
                          "semilla": semilla})
    salida = subprocess.run(
        [sys.executable, "-m", "marco.memoria"], input=datos, capture_output=True, check=True,
    )
    return float(json.loads(salida.stdout.decode().strip().splitlines()[-1])["memoria_mb"])


if __name__ == "__main__":
    _trabajador()
