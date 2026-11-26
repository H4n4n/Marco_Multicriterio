"""Medición de tiempo y memoria.

La memoria se mide como el aumento máximo de la memoria residente (RSS) del
proceso mientras se entrena el modelo. Un hilo la consulta cada 2 ms. Así se
cuenta también la memoria que reservan bibliotecas escritas en C/C++ (por
ejemplo XGBoost), que otras herramientas no ven.
"""

from __future__ import annotations

import gc
import threading
import time

import psutil
from threadpoolctl import threadpool_limits

MB = 1024 * 1024


class Medidor:
    """Contexto que mide segundos y MB adicionales de memoria pico."""

    def __init__(self, intervalo: float = 0.002):
        self.intervalo = intervalo
        self.proceso = psutil.Process()
        self.segundos = 0.0
        self.mb = 0.0

    def _vigilar(self):
        while not self._parar.is_set():
            rss = self.proceso.memory_info().rss
            if rss > self._pico:
                self._pico = rss
            time.sleep(self.intervalo)

    def __enter__(self):
        # Primero se prepara todo lo que usa memoria propia (límite de hilos y vigilante),
        # y recién después se toma la memoria base, para no contarlo como parte del modelo.
        self._limite = threadpool_limits(limits=1)  # un hilo para todos los modelos
        self._limite.__enter__()
        self._pico = 0
        self._parar = threading.Event()
        self._hilo = threading.Thread(target=self._vigilar, daemon=True)
        self._hilo.start()
        time.sleep(self.intervalo * 2)
        gc.collect()
        self._base = self.proceso.memory_info().rss
        self._pico = self._base
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.segundos = time.perf_counter() - self._t0
        self._limite.__exit__(*exc)
        self._parar.set()
        self._hilo.join()
        pico = max(self._pico, self.proceso.memory_info().rss)
        self.mb = max(pico - self._base, 0) / MB
        return False


def medir_inferencia(funcion, X, repeticiones: int = 5) -> float:
    """Mediana del tiempo de inferencia, en milisegundos por cada 1 000 clases."""
    tiempos = []
    with threadpool_limits(limits=1):
        for _ in range(repeticiones):
            t0 = time.perf_counter()
            funcion(X)
            tiempos.append(time.perf_counter() - t0)
    tiempos.sort()
    mediana = tiempos[len(tiempos) // 2]
    return 1000.0 * mediana * (1000.0 / len(X))
