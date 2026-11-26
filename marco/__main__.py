"""Punto de entrada del prototipo.

    python -m marco ejecutar            ejecución final (M1 a M5): 100 iteraciones sobre Ant 1.7
    python -m marco ejecutar --prueba   ejecución corta de verificación: 10 iteraciones sobre Ant 1.6
    python -m marco analizar            recalcula M3 a M5 a partir de una bitácora ya existente

Los resultados quedan en resultados/final o resultados/prueba. Si la ejecución
se interrumpe, al lanzarla de nuevo continúa donde se quedó.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

from . import datos as M1
from .comparacion import comparar, estabilidad
from .config import cargar_config
from .entorno import registrar_entorno
from .evaluacion import ejecutar_bootstrap, ejecutar_entre_versiones, preparar_datos
from .indicadores import calcular_indicadores, leer_bitacora
from .multicriterio import pesos_escenarios, puntuaciones_criterios
from .reporte import escribir_reporte, figuras_y_tablas, verificar_requisitos


def _carpeta(cfg, argumento):
    return Path(argumento) if argumento else Path("resultados") / cfg["modo"]


def _comprobar_config(carpeta: Path, cfg: dict, forzar: bool):
    guardada = carpeta / "config_usada.yaml"
    if guardada.exists():
        previa = yaml.safe_load(guardada.read_text(encoding="utf-8"))
        if previa != cfg and not forzar:
            sys.exit(f"La configuración cambió respecto de la ejecución guardada en {carpeta}.\n"
                     "Use otra carpeta (--carpeta) o --forzar si está seguro.")
    guardada.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")


def analizar(cfg: dict, carpeta: Path):
    print("[M3] Calculando indicadores y aplicando la lista de integración I4")
    d = cfg["datos"]
    evaluacion, _ = M1.preparar(d["carpeta"], [d["version_evaluacion"]])
    X, y = M1.matrices(evaluacion)
    bitacora = leer_bitacora(carpeta)
    indicadores, resumen, lista_i4 = calcular_indicadores(carpeta, X, y, cfg["semilla_base"], cfg["modelos"])
    indicadores.to_csv(carpeta / "indicadores.csv")
    resumen.to_csv(carpeta / "resumen_indicadores.csv", index=False)
    lista_i4.to_csv(carpeta / "lista_integracion.csv", index=False)

    print("[M4] Normalizando y ordenando con TOPSIS")
    matriz = puntuaciones_criterios(indicadores)
    matriz.to_csv(carpeta / "matriz_decision.csv")
    pesos = pesos_escenarios(cfg)
    pd.DataFrame(pesos).T.to_csv(carpeta / "pesos.csv")

    print("[M5] Comparando con la línea base y analizando la estabilidad")
    comp, ordenes = comparar(matriz, indicadores, bitacora, cfg["escenarios"], pesos)
    comp.to_csv(carpeta / "comparacion.csv", index=False)
    ordenes.to_csv(carpeta / "ordenes.csv", index=False)
    e = cfg["estabilidad"]
    estab, frec = estabilidad(matriz, cfg["escenarios"], pesos, e["simulaciones"], e["variacion"],
                              cfg["semilla_base"])
    estab.to_csv(carpeta / "estabilidad.csv", index=False)
    frec.to_csv(carpeta / "estabilidad_primer_lugar.csv", index=False)

    figuras_y_tablas(carpeta, cfg, bitacora, indicadores, matriz, ordenes, frec)
    entre = None
    ruta_entre = carpeta / "entre_versiones.csv"
    if ruta_entre.exists():
        entre = (pd.read_csv(ruta_entre).groupby("modelo")[["mcc", "auc", "recall"]]
                 .median().reset_index())
        entre.to_csv(carpeta / "entre_versiones_resumen.csv", index=False)
    datos_resumen = pd.read_csv(carpeta / "datos_resumen.csv", dtype={"version": str})
    entorno = json.loads((carpeta / "entorno.json").read_text(encoding="utf-8"))
    escribir_reporte(carpeta, cfg, entorno, datos_resumen, resumen, indicadores, matriz, pesos, comp,
                     ordenes, estab, frec, lista_i4, entre, pd.DataFrame())
    verif = verificar_requisitos(carpeta, cfg, datos_resumen, bitacora, indicadores, comp, estab)
    verif.to_csv(carpeta / "verificacion_requisitos.csv", index=False)
    escribir_reporte(carpeta, cfg, entorno, datos_resumen, resumen, indicadores, matriz, pesos, comp,
                     ordenes, estab, frec, lista_i4, entre, verif)
    print(f"\nListo. Resultados en {carpeta.resolve()}")
    print(comp[["escenario", "recomendado_marco", "recomendado_linea_base", "kendall_tau"]].to_string(index=False))


def ejecutar(cfg: dict, carpeta: Path, forzar: bool):
    carpeta.mkdir(parents=True, exist_ok=True)
    _comprobar_config(carpeta, cfg, forzar)
    entorno = registrar_entorno()
    ruta_entorno = carpeta / "entorno.json"
    if ruta_entorno.exists():
        previo = json.loads(ruta_entorno.read_text(encoding="utf-8"))
        if previo.get("procesador") != entorno["procesador"]:
            print("Aviso: el equipo es distinto al de la ejecución anterior; los tiempos no serán comparables.")
    else:
        ruta_entorno.write_text(json.dumps(entorno, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Equipo: {entorno['procesador']} | {entorno['ram_total_gb']} GB | Python {entorno['python']}")

    t0 = time.perf_counter()
    print("[M1] Cargando y depurando los datos")
    evaluacion, historicas = preparar_datos(cfg, carpeta)
    print(pd.read_csv(carpeta / "datos_resumen.csv")[["version", "clases", "tras_depurar"]].to_string(index=False))
    X, y = M1.matrices(evaluacion)
    ejecutar_bootstrap(cfg, carpeta, X, y, M1.METRICAS)
    if historicas is not None:
        Xh, yh = M1.matrices(historicas)
        ejecutar_entre_versiones(cfg, carpeta, Xh, yh, X, y)
    analizar(cfg, carpeta)
    print(f"Tiempo total: {(time.perf_counter() - t0) / 60:.1f} min")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m marco", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("accion", choices=["ejecutar", "analizar", "limpiar"])
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--prueba", action="store_true", help="10 iteraciones sobre la versión 1.6")
    p.add_argument("--carpeta", help="carpeta de resultados (por defecto resultados/final o resultados/prueba)")
    p.add_argument("--forzar", action="store_true")
    a = p.parse_args(argv)
    cfg = cargar_config(a.config, prueba=a.prueba)
    carpeta = _carpeta(cfg, a.carpeta)
    if a.accion == "ejecutar":
        ejecutar(cfg, carpeta, a.forzar)
    elif a.accion == "analizar":
        analizar(cfg, carpeta)
    else:
        shutil.rmtree(carpeta, ignore_errors=True)
        print(f"Se borró {carpeta}")


if __name__ == "__main__":
    main()
