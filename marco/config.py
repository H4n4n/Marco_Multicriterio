"""Lectura de config.yaml."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def cargar_config(ruta: str | Path = "config.yaml", prueba: bool = False) -> dict:
    """Lee la configuración. En modo prueba aplica los valores de la sección `prueba`."""
    with open(ruta, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg["modo"] = "prueba" if prueba else "final"
    if prueba:
        cfg["iteraciones"] = cfg["prueba"]["iteraciones"]
        cfg["datos"]["version_evaluacion"] = cfg["prueba"]["version_evaluacion"]
    return cfg
