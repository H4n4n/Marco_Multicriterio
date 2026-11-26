"""Registro automático del entorno de ejecución (complementa la ficha I2)."""

from __future__ import annotations

import datetime as dt
import os
import platform
import sys
from importlib import metadata

import psutil

BIBLIOTECAS = [
    "numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "shap",
    "skl2onnx", "onnx", "onnxmltools", "onnxruntime", "psutil", "matplotlib", "streamlit",
    "pytest", "PyYAML",
]


def _version(paquete: str) -> str:
    try:
        return metadata.version(paquete)
    except metadata.PackageNotFoundError:
        return "no instalado"


def _procesador() -> str:
    nombre = platform.processor() or ""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for linea in f:
                    if linea.startswith("model name"):
                        return linea.split(":", 1)[1].strip()
        except OSError:
            pass
    if sys.platform == "win32":
        try:
            import winreg  # noqa: PLC0415
            clave = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return winreg.QueryValueEx(clave, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return nombre or "desconocido"


def registrar_entorno() -> dict:
    frecuencia = psutil.cpu_freq()
    return {
        "fecha_hora": dt.datetime.now().isoformat(timespec="seconds"),
        "sistema_operativo": f"{platform.system()} {platform.release()} ({platform.version()})",
        "procesador": _procesador(),
        "nucleos_fisicos": psutil.cpu_count(logical=False),
        "nucleos_logicos": os.cpu_count(),
        "frecuencia_mhz": round(frecuencia.max or frecuencia.current, 0) if frecuencia else None,
        "ram_total_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "python": sys.version.split()[0],
        "uso_gpu": "no (todos los modelos se ejecutan en el procesador)",
        "bibliotecas": {b: _version(b) for b in BIBLIOTECAS},
    }
