"""M1. Datos: carga y depuración de las versiones de Apache Ant (RF1).

Regla de depuración (Sección de Muestra del artículo):
- se busca cada grupo de clases con las 20 métricas idénticas dentro de la misma versión;
- si el grupo tiene la misma etiqueta, se conserva una sola clase;
- si tiene etiquetas contradictorias, se elimina el grupo completo.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

METRICAS = [
    "wmc", "dit", "noc", "cbo", "rfc", "lcom", "ca", "ce", "npm", "lcom3",
    "loc", "dam", "moa", "mfa", "cam", "ic", "cbm", "amc", "max_cc", "avg_cc",
]


def ruta_version(carpeta: str | Path, version: str) -> Path:
    return Path(carpeta) / f"ant-{version}.csv"


def huella(ruta: str | Path) -> str:
    """SHA-256 del archivo: demuestra que se usaron los datos originales sin cambios."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(65536), b""):
            h.update(bloque)
    return h.hexdigest()


def cargar_version(carpeta: str | Path, version: str) -> pd.DataFrame:
    """Lee una versión y crea la etiqueta binaria `defectuosa` (bug > 0)."""
    df = pd.read_csv(ruta_version(carpeta, version))
    faltan = [c for c in METRICAS + ["name", "bug"] if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas en ant-{version}.csv: {faltan}")
    df = df[["name"] + METRICAS + ["bug"]].copy()
    df["defectuosa"] = (df["bug"] > 0).astype(int)
    df["version"] = version
    return df


def depurar(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aplica la regla de depuración y devuelve los datos limpios y un resumen."""
    if df[METRICAS].isna().any().any():
        raise ValueError("Hay valores faltantes en las métricas.")
    etiquetas = df.groupby(METRICAS, sort=False)["defectuosa"].transform("nunique")
    contradictorias = etiquetas > 1
    limpio = df[~contradictorias].drop_duplicates(subset=METRICAS, keep="first")
    resumen = {
        "version": str(df["version"].iloc[0]),
        "clases": int(len(df)),
        "defectuosas": int(df["defectuosa"].sum()),
        "porcentaje_defectuosas": round(100 * df["defectuosa"].mean(), 1),
        # clases cuyas métricas repiten las de otra clase de la misma versión
        "clases_repetidas": int(len(df) - len(df.drop_duplicates(subset=METRICAS))),
        "clases_en_grupos_contradictorios": int(contradictorias.sum()),
        "tras_depurar": int(len(limpio)),
        "defectuosas_tras_depurar": int(limpio["defectuosa"].sum()),
    }
    return limpio.reset_index(drop=True), resumen


def preparar(carpeta: str | Path, versiones: list[str]) -> tuple[pd.DataFrame, list[dict]]:
    """Carga y depura varias versiones; devuelve el conjunto unido y un resumen por versión."""
    partes, resumenes = [], []
    for v in versiones:
        limpio, res = depurar(cargar_version(carpeta, v))
        res["sha256"] = huella(ruta_version(carpeta, v))
        partes.append(limpio)
        resumenes.append(res)
    return pd.concat(partes, ignore_index=True), resumenes


def matrices(df: pd.DataFrame):
    """Separa atributos (X) y etiqueta (y)."""
    return df[METRICAS].to_numpy(dtype=float), df["defectuosa"].to_numpy(dtype=int)
