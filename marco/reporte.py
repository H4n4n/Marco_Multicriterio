"""Tablas, figuras y reporte de cada ejecución (RF7)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import CRITERIOS, NOMBRES_CRITERIOS  # noqa: E402
from .modelos import NOMBRES  # noqa: E402

# Paleta categórica fija: el color sigue al modelo, nunca a su posición
COLOR_MODELO = {"lr": "#2a78d6", "svm": "#eb6834", "rf": "#1baf7a", "xgb": "#eda100", "mlp": "#e87ba4"}
TINTA, TINTA_2, REJILLA = "#0b0b0b", "#52514e", "#e4e3df"
AZUL = "#2a78d6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TINTA_2, "axes.labelcolor": TINTA, "xtick.color": TINTA_2,
    "ytick.color": TINTA_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def _guardar(fig, ruta: Path):
    fig.savefig(ruta, dpi=300)
    plt.close(fig)


def figura_mcc(bitacora: pd.DataFrame, orden: list[str], ruta: Path):
    fig, ax = plt.subplots(figsize=(6, 3))
    datos = [bitacora.loc[bitacora["modelo"] == m, "mcc"].to_numpy() for m in orden]
    caja = ax.boxplot(datos, vert=False, patch_artist=True, widths=0.5,
                      medianprops={"color": TINTA, "linewidth": 1.5},
                      flierprops={"marker": "o", "markersize": 3, "markerfacecolor": TINTA_2,
                                  "markeredgecolor": TINTA_2},
                      whiskerprops={"color": TINTA_2}, capprops={"color": TINTA_2})
    for p in caja["boxes"]:
        p.set(facecolor="#c9dcf3", edgecolor=AZUL, linewidth=1)
    ax.set_yticks(range(1, len(orden) + 1), [NOMBRES[m] for m in orden])
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=REJILLA, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(f"MCC en {bitacora['iteracion'].nunique()} iteraciones de bootstrap")
    _guardar(fig, ruta)


def figura_matriz(matriz: pd.DataFrame, ruta: Path, titulo_columnas=None, formato="{:.2f}", vmax=1.0):
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(matriz) + 1.0))
    valores = matriz.to_numpy(dtype=float)
    vmax = float(np.nanmax(valores)) if vmax is None else vmax
    ax.imshow(valores, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(matriz.shape[1]), titulo_columnas or list(matriz.columns))
    ax.set_yticks(range(matriz.shape[0]), [NOMBRES.get(m, m) for m in matriz.index])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    tope = vmax
    for i in range(valores.shape[0]):
        for j in range(valores.shape[1]):
            v = valores[i, j]
            ax.text(j, i, formato.format(v), ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 * max(tope, 1e-9) else TINTA)
    ax.xaxis.tick_top()
    _guardar(fig, ruta)


def figura_topsis(ordenes: pd.DataFrame, escenarios: dict, ruta: Path):
    paneles = list(escenarios) + ["Linea base"]
    fig, ejes = plt.subplots(1, len(paneles), figsize=(2.3 * len(paneles), 2.6), sharey=False)
    for ax, e in zip(ejes, paneles):
        d = ordenes[ordenes["escenario"] == e].sort_values("posicion")
        y = np.arange(len(d))
        colores = [AZUL if p == 1 else "#a9c6ec" for p in d["posicion"]]
        ax.barh(y, d["C"], color=colores, height=0.6, edgecolor="white", linewidth=2)
        ax.set_yticks(y, [NOMBRES[m].replace("Perceptrón multicapa", "MLP")
                          .replace("Regresión logística", "Reg. logística") for m in d["modelo"]])
        ax.invert_yaxis()
        for yi, v in zip(y, d["C"]):
            ax.text(v + 0.02, yi, f"{v:.2f}", va="center", fontsize=7, color=TINTA)
        titulo = "Línea base (MCC)" if e == "Linea base" else f"{e}. {escenarios[e]['nombre']}"
        ax.set_title(titulo, fontsize=9, color=TINTA)
        ax.set_xlim(0, 1.15 if e != "Linea base" else max(0.6, d["C"].max() * 1.3))
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True, color=REJILLA, linewidth=0.6)
        ax.set_axisbelow(True)
    ejes[0].set_xlabel("Índice de cercanía C")
    fig.tight_layout()
    _guardar(fig, ruta)


def figura_estabilidad(frecuencias: pd.DataFrame, escenarios: dict, modelos: list[str], ruta: Path):
    fig, ax = plt.subplots(figsize=(6, 0.55 * len(escenarios) + 1.0))
    for i, e in enumerate(escenarios):
        izquierda = 0.0
        d = frecuencias[frecuencias["escenario"] == e].set_index("modelo")["porcentaje_primer_lugar"]
        for m in modelos:
            v = float(d.get(m, 0.0))
            if v <= 0:
                continue
            ax.barh(i, v, left=izquierda, color=COLOR_MODELO[m], edgecolor="white", linewidth=2,
                    height=0.6, label=NOMBRES[m] if i == 0 or m not in ax.get_legend_handles_labels()[1] else None)
            if v >= 10:
                ax.text(izquierda + v / 2, i, f"{v:.0f} %", ha="center", va="center", fontsize=7, color=TINTA)
            izquierda += v
    ax.set_yticks(range(len(escenarios)), [f"{e}. {escenarios[e]['nombre']}" for e in escenarios])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Simulaciones en que el modelo queda en primer lugar (%)")
    manejadores, etiquetas = ax.get_legend_handles_labels()
    unicos = dict(zip(etiquetas, manejadores))
    ax.legend(unicos.values(), unicos.keys(), ncol=3, fontsize=7, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.35))
    ax.tick_params(axis="y", length=0)
    _guardar(fig, ruta)


def tabla_shap(bitacora: pd.DataFrame, modelos: list[str], cantidad: int = 8) -> pd.DataFrame:
    """Importancia SHAP mediana de cada atributo, expresada como proporción del total del modelo."""
    filas = {}
    for m in modelos:
        imp = pd.DataFrame([json.loads(t) for t in bitacora.loc[bitacora["modelo"] == m, "shap_importancias"]])
        proporcion = imp.div(imp.sum(axis=1), axis=0).median()
        filas[m] = proporcion
    tabla = pd.DataFrame(filas).T
    principales = tabla.mean().sort_values(ascending=False).index[:cantidad]
    return tabla[principales]


def _md(df: pd.DataFrame, decimales: int = 3) -> str:
    """Tabla en formato Markdown sin dependencias adicionales."""
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{decimales}f}")
    cab = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    filas = ["| " + " | ".join(map(str, r)) + " |" for r in d.astype(str).to_numpy()]
    return "\n".join([cab, sep, *filas])


def escribir_reporte(carpeta: Path, cfg, entorno, datos_resumen, resumen, indicadores, matriz, pesos,
                     comparacion, ordenes, estab, frecuencias, lista_i4, entre_versiones, verificacion):
    lineas = [
        f"# Reporte de ejecución ({cfg['modo']})", "",
        f"- Fecha: {entorno.get('fecha_hora', '')}",
        f"- Equipo: {entorno.get('procesador', '')}, {entorno.get('ram_total_gb', '')} GB de RAM, "
        f"{entorno.get('sistema_operativo', '')}",
        f"- Python {entorno.get('python', '')}; iteraciones: {cfg['iteraciones']}; "
        f"versión evaluada: {cfg['datos']['version_evaluacion']}; semilla base: {cfg['semilla_base']}", "",
        "## 1. Datos", "", _md(datos_resumen.drop(columns=["sha256"], errors="ignore")), "",
        "## 2. Indicadores por modelo (mediana de las iteraciones)", "",
        _md(indicadores.drop(columns=["nombre"]).reset_index(), 3), "",
        "Mediana y rango intercuartílico (q1–q3):", "",
        _md(resumen.dropna(subset=["q1"]), 4), "",
        "## 3. Matriz de decisión (puntuación de cada criterio, 0 a 1)", "", _md(matriz.reset_index()), "",
        "## 4. Pesos ROC por escenario", "",
        _md(pd.DataFrame(pesos).T.reset_index().rename(columns={"index": "escenario"})), "",
        "## 5. Marco frente a línea base", "", _md(comparacion), "",
        "Órdenes completos:", "", _md(ordenes), "",
        "## 6. Estabilidad ante cambios en los pesos", "", _md(estab, 1), "", _md(frecuencias, 1), "",
        "## 7. Lista de integración (I4)", "", _md(lista_i4), "",
    ]
    if entre_versiones is not None and not entre_versiones.empty:
        lineas += ["## 8. Prueba entre versiones (entrenamiento 1.3–1.6, prueba 1.7)", "",
                   _md(entre_versiones), ""]
    lineas += ["## 9. Verificación de requisitos", "", _md(verificacion), ""]
    (carpeta / "reporte.md").write_text("\n".join(lineas), encoding="utf-8")


def verificar_requisitos(carpeta: Path, cfg, datos_resumen, bitacora, indicadores, comparacion, estab):
    """Comprueba cada requisito funcional con una evidencia concreta (Fase 5 de la DSRM)."""
    esperado = cfg["iteraciones"] * len(cfg["modelos"])
    errores = carpeta / "errores.csv"
    n_err = len(pd.read_csv(errores)) if errores.exists() else 0
    archivos = ["bitacora.csv", "indicadores.csv", "matriz_decision.csv", "comparacion.csv",
                "estabilidad.csv", "reporte.md", "fig1_mcc.png", "fig3_topsis.png"]
    faltan = [a for a in archivos if not (carpeta / a).exists()]
    filas = [
        ("RF1", "Cargar y depurar los datos", bool((datos_resumen["tras_depurar"] > 0).all()),
         "datos_resumen.csv: " + ", ".join(f"{r.version}: {r.clases}→{r.tras_depurar}"
                                           for r in datos_resumen.itertuples())),
        ("RF2", "Entrenar y evaluar con un protocolo común", len(bitacora) == esperado,
         f"bitacora.csv: {len(bitacora)} de {esperado} filas; {n_err} errores registrados"),
        ("RF3", "Calcular los indicadores de los cinco criterios",
         bool(indicadores.drop(columns=["nombre"]).notna().all().all()),
         f"indicadores.csv: {indicadores.shape[0]} modelos, sin valores faltantes"),
        ("RF4", "Normalizar, ponderar y ordenar con TOPSIS", len(comparacion) == len(cfg["escenarios"]),
         f"ordenes.csv: un orden por cada uno de los {len(cfg['escenarios'])} escenarios"),
        ("RF5", "Comparar con el orden por métricas", "kendall_tau" in comparacion.columns,
         "comparacion.csv: primer lugar, tau de Kendall, Wilcoxon y A12"),
        ("RF6", "Analizar la estabilidad ante cambios en los pesos", len(estab) == len(cfg["escenarios"]),
         f"estabilidad.csv: {cfg['estabilidad']['simulaciones']} simulaciones por escenario"),
        ("RF7", "Mostrar y exportar los resultados", not faltan,
         "Archivos exportados en la carpeta de resultados; interfaz: streamlit run app.py"
         + (f" (faltan: {', '.join(faltan)})" if faltan else "")),
    ]
    return pd.DataFrame(filas, columns=["requisito", "descripcion", "cumple", "evidencia"])


def figuras_y_tablas(carpeta: Path, cfg, bitacora, indicadores, matriz, ordenes, frecuencias):
    base = ordenes[ordenes["escenario"] == "Linea base"].sort_values("posicion")["modelo"].tolist()
    figura_mcc(bitacora, base, carpeta / "fig1_mcc.png")
    figura_matriz(matriz, carpeta / "fig2_criterios.png", [NOMBRES_CRITERIOS[c] for c in CRITERIOS])
    figura_topsis(ordenes, cfg["escenarios"], carpeta / "fig3_topsis.png")
    figura_estabilidad(frecuencias, cfg["escenarios"], list(indicadores.index), carpeta / "fig4_estabilidad.png")
    shap_tabla = tabla_shap(bitacora, list(indicadores.index))
    shap_tabla.to_csv(carpeta / "shap_importancia.csv")
    figura_matriz(shap_tabla, carpeta / "fig5_shap.png", list(shap_tabla.columns), "{:.2f}", vmax=None)
