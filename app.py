"""M6. Interfaz del prototipo (RF7).

Ejecutar con:  streamlit run app.py

Muestra los resultados de una ejecución y permite elegir un escenario,
ajustar los pesos y ver cómo cambia el orden de los modelos.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from marco import CRITERIOS, NOMBRES_CRITERIOS
from marco.comparacion import estabilidad, kendall, linea_base
from marco.config import cargar_config
from marco.indicadores import INDICADORES
from marco.modelos import NOMBRES
from marco.multicriterio import ordenar, pesos_roc, topsis

st.set_page_config(page_title="Marco multicriterio", layout="wide")

RAIZ = Path("resultados")
carpetas = sorted([p for p in RAIZ.glob("*") if (p / "indicadores.csv").exists()],
                  key=lambda p: (p.name != "final", p.name))
if not carpetas:
    st.error("No hay resultados todavía. Ejecute primero: python -m marco ejecutar --prueba")
    st.stop()

with st.sidebar:
    st.header("Ejecución")
    carpeta = st.selectbox("Carpeta de resultados", carpetas, format_func=lambda p: p.name)
    cfg = cargar_config("config.yaml", prueba=(carpeta.name == "prueba"))
    entorno = json.loads((carpeta / "entorno.json").read_text(encoding="utf-8"))
    st.caption(f"Equipo: {entorno.get('procesador')}  \n"
               f"RAM: {entorno.get('ram_total_gb')} GB  \nPython {entorno.get('python')}  \n"
               f"Fecha: {entorno.get('fecha_hora')}")


@st.cache_data
def leer(ruta: str, **kw):
    return pd.read_csv(ruta, **kw)


indicadores = leer(str(carpeta / "indicadores.csv"), index_col=0)
matriz = leer(str(carpeta / "matriz_decision.csv"), index_col=0)
bitacora = leer(str(carpeta / "bitacora.csv"))
datos_resumen = leer(str(carpeta / "datos_resumen.csv"), dtype={"version": str})
base = linea_base(indicadores)


def nombre(m):
    return NOMBRES.get(m, m)


st.title("Marco multicriterio para seleccionar modelos de predicción de defectos")
st.caption(f"Apache Ant {cfg['datos']['version_evaluacion']} · {bitacora['iteracion'].nunique()} "
           f"iteraciones de bootstrap · {len(indicadores)} modelos · ejecución «{carpeta.name}»")

t_datos, t_modelos, t_marco, t_estab, t_integ, t_export = st.tabs(
    ["Datos", "Modelos", "Marco multicriterio", "Estabilidad", "Integración (I4)", "Exportar"])

with t_datos:
    st.subheader("Versiones de Apache Ant y depuración (M1)")
    st.dataframe(datos_resumen, hide_index=True, use_container_width=True)
    st.caption("sha256: huella de cada archivo original; demuestra que los datos no se modificaron.")

with t_modelos:
    st.subheader("Indicadores por modelo (M2 y M3)")
    st.caption("Mediana de las iteraciones. Sentido: «beneficio» = mayor es mejor; «costo» = menor es mejor.")
    tabla = indicadores[[c for c, *_ in INDICADORES]].copy()
    tabla.index = [nombre(m) for m in tabla.index]
    tabla.columns = [f"{d} [{s}]" for c, _, s, d in INDICADORES]
    st.dataframe(tabla.T.style.format("{:.3f}"), use_container_width=True)
    c1, c2 = st.columns(2)
    for col, archivo, titulo in [(c1, "fig1_mcc.png", "MCC por iteración"),
                                 (c2, "fig5_shap.png", "Importancia SHAP (proporción mediana)")]:
        if (carpeta / archivo).exists():
            col.markdown(f"**{titulo}**")
            col.image(str(carpeta / archivo), use_column_width=True)
    st.subheader("Matriz de decisión (puntuación de cada criterio, 0 a 1)")
    m = matriz.copy()
    m.index = [nombre(i) for i in m.index]
    m.columns = [NOMBRES_CRITERIOS[c] for c in m.columns]
    st.dataframe(m.style.format("{:.3f}").background_gradient(cmap="Blues", vmin=0, vmax=1),
                 use_container_width=True)

with t_marco:
    st.subheader("Elegir el escenario y los pesos (M4)")
    opciones = list(cfg["escenarios"]) + ["Personalizado"]
    escenario = st.radio("Escenario", opciones, horizontal=True,
                         format_func=lambda e: e if e == "Personalizado" else f"{e}. {cfg['escenarios'][e]['nombre']}")
    if escenario == "Personalizado":
        modo = st.radio("Cómo definir los pesos", ["Por orden de importancia (ROC)", "Manual"], horizontal=True)
        if modo.startswith("Por orden"):
            orden = st.multiselect("Ordene los criterios del más al menos importante", CRITERIOS,
                                   default=CRITERIOS, format_func=lambda c: NOMBRES_CRITERIOS[c])
            if len(orden) != len(CRITERIOS):
                st.warning("Seleccione los cinco criterios.")
                st.stop()
            pesos = pesos_roc(orden)
        else:
            cols = st.columns(len(CRITERIOS))
            crudos = {c: col.slider(NOMBRES_CRITERIOS[c], 0.0, 1.0, 0.2, 0.01)
                      for c, col in zip(CRITERIOS, cols)}
            total = sum(crudos.values()) or 1.0
            pesos = {c: v / total for c, v in crudos.items()}
    else:
        pesos = pesos_roc(cfg["escenarios"][escenario]["orden"])
        st.caption("Orden de importancia: " + " > ".join(NOMBRES_CRITERIOS[c]
                                                         for c in cfg["escenarios"][escenario]["orden"]))
    st.write("Pesos usados (suman 1):")
    st.dataframe(pd.DataFrame([{NOMBRES_CRITERIOS[c]: round(pesos[c], 3) for c in CRITERIOS}]),
                 hide_index=True)

    c = topsis(matriz[CRITERIOS], pesos)
    orden_marco = ordenar(c)
    resultado = pd.DataFrame({
        "Posición": range(1, len(orden_marco) + 1),
        "Modelo": [nombre(m) for m in orden_marco],
        "Índice de cercanía C": [round(float(c[m]), 3) for m in orden_marco],
        "Posición en la línea base (MCC)": [base.index(m) + 1 for m in orden_marco],
    })
    izq, der = st.columns([3, 2])
    izq.dataframe(resultado, hide_index=True, use_container_width=True)
    grafico = resultado.assign(Modelo=[f"{p}. {m}" for p, m in zip(resultado["Posición"], resultado["Modelo"])])
    izq.bar_chart(grafico.set_index("Modelo")["Índice de cercanía C"], horizontal=True, color="#2a78d6")
    der.metric("Modelo recomendado por el marco", nombre(orden_marco[0]))
    der.metric("Modelo recomendado por la línea base", nombre(base[0]))
    der.metric("τ de Kendall entre ambos órdenes", f"{kendall(orden_marco, base):.2f}")
    if orden_marco[0] == base[0]:
        der.success("Ambos procedimientos eligen el mismo modelo.")
    else:
        d = indicadores.loc[orden_marco[0], "mcc"] - indicadores.loc[base[0], "mcc"]
        der.info(f"El marco elige otro modelo; su MCC mediano difiere en {d:+.3f}.")

with t_estab:
    st.subheader("Estabilidad de la selección ante cambios en los pesos (M5)")
    if (carpeta / "estabilidad.csv").exists():
        st.dataframe(leer(str(carpeta / "estabilidad.csv")), hide_index=True, use_container_width=True)
    if (carpeta / "fig4_estabilidad.png").exists():
        st.image(str(carpeta / "fig4_estabilidad.png"), width=700)
    st.markdown("**Probar con los pesos elegidos en la pestaña anterior**")
    variacion = st.slider("Variación máxima de cada peso", 0.05, 0.50, 0.20, 0.05)
    simulaciones = st.select_slider("Simulaciones", [200, 500, 1000], value=500)
    if st.button("Calcular estabilidad"):
        res, frec = estabilidad(matriz[CRITERIOS], {"actual": {}}, {"actual": pesos}, simulaciones,
                                variacion, cfg["semilla_base"])
        r = res.iloc[0]
        st.write(f"El primer lugar ({nombre(r['primer_lugar_original'])}) se mantuvo en "
                 f"**{r['porcentaje_mantiene_primer_lugar']:.1f} %** de las simulaciones; "
                 f"ρ de Spearman media = {r['spearman_media']:.2f}.")
        frec["modelo"] = frec["modelo"].map(nombre)
        st.dataframe(frec.drop(columns="escenario"), hide_index=True)

with t_integ:
    st.subheader("Lista de verificación de integración (I4)")
    lista = leer(str(carpeta / "lista_integracion.csv"))
    lista["modelo"] = lista["modelo"].map(nombre)
    st.dataframe(lista, hide_index=True, use_container_width=True)
    st.caption("Los modelos exportados (.onnx y .joblib) están en la carpeta «modelos» de la ejecución.")

with t_export:
    st.subheader("Descargar resultados")
    archivos = sorted(p for p in carpeta.glob("*") if p.is_file())
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for p in carpeta.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(carpeta.parent))
    st.download_button("Descargar todo (.zip)", buffer.getvalue(), file_name=f"resultados_{carpeta.name}.zip")
    exportar = resultado.copy()
    st.download_button("Descargar el orden actual (.csv)", exportar.to_csv(index=False).encode("utf-8"),
                       file_name=f"orden_{escenario}.csv")
    for p in archivos:
        st.download_button(p.name, p.read_bytes(), file_name=p.name, key=str(p))
