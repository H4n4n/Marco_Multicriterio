"""Marco multicriterio para seleccionar modelos de IA de predicción de defectos.

Módulos (ver Tabla de módulos del artículo):
    M1 datos.py         carga y depuración de Apache Ant
    M2 evaluacion.py    evaluación de los modelos con bootstrap fuera de muestra
    M3 indicadores.py   indicadores de los cinco criterios y matriz de decisión
                        (integracion.py: lista de verificación I4)
    M4 multicriterio.py normalización, pesos ROC y TOPSIS
    M5 comparacion.py   línea base, comparación y estabilidad
    M6 app.py           interfaz web (Streamlit), en la raíz del repositorio
"""

__version__ = "1.0.0"

CRITERIOS = ["rendimiento", "interpretabilidad", "costo", "escalabilidad", "integracion"]

NOMBRES_CRITERIOS = {
    "rendimiento": "Rendimiento",
    "interpretabilidad": "Interpretabilidad",
    "costo": "Costo",
    "escalabilidad": "Escalabilidad",
    "integracion": "Integración",
}
