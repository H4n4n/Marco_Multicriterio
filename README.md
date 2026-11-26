# Marco multicriterio para seleccionar modelos de IA de predicción de defectos

Prototipo del artículo *«Marco multicriterio estandarizado para seleccionar modelos de inteligencia
artificial para detección de defectos en proyectos de código abierto, Lima 2026»*
(Daniel Duran Lee y Evers Alarcón Carmona, Taller de Investigación – Software).

El prototipo evalúa cinco modelos (regresión logística, SVM, Random Forest, XGBoost y perceptrón
multicapa) sobre las métricas de clase de **Apache Ant 1.3–1.7** (repositorio PROMISE). Mide cinco
criterios (rendimiento, interpretabilidad, costo computacional, escalabilidad y facilidad de
integración), los combina con **TOPSIS** según tres escenarios de uso y compara la selección con la
que se obtiene usando solo métricas predictivas (línea base por MCC).

## Módulos

| Módulo | Archivo | Qué hace | Requisito |
|---|---|---|---|
| M1. Datos | `marco/datos.py` | Carga Ant y elimina clases con métricas repetidas o etiquetas contradictorias | RF1 |
| M2. Evaluación | `marco/evaluacion.py` | 100 iteraciones de *bootstrap* fuera de muestra, SMOTE solo en entrenamiento, ajuste de hiperparámetros, métricas, tiempos, memoria y SHAP; escribe la bitácora (I3) | RF2 |
| M3. Indicadores | `marco/indicadores.py`, `marco/integracion.py` | Resume los indicadores (mediana y RIC), calcula Jaccard, escalabilidad y la lista de integración (I4) con exportación a ONNX | RF3 |
| M4. Multicriterio | `marco/multicriterio.py` | Normalización min–max, pesos ROC y TOPSIS | RF4 |
| M5. Comparación | `marco/comparacion.py`, `marco/reporte.py` | Línea base, τ de Kendall, Wilcoxon, Â12, Monte Carlo y ρ de Spearman; tablas, figuras y reporte | RF5, RF6 |
| M6. Interfaz | `app.py` | Aplicación web local (Streamlit): elegir escenario, ajustar pesos y exportar | RF7 |

Toda la configuración que afecta a los resultados (semillas, iteraciones, escenarios, rejillas)
está en `config.yaml` y en `marco/modelos.py`.

## Instalación

Requiere **Python 3.11** (no se necesita tarjeta gráfica).

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

En Windows también puede usar los archivos de la carpeta `scripts/` (doble clic). La guía paso a
paso está en [`docs/GUIA_DE_USO.md`](docs/GUIA_DE_USO.md).

## Uso

```bash
pytest                                  # pruebas unitarias (incluye un caso de TOPSIS calculado a mano)
python -m marco ejecutar --prueba       # verificación: 10 iteraciones sobre Ant 1.6
python -m marco ejecutar                # ejecución final: 100 iteraciones sobre Ant 1.7 + prueba entre versiones
streamlit run app.py                    # interfaz
```

La ejecución final puede tardar alrededor de una hora y media. Si se interrumpe, basta con volver a
lanzar el mismo comando: continúa desde la última fila de la bitácora.

## Resultados que se generan

En `resultados/final/` (o `resultados/prueba/`):

| Archivo | Contenido |
|---|---|
| `entorno.json`, `config_usada.yaml`, `datos_resumen.csv` | Equipo, versiones, configuración y datos usados (con huella SHA-256) |
| `bitacora.csv` | Instrumento I3: una fila por modelo e iteración, con semilla, hiperparámetros, métricas, tiempos, memoria y SHAP |
| `errores.csv` | Ejecuciones fallidas y su reintento (solo si hubo alguna) |
| `entre_versiones.csv` | Entrenamiento con 1.3–1.6 y prueba con 1.7 |
| `indicadores.csv`, `resumen_indicadores.csv` | Indicadores de cada modelo (mediana y RIC) |
| `lista_integracion.csv`, `modelos/` | Instrumento I4 con su evidencia y los modelos exportados (`.onnx`, `.joblib`) |
| `matriz_decision.csv`, `pesos.csv` | Puntuación de cada criterio y pesos ROC |
| `comparacion.csv`, `ordenes.csv` | Marco frente a línea base en cada escenario |
| `estabilidad.csv`, `estabilidad_primer_lugar.csv` | Análisis Monte Carlo |
| `verificacion_requisitos.csv` | Cumplimiento de RF1–RF7 con su evidencia |
| `fig1_mcc.png` … `fig5_shap.png` | Figuras para el artículo |
| `reporte.md` | Resumen de toda la ejecución |

## Resultados del artículo

La carpeta `resultados/final/` contiene la ejecución final usada en el artículo: 500 corridas (100
iteraciones × 5 modelos), sin errores, en 50.3 minutos, en un equipo con AMD Ryzen 7 8700F, 16 GB de
RAM, Windows 10 Pro 22H2 y Python 3.11.9 (detalle en `entorno.json`).

Los análisis complementarios de la Fase 5 (estadístico W de Wilcoxon, intervalo de confianza
*bootstrap* de la diferencia de MCC, peso del rendimiento a partir del cual cambia el primer lugar y
sensibilidad con el rendimiento medido solo por el MCC) se reproducen con:

```bash
python scripts/analisis_complementario.py resultados/final
```

## Reproducibilidad

- La iteración *i* usa la semilla `semilla_base + i`; todos los modelos usan la misma muestra en la misma iteración.
- Las versiones de las bibliotecas están fijadas en `requirements.txt`.
- Los tiempos se miden con un solo hilo para todos los modelos; la memoria se mide en un proceso nuevo para cada entrenamiento.
- Los tiempos y la memoria dependen del equipo: por eso `entorno.json` registra el equipo usado.

## Datos

Los archivos de `data/raw/` son las métricas de Apache Ant del repositorio PROMISE
(ver `data/README.md`). Apache Ant se distribuye con licencia Apache 2.0.

## Licencia

Código bajo licencia MIT (ver `LICENSE`).
