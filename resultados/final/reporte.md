# Reporte de ejecución (final)

- Fecha: 2026-11-13T11:21:00
- Equipo: AMD Ryzen 7 8700F 8-Core Processor, 15.6 GB de RAM, Windows 10 (10.0.19045)
- Python 3.11.9; iteraciones: 100; versión evaluada: 1.7; semilla base: 2026

## 1. Datos

| version | clases | defectuosas | porcentaje_defectuosas | clases_repetidas | clases_en_grupos_contradictorios | tras_depurar | defectuosas_tras_depurar |
|---|---|---|---|---|---|---|---|
| 1.3 | 125 | 20 | 16.000 | 0 | 0 | 125 | 20 |
| 1.4 | 178 | 40 | 22.500 | 2 | 2 | 175 | 38 |
| 1.5 | 293 | 32 | 10.900 | 3 | 0 | 290 | 32 |
| 1.6 | 351 | 92 | 26.200 | 4 | 0 | 347 | 92 |
| 1.7 | 745 | 166 | 22.300 | 21 | 0 | 724 | 166 |

## 2. Indicadores por modelo (mediana de las iteraciones)

| modelo | iteraciones | mcc | auc | recall | t_entrenamiento_s | t_inferencia_ms_1000 | memoria_mb | shap_n_80 | transparencia | jaccard | razon_tiempo | razon_memoria | integracion |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lr | 100 | 0.419 | 0.797 | 0.664 | 0.004 | 0.344 | 1.154 | 9.000 | 3 | 0.307 | 1.448 | 1.257 | 10 |
| svm | 100 | 0.319 | 0.734 | 0.492 | 0.083 | 20.169 | 3.643 | 12.000 | 1 | 0.244 | 10.391 | 3.910 | 10 |
| rf | 100 | 0.458 | 0.820 | 0.571 | 0.285 | 18.172 | 3.504 | 11.000 | 2 | 0.565 | 2.157 | 2.259 | 10 |
| xgb | 100 | 0.416 | 0.795 | 0.537 | 0.139 | 4.245 | 5.879 | 12.000 | 2 | 0.411 | 2.535 | 1.551 | 10 |
| mlp | 100 | 0.354 | 0.743 | 0.493 | 0.612 | 0.526 | 1.176 | 13.000 | 1 | 0.261 | 3.204 | 1.254 | 10 |

Mediana y rango intercuartílico (q1–q3):

| modelo | indicador | mediana | q1 | q3 |
|---|---|---|---|---|
| lr | mcc | 0.4194 | 0.3789 | 0.4531 |
| lr | auc | 0.7966 | 0.7700 | 0.8181 |
| lr | recall | 0.6638 | 0.6185 | 0.7059 |
| lr | t_entrenamiento_s | 0.0037 | 0.0034 | 0.0045 |
| lr | t_inferencia_ms_1000 | 0.3442 | 0.3290 | 0.3563 |
| lr | memoria_mb | 1.1543 | 1.1211 | 1.1953 |
| lr | shap_n_80 | 9.0000 | 8.0000 | 10.0000 |
| svm | mcc | 0.3186 | 0.2607 | 0.3678 |
| svm | auc | 0.7345 | 0.7101 | 0.7593 |
| svm | recall | 0.4915 | 0.4333 | 0.5515 |
| svm | t_entrenamiento_s | 0.0827 | 0.0797 | 0.0856 |
| svm | t_inferencia_ms_1000 | 20.1689 | 19.2210 | 21.1796 |
| svm | memoria_mb | 3.6426 | 3.4443 | 3.8398 |
| svm | shap_n_80 | 12.0000 | 11.0000 | 13.0000 |
| rf | mcc | 0.4578 | 0.4208 | 0.4988 |
| rf | auc | 0.8198 | 0.8049 | 0.8367 |
| rf | recall | 0.5714 | 0.5294 | 0.6154 |
| rf | t_entrenamiento_s | 0.2846 | 0.2781 | 0.2906 |
| rf | t_inferencia_ms_1000 | 18.1720 | 17.8045 | 18.6376 |
| rf | memoria_mb | 3.5039 | 3.2881 | 3.6699 |
| rf | shap_n_80 | 11.0000 | 11.0000 | 12.0000 |
| xgb | mcc | 0.4157 | 0.3792 | 0.4546 |
| xgb | auc | 0.7950 | 0.7766 | 0.8161 |
| xgb | recall | 0.5365 | 0.4981 | 0.5667 |
| xgb | t_entrenamiento_s | 0.1388 | 0.1302 | 0.1634 |
| xgb | t_inferencia_ms_1000 | 4.2446 | 3.9685 | 4.3916 |
| xgb | memoria_mb | 5.8789 | 3.9365 | 6.4551 |
| xgb | shap_n_80 | 12.0000 | 12.0000 | 13.0000 |
| mlp | mcc | 0.3537 | 0.3169 | 0.3930 |
| mlp | auc | 0.7427 | 0.7178 | 0.7616 |
| mlp | recall | 0.4926 | 0.4545 | 0.5282 |
| mlp | t_entrenamiento_s | 0.6117 | 0.5736 | 0.7296 |
| mlp | t_inferencia_ms_1000 | 0.5258 | 0.5049 | 0.5448 |
| mlp | memoria_mb | 1.1758 | 1.0850 | 1.2666 |
| mlp | shap_n_80 | 13.0000 | 12.0000 | 13.0000 |

## 3. Matriz de decisión (puntuación de cada criterio, 0 a 1)

| modelo | rendimiento | interpretabilidad | costo | escalabilidad | integracion |
|---|---|---|---|---|---|
| lr | 0.817 | 0.732 | 1.000 | 0.999 | 1.000 |
| svm | 0.000 | 0.083 | 0.448 | 0.000 | 1.000 |
| rf | 0.821 | 0.667 | 0.381 | 0.771 | 1.000 |
| xgb | 0.556 | 0.423 | 0.527 | 0.883 | 1.000 |
| mlp | 0.119 | 0.018 | 0.662 | 0.902 | 1.000 |

## 4. Pesos ROC por escenario

| escenario | costo | rendimiento | escalabilidad | integracion | interpretabilidad |
|---|---|---|---|---|---|
| E1 | 0.457 | 0.257 | 0.157 | 0.090 | 0.040 |
| E2 | 0.090 | 0.257 | 0.040 | 0.157 | 0.457 |
| E3 | 0.090 | 0.257 | 0.457 | 0.157 | 0.040 |

## 5. Marco frente a línea base

| escenario | nombre | recomendado_marco | recomendado_linea_base | coincide_primer_lugar | kendall_tau | mcc_recomendado | mcc_linea_base | wilcoxon_p | a12 | magnitud | diferencia_mediana_mcc | pares |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | Poco cómputo | lr | rf | False | 0.600 | 0.419 | 0.458 | 0.000 | 0.295 | mediano | -0.043 | 100 |
| E2 | Explicabilidad | lr | rf | False | 0.800 | 0.419 | 0.458 | 0.000 | 0.295 | mediano | -0.043 | 100 |
| E3 | Crecimiento | lr | rf | False | 0.600 | 0.419 | 0.458 | 0.000 | 0.295 | mediano | -0.043 | 100 |

Órdenes completos:

| escenario | posicion | modelo | C |
|---|---|---|---|
| E1 | 1 | lr | 0.997 |
| E1 | 2 | xgb | 0.480 |
| E1 | 3 | rf | 0.461 |
| E1 | 4 | mlp | 0.447 |
| E1 | 5 | svm | 0.078 |
| E2 | 1 | lr | 0.998 |
| E2 | 2 | rf | 0.851 |
| E2 | 3 | xgb | 0.593 |
| E2 | 4 | mlp | 0.125 |
| E2 | 5 | svm | 0.076 |
| E3 | 1 | lr | 0.998 |
| E3 | 2 | xgb | 0.815 |
| E3 | 3 | rf | 0.777 |
| E3 | 4 | mlp | 0.685 |
| E3 | 5 | svm | 0.013 |
| Linea base | 1 | rf | 0.458 |
| Linea base | 2 | lr | 0.419 |
| Linea base | 3 | xgb | 0.416 |
| Linea base | 4 | mlp | 0.354 |
| Linea base | 5 | svm | 0.319 |

## 6. Estabilidad ante cambios en los pesos

| escenario | primer_lugar_original | porcentaje_mantiene_primer_lugar | spearman_media | spearman_minima | porcentaje_orden_identico |
|---|---|---|---|---|---|
| E1 | lr | 100.0 | 0.9 | 0.7 | 52.2 |
| E2 | lr | 100.0 | 1.0 | 1.0 | 100.0 |
| E3 | lr | 100.0 | 1.0 | 0.9 | 98.8 |

| escenario | modelo | porcentaje_primer_lugar |
|---|---|---|
| E1 | lr | 100.0 |
| E2 | lr | 100.0 |
| E3 | lr | 100.0 |

## 7. Lista de integración (I4)

| modelo | item | puntos | evidencia |
|---|---|---|---|
| lr | 1. Uso desde Java | 2 | lr.onnx (1 KB); diferencia máxima de probabilidad frente al original = 1.13e-07 |
| lr | 2. Dependencias | 2 | 2 bibliotecas: numpy, scikit-learn |
| lr | 3. Tamaño del modelo guardado | 2 | lr.joblib: 0.00 MB |
| lr | 4. Preprocesamiento por replicar | 2 | 1 paso(s): StandardScaler |
| lr | 5. Automatización | 2 | Un solo comando (python -m marco ejecutar); ciclo de ajuste, entrenamiento y evaluación: mediana de 0.0 s |
| lr | Total | 10 |  |
| svm | 1. Uso desde Java | 2 | svm.onnx (57 KB); diferencia máxima de probabilidad frente al original = 7.34e-06 |
| svm | 2. Dependencias | 2 | 2 bibliotecas: numpy, scikit-learn |
| svm | 3. Tamaño del modelo guardado | 2 | svm.joblib: 0.10 MB |
| svm | 4. Preprocesamiento por replicar | 2 | 1 paso(s): StandardScaler |
| svm | 5. Automatización | 2 | Un solo comando (python -m marco ejecutar); ciclo de ajuste, entrenamiento y evaluación: mediana de 0.2 s |
| svm | Total | 10 |  |
| rf | 1. Uso desde Java | 2 | rf.onnx (1868 KB); diferencia máxima de probabilidad frente al original = 1.65e-07 |
| rf | 2. Dependencias | 2 | 2 bibliotecas: numpy, scikit-learn |
| rf | 3. Tamaño del modelo guardado | 2 | rf.joblib: 3.89 MB |
| rf | 4. Preprocesamiento por replicar | 2 | 0 paso(s): ninguno |
| rf | 5. Automatización | 2 | Un solo comando (python -m marco ejecutar); ciclo de ajuste, entrenamiento y evaluación: mediana de 0.6 s |
| rf | Total | 10 |  |
| xgb | 1. Uso desde Java | 2 | xgb.onnx (223 KB); diferencia máxima de probabilidad frente al original = 1.71e-07 |
| xgb | 2. Dependencias | 2 | 2 bibliotecas: numpy, xgboost |
| xgb | 3. Tamaño del modelo guardado | 2 | xgb.joblib: 0.36 MB |
| xgb | 4. Preprocesamiento por replicar | 2 | 0 paso(s): ninguno |
| xgb | 5. Automatización | 2 | Un solo comando (python -m marco ejecutar); ciclo de ajuste, entrenamiento y evaluación: mediana de 0.4 s |
| xgb | Total | 10 |  |
| mlp | 1. Uso desde Java | 2 | mlp.onnx (15 KB); diferencia máxima de probabilidad frente al original = 2.47e-07 |
| mlp | 2. Dependencias | 2 | 2 bibliotecas: numpy, scikit-learn |
| mlp | 3. Tamaño del modelo guardado | 2 | mlp.joblib: 0.09 MB |
| mlp | 4. Preprocesamiento por replicar | 2 | 1 paso(s): StandardScaler |
| mlp | 5. Automatización | 2 | Un solo comando (python -m marco ejecutar); ciclo de ajuste, entrenamiento y evaluación: mediana de 1.6 s |
| mlp | Total | 10 |  |

## 8. Prueba entre versiones (entrenamiento 1.3–1.6, prueba 1.7)

| modelo | mcc | auc | recall |
|---|---|---|---|
| lr | 0.445 | 0.803 | 0.684 |
| mlp | 0.239 | 0.668 | 0.434 |
| rf | 0.401 | 0.788 | 0.563 |
| svm | 0.416 | 0.802 | 0.690 |
| xgb | 0.370 | 0.764 | 0.482 |

## 9. Verificación de requisitos

| requisito | descripcion | cumple | evidencia |
|---|---|---|---|
| RF1 | Cargar y depurar los datos | True | datos_resumen.csv: 1.3: 125→125, 1.4: 178→175, 1.5: 293→290, 1.6: 351→347, 1.7: 745→724 |
| RF2 | Entrenar y evaluar con un protocolo común | True | bitacora.csv: 500 de 500 filas; 0 errores registrados |
| RF3 | Calcular los indicadores de los cinco criterios | True | indicadores.csv: 5 modelos, sin valores faltantes |
| RF4 | Normalizar, ponderar y ordenar con TOPSIS | True | ordenes.csv: un orden por cada uno de los 3 escenarios |
| RF5 | Comparar con el orden por métricas | True | comparacion.csv: primer lugar, tau de Kendall, Wilcoxon y A12 |
| RF6 | Analizar la estabilidad ante cambios en los pesos | True | estabilidad.csv: 1000 simulaciones por escenario |
| RF7 | Mostrar y exportar los resultados | True | Archivos exportados en la carpeta de resultados; interfaz: streamlit run app.py |
