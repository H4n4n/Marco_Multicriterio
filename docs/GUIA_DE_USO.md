# Guía de uso del prototipo (Windows 11)

Esta guía lleva desde la instalación hasta tener la evidencia lista para el profesor.

## 1. Instalar Python 3.11

El prototipo necesita **Python 3.11**, porque las versiones fijas de sus bibliotecas (NumPy 1.26,
XGBoost 2.1, ONNX Runtime 1.19, etc.) no existen para versiones más nuevas. Si ya tiene otra
versión (por ejemplo 3.14), **no la desinstale**: ambas conviven y el lanzador `py` elige cuál usar.

Compruebe qué versiones tiene:
```
py --list
```

Si no aparece 3.11, instálela de una de estas dos formas:

- **Con el administrador de instalación de Python** (viene con Python 3.14):
  ```
  py install 3.11
  ```
- **Con el instalador clásico:** en python.org, *Downloads → Windows*, busque **Python 3.11.9** y
  descargue *Windows installer (64-bit)*. Al instalar, **no** hace falta marcar «Add to PATH».

Compruebe:
```
py -3.11 --version
```
Debe responder `Python 3.11.x`. Desde aquí, todo se hace con `py -3.11`; dentro del entorno
virtual (`.venv`) el comando `python` ya será la versión 3.11.

## 2. Instalar el prototipo

Descomprima la carpeta `marco-seleccion-ia` (por ejemplo en `Documentos`) y haga doble clic en
`scripts\1_instalar.bat`. Esto crea el entorno, instala las bibliotecas con sus versiones fijas y
corre las pruebas. Al final debe ver algo como `16 passed`.

Si prefiere la terminal:
```
cd %USERPROFILE%\Documents\marco-seleccion-ia
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
```

## 3. Ejecución de prueba (Fase 3 de la DSRM)

Doble clic en `scripts\2_prueba.bat` (o `python -m marco ejecutar --prueba`).
Son 10 iteraciones sobre Ant 1.6 y tardan unos 5 minutos. Sirven para comprobar que todo funciona
de extremo a extremo y para estimar cuánto durará la ejecución final. Sus resultados quedan en
`resultados\prueba` y **no** se usan en el artículo.

## 4. Ejecución final (Fase 4 de la DSRM)

1. Cierre otros programas pesados (juegos, navegador con muchas pestañas) para que no alteren los tiempos.
2. Conecte la computadora a la corriente y desactive la suspensión automática.
3. Doble clic en `scripts\3_ejecucion_final.bat` (o `python -m marco ejecutar`).

La consola muestra el avance y el tiempo restante estimado. Si se corta la luz o cierra la ventana,
vuelva a ejecutar lo mismo: continúa desde donde se quedó. Al terminar, todo queda en `resultados\final`.

> No cambie `config.yaml` entre una ejecución interrumpida y su continuación; el prototipo lo
> detecta y se detiene para no mezclar configuraciones.

## 5. Interfaz (M6)

Doble clic en `scripts\4_interfaz.bat` (o `streamlit run app.py`). Se abre el navegador en
`http://localhost:8501`. Pestañas:

- **Datos:** versiones de Ant y depuración.
- **Modelos:** indicadores, gráfico del MCC, importancia SHAP y matriz de decisión.
- **Marco multicriterio:** elegir E1, E2, E3 o un escenario personalizado, ajustar los pesos y ver el nuevo orden.
- **Estabilidad:** resultados Monte Carlo y prueba con los pesos elegidos.
- **Integración (I4):** la lista de verificación con su evidencia.
- **Exportar:** descargar cada archivo o todo en un .zip.

## 6. Subir el repositorio a GitHub

1. En github.com, pulse **New repository**. Nombre: `marco-seleccion-ia`; visibilidad: **Public**;
   no marque «Add a README» (ya existe). Pulse **Create repository**.
2. Instale Git para Windows si no lo tiene (git-scm.com). En la terminal, dentro de la carpeta:
   ```
   git init
   git config user.name "Daniel Duran Lee"
   git config user.email "SU_CORREO_DE_GITHUB"
   git add .
   git commit -m "Prototipo del marco multicriterio (módulos M1 a M6, pruebas y datos)"
   git branch -M main
   git remote add origin https://github.com/SU_USUARIO/marco-seleccion-ia.git
   git push -u origin main
   ```
3. Después de la ejecución final, suba los resultados en un segundo commit:
   ```
   git add resultados
   git commit -m "Resultados de la ejecución final sobre Apache Ant 1.7"
   git push
   ```
4. En GitHub, cree una versión: **Releases → Create a new release**, etiqueta `v1.0`.
   Así el artículo puede citar una versión fija del código.

## 7. Evidencia para el profesor

| Evidencia | Dónde está |
|---|---|
| Enlace al repositorio y a la versión v1.0 | GitHub |
| Pruebas unitarias aprobadas | captura de `pytest` (paso 2) |
| Ejecución de prueba | `resultados/prueba/` |
| Bitácora de la ejecución final (I3) | `resultados/final/bitacora.csv` |
| Equipo y versiones (I2) | `resultados/final/entorno.json` |
| Datos usados sin modificar (I1) | `resultados/final/datos_resumen.csv` (SHA-256) |
| Lista de integración (I4) y modelos exportados | `resultados/final/lista_integracion.csv` y `modelos/` |
| Verificación de RF1–RF7 | `resultados/final/verificacion_requisitos.csv` |
| Tablas y figuras de Resultados | `resultados/final/reporte.md` y `fig*.png` |
| Demostración de la interfaz | video de 3 a 5 minutos (ver abajo) |

**Guion sugerido para el video** (Win + G abre la grabadora de pantalla de Windows):
1. Mostrar la carpeta del proyecto y el repositorio en GitHub (20 s).
2. Correr `pytest` y mostrar que pasan las pruebas (20 s).
3. Abrir la interfaz: pestaña Datos y pestaña Modelos (60 s).
4. Pestaña Marco: elegir E1, E2 y E3 y comentar cómo cambia el modelo recomendado frente a la
   línea base; luego mover los pesos en «Personalizado» (90 s).
5. Pestaña Estabilidad y pestaña Integración (40 s).
6. Exportar los resultados en .zip (20 s).
