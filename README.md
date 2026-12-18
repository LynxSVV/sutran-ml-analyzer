# SUTRAN ML Analyzer — Caso 9

Aplicación web académica para explorar datos de excesos de velocidad de cinemómetros SUTRAN y ejecutar K-Means, AGNES y KNN.

## Requisitos
- Windows 10/11
- Python 3.10 o superior
- Visual Studio Code (opcional)

## Ejecución en Windows
1. Extrae el ZIP en una carpeta.
2. Abre esa carpeta en Visual Studio Code.
3. Abre la terminal integrada.
4. Ejecuta:

```powershell
py -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Si PowerShell bloquea la activación del entorno, puedes omitir la activación y ejecutar:
```powershell
.venv\\Scripts\\python.exe -m pip install -r requirements.txt
.venv\\Scripts\\python.exe -m streamlit run app.py
```

La aplicación abrirá una dirección local, normalmente http://localhost:8501.

## Contenido
- `app.py`: interfaz web Streamlit.
- `modules/data.py`: carga y limpieza inicial.
- `modules/models.py`: algoritmos y métricas.
- `data/`: datasets originales CSV proporcionados para el Caso 9.

## Consideraciones metodológicas importantes
- El dataset 2019–2021 incluye latitud y longitud; por eso se usa como fuente principal del análisis espacial.
- El dataset 2022 no incluye coordenadas, pero sí tipo de vehículo y departamento.
- Los archivos proporcionados no contienen hora de detección. No se puede afirmar un análisis horario exacto; se puede analizar fecha, día de semana y mes.
- K-Means y AGNES son algoritmos no supervisados; KNN es supervisado. Sus métricas no son directamente intercambiables.
- La etiqueta de KNN se deriva del exceso de velocidad (detectada menos límite): leve 1–10 km/h, moderado 11–20 km/h y alto >20 km/h. Las variables predictoras no incluyen la velocidad detectada.
- AGNES usa una muestra acotada porque la matriz de distancias crece cuadráticamente.
- La simulación de robustez sustituye el 30% de los pares de coordenadas por ubicaciones válidas de otros registros en una copia de la muestra y compara agrupaciones mediante ARI.
- Para K-Means, la aplicación transforma latitud/longitud a XYZ sobre una esfera unitaria; la distancia de cuerda es monotónica con el ángulo central. También compara la asignación con K-Means euclidiano directo en grados mediante ARI. AGNES utiliza una matriz de distancias Haversine.

## Importante
La limpieza es reproducible y no sobrescribe los archivos CSV originales. Los resultados son experimentales y deben interpretarse como análisis académico, no como un sistema operativo de fiscalización vial.

## Despliegue en Azure App Service Linux
El paquete incluye `startup.sh` como punto de entrada para Azure. Configura el comando de inicio del App Service como `bash startup.sh` y define `WEBSITES_PORT=8000`. Para instalar las dependencias durante la publicación ZIP, habilita `SCM_DO_BUILD_DURING_DEPLOYMENT=true`.
