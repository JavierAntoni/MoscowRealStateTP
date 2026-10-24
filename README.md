# Proyecto de predicción de alquileres en Moscú

## Descripción

Este proyecto implementa un pipeline completo de análisis de datos y machine learning para predecir el alquiler mensual en rublo (RUB) de inmuebles en Moscú. La solución sigue una secuencia ordenada de etapas: limpieza, análisis exploratorio, preprocesamiento, selección de modelos, entrenamiento final y tracking con MLflow.

La estructura está diseñada para reproducir el trabajo paso a paso, validando calidad de datos, evitando fuga de información, comparando modelos lineales y registrando resultados y artefactos en MLflow.

## Características

- Limpieza y validación de datos inmobiliarios.
- Ingeniería de variables de dominio (edad del edificio, áreas, ratios, estacionalidad, distancia al metro, etc.).
- EDA reproducible con reportes y gráficas.
- Preprocesamiento con pipelines de `scikit-learn`.
- Split temporal para evitar data leakage.
- Selección y comparación de modelos lineales.
- Entrenamiento final con retransformación a RUB mediante Duan smearing.
- Diagnóstico de residuos y métricas económicas.
- Registro de artefactos y experimentos con MLflow.
- Exportación de reportes en `reports/` y modelos en `artifacts/`.

## Requisitos

### Python recomendado

Se recomienda Python 3.11 o 3.12. En este entorno real del proyecto se está usando:

```bash
Python 3.14.0
```

> El proyecto está basado en bibliotecas modernas de ciencia de datos y ML que suelen funcionar correctamente en Python 3.11+.

### Dependencias principales

Las librerías inferidas del código y del entorno del proyecto son:

- `numpy`
- `pandas`
- `scipy`
- `statsmodels`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `joblib`
- `mlflow`
- `pyarrow` (para lectura/escritura de archivos parquet si está disponible)
- `python-dotenv` [opcional, no se usa de forma activa en los scripts revisados]

> [COMPLETAR] Si en tu entorno se requiere alguna dependencia adicional para un paso concreto, deberías incluirla aquí.

## Instalación

### 1) Crear y activar el entorno virtual

En Windows PowerShell:

```powershell
cd "E:\FACULTAD UTN FRT\5-QUINTO AÑO\introduccion a analisis de datos\1er parcial v2"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

En Windows CMD:

```cmd
cd /d "E:\FACULTAD UTN FRT\5-QUINTO AÑO\introduccion a analisis de datos\1er parcial v2"
python -m venv .venv
.venv\Scripts\activate.bat
```

### 2) Instalar dependencias con requirements.txt

```bash
pip install -r requirements.txt
```

### 3) Instalación explícita de librerías con versión

Si prefieres instalar cada librería manualmente, usa este bloque:

```bash
pip install "numpy==2.5.4" "pandas==3.0.6" "scipy==1.18.1" "statsmodels==0.15.0" "matplotlib==3.11.2" "seaborn==0.13.2" "scikit-learn==1.9.1" "joblib==1.6.0" "mlflow==3.17.1" "pyarrow==25.0.1" "python-dotenv==1.2.4"
```

### 4) Actualizar pip

```bash
python -m pip install --upgrade pip
```

## Configuración

### Variables de entorno

No hay un backend web principal ni una app Flask/FastAPI que escuche en un puerto fijo. Sin embargo, este proyecto usa MLflow y por ello es útil definir estas variables opcionales:

Crear un archivo `.env` a partir de `.env.example`:

```bash
copy .env.example .env
```

Ejemplo de `.env.example`:

```env
MLFLOW_TRACKING_URI=file:./mlruns
MLFLOW_EXPERIMENT_NAME=primer parcial
MLFLOW_ALLOW_FILE_STORE=true
PYTHONPATH=.
```

> En este proyecto, los scripts usan explícitamente `MLFLOW_ALLOW_FILE_STORE=true` antes de ejecutar el tracking. La lectura automática de `.env` no se observa en los archivos revisados; si se usa, se recomienda cargar las variables manualmente o con `python-dotenv`.

### Puertos

- MLflow UI (si se desea visualizar): `http://127.0.0.1:5000`
- Comando recomendado:

```bash
mlflow ui --backend-store-uri file:./mlruns --host 127.0.0.1 --port 5000
```

> [COMPLETAR] Si en una futura versión del proyecto se agrega un servicio web o API, documentar aquí los puertos definitivos.

## Estructura del proyecto

```text
.
├── .venv/                          # entorno virtual local
├── .gitignore
├── .env.example                   # ejemplo de configuración opcional
├── README.md
├── requirements.txt                # dependencias del proyecto
├── 1-limpieza.py                  # etapa 01: limpieza de datos
├── 2-eda.py                       # etapa 02: análisis exploratorio
├── 03_preprocessing.py            # etapa 03: preprocesamiento
├── 04_model_selection.py          # etapa 04: selección de modelos
├── 05_training_mlflow.py          # etapa 05 + 06: entrenamiento, diagnóstico y MLflow
├── artifacts/                     # modelos y preprocesadores serializados
│   ├── best_model_04.joblib
│   ├── model_05_refit.joblib
│   ├── preprocessor_03.joblib
│   └── preprocessor_03_trainvalid.joblib
├── data/
│   ├── rentals.csv                # dataset original
│   ├── rentals_clean.csv          # salida de la limpieza
│   └── processed/
│       └── splits/
├── mlruns/                        # tracking de MLflow
├── reports/
│   ├── ablation_report.json
│   ├── ablation_report.md
│   ├── diagnostics/
│   ├── eda_report.md
│   ├── model_selection_report.json
│   ├── model_selection_ranking.csv
│   ├── predictions_test_05.csv
│   ├── predictions_valid_05.csv
│   ├── preprocessing_report.json
│   ├── residual_diagnostics.json
│   └── training_mlflow_report.json
├── defensa.md
├── instrucciones.md
└── mlflow.db                     # base local de MLflow
```

## Ejecución del proyecto

El flujo recomendado es secuencial y se ejecuta en este orden:

### 1) Limpieza

```powershell
python 1-limpieza.py
```

Genera el archivo limpio en `data/rentals_clean.csv` y prepara los datasets para EDA y MLflow.

### 2) EDA

```powershell
python 2-eda.py
```

Genera reportes visuales y descriptivos en `reports/eda_report.md` y `reports/figures/`.

### 3) Preprocesamiento

```powershell
python 03_preprocessing.py
```

Crea los splits temporalmente organizados y guarda:

- `data/processed/splits/X_train.*`
- `data/processed/splits/y_train.*`
- `artifacts/preprocessor_03.joblib`
- `reports/preprocessing_report.json`

### 4) Selección de modelos

```powershell
python 04_model_selection.py
```

Genera la comparación de modelos y produce un ganador almacenado en:

- `artifacts/best_model_04.joblib`
- `reports/model_selection_report.json`
- `reports/model_selection_ranking.csv`

### 5) Entrenamiento final + MLflow

Antes de ejecutar la etapa final, en PowerShell se recomienda:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
```

Luego:

```powershell
python 05_training_mlflow.py --strict-hash
```

Otras opciones útiles:

```powershell
python 05_training_mlflow.py --fit-on train_valid --compare-all
python 05_training_mlflow.py --skip-ablation
python 05_training_mlflow.py --skip-diagnostics
python 05_training_mlflow.py --experiment "primer parcial" --tracking-uri "file:./mlruns"
```

### 6) Abrir la UI de MLflow

```bash
mlflow ui --backend-store-uri file:./mlruns --host 127.0.0.1 --port 5000
```

Luego abrir:

```text
http://127.0.0.1:5000
```

## Ejemplos de uso

### Ejemplo 1: Ejecución completa del pipeline

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
python 1-limpieza.py
python 2-eda.py
python 03_preprocessing.py
python 04_model_selection.py
python 05_training_mlflow.py --strict-hash
```

### Ejemplo 2: Reentrenar con valid + comparación completa

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
python 05_training_mlflow.py --fit-on train_valid --compare-all
```

### Ejemplo 3: Modo rápido sin ablación

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
python 05_training_mlflow.py --skip-ablation
```

## Solución de errores comunes

### Error: `ModuleNotFoundError: No module named 'pandas'`

Solución:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Error: `Falta ... Ejecuta 03_preprocessing.py y 04_model_selection.py.`

Se está intentando correr la etapa 05 antes de generar los artefactos intermedios. Solución:

```powershell
python 03_preprocessing.py
python 04_model_selection.py
python 05_training_mlflow.py --strict-hash
```

### Error: `MLFLOW_ALLOW_FILE_STORE` / MLflow no acepta el almacenamiento local

Solución:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
python 05_training_mlflow.py --strict-hash
```

### Error: `No se encontró ... ¿ejecutaste antes 03_preprocessing.py?`

El script 05 necesita los splits generados por la etapa 03. Reejecuta:

```powershell
python 03_preprocessing.py
```

### Error: `SHA-256 de data/rentals_clean.csv distinto al declarado`

El archivo `data/rentals_clean.csv` fue modificado o no coincide con la referencia esperada. Verifica que no hayas alterado el dataset original o rehaz la limpieza desde el archivo de entrada correcto.

### Error al intentar abrir MLflow UI

```bash
mlflow ui --backend-store-uri file:./mlruns --host 127.0.0.1 --port 5000
```

Si falla, comprueba que `mlruns/` existe y que el directorio tiene permisos de escritura.

### Error de rutas en Windows

Usa rutas con comillas si hay espacios en el path:

```powershell
cd "E:\FACULTAD UTN FRT\5-QUINTO AÑO\introduccion a analisis de datos\1er parcial v2"
```

## Notas finales

- El flujo principal del proyecto es reproducible y está organizado por fases.
- La etapa 05 realiza validaciones, reportes y tracking con MLflow.
- La documentación aquí presentada se ha construido a partir de los scripts y del entorno real del proyecto.