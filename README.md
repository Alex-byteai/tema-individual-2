# Demostración de predicción de abandono de clientes de MLflow

Esta demostración muestra las prácticas de MLOps con **MLflow** para un caso de uso de predicción de la pérdida de clientes. Muestra los cuatro componentes de MLflow: Seguimiento, Proyectos, Modelos y Registro de Modelos.

## 📋 Descripción

La demostración implementa un pipeline de aprendizaje automático para predecir el abandono de clientes para una empresa de telecomunicaciones. Incluye:

- **Varios modelos de ML**: Regresión Logística, Árbol de Decisión, Bosque Aleatorio y XGBoost
- **Seguimiento de experimentos**: Todos los experimentos registrados con MLflow Tracking
- **Hyperparameter Tuning**: Grid search and random search with full tracking
- **Model Registry**: Centralized model management with versioning and staging
- **Comprehensive Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, and MCC
- **Visualizations**: Confusion matrices, feature importance, and ROC curves

## 🚀 Instrucciones de uso

### Requisitos

- Python 3.8 o superior
- pip o conda

### Instalación

1. **Create a virtual environment** (recommended):

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. **Instalar dependencias**:

```bash
pip install -r requirements.txt
```

### Ejecución de la demostración

**Paso 1: Generar el dataset**

```bash
python data/download_data.py
```

Crea un dataset sintético de abandono de clientes (`data/telco_churn.csv`) con patrones realistas.

**Paso 2: Entrenar múltiples modelos**

```bash
python src/train.py
```

Entrena cuatro modelos diferentes (Regresión Logística, Árbol de Decisión, Bosque Aleatorio, XGBoost) y registra todo en MLflow.

**Paso 3: Iniciar la interfaz de usuario de MLflow**

```bash
mlflow ui
```

Navega a `http://localhost:5000` para explorar:
- Todos los experimentos y ejecuciones
- Comparación de métricas
- Artifacts registrados (gráficos, modelos)
- Configuraciones de parámetros

**Paso 4: Optimización de hiperparámetros** (Opcional)

```bash
# Búsqueda aleatoria (faster, recommended)
python src/hyperparameter_tuning.py --method random

# Grid search (exhaustive, slower)
python src/hyperparameter_tuning.py --method grid
```

**Paso 5: Evaluar y registrar modelos** (Opcional)

```bash
# Compare specific runs (replace with actual run IDs from MLflow UI)
python src/evaluate.py --run-ids <run_id_1> <run_id_2> <run_id_3> --register-best

# Promote a model to production (replace with actual version number)
python src/evaluate.py --promote-to-production --model-name customer_churn_predictor --version 1
```

## 📁 Estructura del proyecto

```
demo/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
├── data/
│   ├── download_data.py        # Dataset generation script
│   └── telco_churn.csv         # Generated dataset (gitignored)
├── src/
│   ├── train.py                # Main training script
│   ├── hyperparameter_tuning.py # Hyperparameter optimization
│   ├── evaluate.py             # Model evaluation and registry
│   └── utils.py                # Utility functions
├── notebooks/
│   └── exploratory_analysis.ipynb # Data exploration (optional)
├── mlruns/                      # MLflow tracking data (gitignored)
├── models/                      # Saved models (gitignored)
└── artifacts/                   # Generated plots (gitignored)
```

## 📊 Descripción del dataset

El dataset sintético Telco Customer Churn incluye:

**Características:**
- **Demografía**: Genero, estado senior, pareja, dependientes
- **Services**: Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device Protection, Tech Support, Streaming TV, Streaming Movies
- **Account**: Contract type, Paperless Billing, Payment Method, Tenure, Monthly Charges, Total Charges

**Target:**
- **Churn**: Whether the customer left the company (Yes/No)

**Statistics:**
- ~7,000 samples
- ~25-30% churn rate
- 19 features

## 🎯 Componentes de MLflow demostrados

### 1. MLflow Tracking

**Qué hace**: Registra parámetros, métricas y artefactos para cada ejecución de experimento.

**En esta demostración**:
- Registra los parámetros de cada modelo
- Registra las métricas (accuracy, precision, recall, F1, ROC-AUC)
- Almacena artefactos (matrices de confusión, gráficos de importancia de características, curvas ROC)
- Organiza las ejecuciones en experimentos

**Ver en la interfaz de usuario**: Navegue a `http://localhost:5000` después de ejecutar `mlflow ui`

### 2. MLflow Projects

**Qué hace**: Paquete el código de ML en un formato reproducible.

**En esta demostración**:
- Proyecto estructurado con puntos de entrada claros
- Entorno reproducible a través de `requirements.txt`
- Scripts parametrizados para flexibilidad

### 3. MLflow Models

**Qué hace**: Standardiza el empaquetado del modelo para la implementación.

**En esta demostración**:
- Modelos guardados en formato MLflow
- Compatible con múltiples targets de implementación
- Incluye firma del modelo y dependencias

**Servir un modelo**:
```bash
mlflow models serve -m runs:/<run_id>/model -p 5001
```

**Hacer predicciones**:
```bash
curl -X POST http://localhost:5001/invocations \
  -H 'Content-Type: application/json' \
  -d '{"dataframe_split": {"columns": ["feature1", "feature2", ...], "data": [[value1, value2, ...]]}}'
```

### 4. MLflow Model Registry

**Qué hace**: Almacén de modelos centralizado con control de versiones y gestión del ciclo de vida.

**En esta demostración**:
- Registrar los mejores modelos
- Seguimiento de versiones
- Transiciones de fase (Ninguna → Ensayo → Producción)
- Linaje y metadatos del modelo

**Acceso en la interfaz de usuario**: Haga clic en la pestaña "Modelos" en la interfaz de usuario de MLflow

## 📈 Resultados esperados

Después de ejecutar el script de entrenamiento, deberías ver resultados similares a:

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | ~0.78 | ~0.65 | ~0.59 | ~0.62 |
| Decision Tree | ~0.75 | ~0.60 | ~0.65 | ~0.62 |
| Random Forest | ~0.82 | ~0.75 | ~0.68 | ~0.71 |
| XGBoost | ~0.83 | ~0.76 | ~0.69 | ~0.73 |

Después de la optimización de hiperparámetros, el modelo Random Forest típicamente logra:
- **Accuracy**: ~0.85-0.86
- **F1-Score**: ~0.77-0.78

## 🔍 Explorando la UI de MLflow

### Vista de experimentos
- Comparar ejecuciones
- Ordenar por métricas
- Filtrar por parámetros
- Buscar ejecuciones

### Detalles de la ejecución
- Ver todos los parámetros registrados
- Ver la evolución de las métricas
- Descargar artefactos
- Acceder a los archivos del modelo

### Registro de modelos
- Ver todos los modelos registrados
- Ver el historial de versiones
- Gestionar las etapas del modelo
- Añadir descripciones y etiquetas

## 🛠️ Uso Avanzado

### Experimentos Personalizados

Crea tu propio experimento:

```python
import mlflow

mlflow.set_experiment("my_custom_experiment")

with mlflow.start_run(run_name="my_run"):
    # Your ML code here
    mlflow.log_param("param1", value1)
    mlflow.log_metric("metric1", value1)
    mlflow.log_artifact("path/to/file")
```

### Autologging

Habilitar el registro automático para los marcos compatibles:

```python
import mlflow

# For scikit-learn
mlflow.sklearn.autolog()

# For XGBoost
mlflow.xgboost.autolog()

# For TensorFlow
mlflow.tensorflow.autolog()
```

### Loading Models

```python
import mlflow

# Load from run
model = mlflow.sklearn.load_model("runs:/<run_id>/model")

# Load from registry
model = mlflow.pyfunc.load_model("models:/customer_churn_predictor/production")

# Make predictions
predictions = model.predict(data)
```

## 📝 Notes

- El conjunto de datos se genera sintéticamente con fines demostrativos.
- Los datos de seguimiento de MLflow se almacenan localmente en el directorio `mlruns/`.
- Todos los artefactos (gráficos, modelos) se ignoran para mantener el repositorio limpio.
- Para uso en producción, configure un servidor de seguimiento remoto y un almacén de artefactos.

## 🤝 Contribuyendo

Esta demostración forma parte de un proyecto académico sobre MLOps. Puedes ampliarla con:
- Algoritmos de aprendizaje automático adicionales
- Ingeniería de características más sofisticada
- Conjuntos de datos reales
- Ejemplos de implementación (Docker, Kubernetes, plataformas en la nube)

## 📚 Resources

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [MLflow GitHub](https://github.com/mlflow/mlflow)
- [MLOps Principles](https://ml-ops.org/)


