# Evaluación de Riesgo Crediticio mediante Aprendizaje Automático

Proyecto de extremo a extremo que aborda, sobre una misma base de solicitudes de crédito, tres problemas supervisados **independientes**:

| # | Objetivo | Tipo | Métrica principal | Métricas complementarias |
|---|---|---|---|---|
| 1 | `loan_status` (incumplimiento) | Clasificación binaria desbalanceada (≈ 3.6 : 1) | **PR-AUC** | ROC-AUC, F1, precisión, *recall*, costo esperado FN:FP = 5:1 |
| 2 | `loan_grade` (A–G) | Clasificación multiclase ordinal, desbalanceo extremo | **F1-Macro** | Exactitud, exactitud de adyacencia ±1 grado, ROC-AUC OvR, Log-Loss |
| 3 | `loan_int_rate` | Regresión | **RMSE** | MAE, R², MAPE, proporción dentro de ±1 y ±2 p.p. |

No se incluye aplicación web ni interfaz de usuario: el entregable lo componen los cuadernos analíticos y el paquete `src/`.

---

## 1. Estructura del repositorio

```
├── data/
│   └── credit_risk_dataset.csv
├── src/
│   ├── __init__.py
│   ├── data_preparation.py      # Carga, higienización estructural, partición maestra, (X, y) por tarea
│   ├── custom_transformers.py   # DomainFeatureEngineer, GaussianJitterTransformer, fábricas de Pipelines
│   ├── scratch_models.py        # Árbol de decisión y bosque aleatorio implementados en NumPy
│   └── evaluation_utils.py      # Validación cruzada, umbrales, métricas y gráficos
├── notebooks/
│   ├── 01_eda_and_statistical_tests.ipynb
│   ├── 02_classification_default_risk.ipynb
│   ├── 03_multiclass_credit_grade.ipynb
│   └── 04_regression_interest_rate.ipynb
├── requirements.txt
└── README.md
```

### Fuente de datos

Se emplea el conjunto público *Credit Risk Dataset* (12 columnas), obtenido de una réplica pública en GitHub (`Maxet24/credit_risk_prediction`, archivo `datasets/credit_risk_dataset.csv`). Esta versión contiene **32,575 filas**; tras la higienización estructural (165 duplicados exactos y 1 registro con antigüedad laboral superior a la edad) quedan **32,409**.

---

## 2. Arquitectura

### 2.1 Variables

- **Predictores originarios (9):** `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_percent_income`, `cb_person_cred_hist_length` (numéricos); `person_home_ownership`, `loan_intent`, `cb_person_default_on_file` (categóricos).
- **Variables derivadas (2):** `income_to_loan_ratio = person_income / loan_amnt` y `emp_to_age_ratio = person_emp_length / person_age`, generadas por `DomainFeatureEngineer`.
- **Objetivos (3):** `loan_status`, `loan_grade`, `loan_int_rate`. Ninguno se utiliza jamás como predictor de otro.

### 2.2 Pipeline

Toda transformación aprendida vive dentro de un `imblearn.pipeline.Pipeline` construido por `build_model_pipeline`:

```
DomainFeatureEngineer → ColumnTransformer ─┬─ numéricas:   SimpleImputer(median) → StandardScaler → [GaussianJitterTransformer]
                                           └─ categóricas: SimpleImputer(most_frequent) → OneHotEncoder
                      → [pasos adicionales, p. ej. PolynomialFeatures] → [SMOTE] → estimador
```

`GaussianJitterTransformer` añade ruido N(0, σ²) **solo durante el ajuste** (`fit_transform`); en `transform` actúa como identidad, de modo que las predicciones de validación y prueba no se perturban. `SMOTE` pertenece a `imblearn` y únicamente remuestrea en `fit`.

### 2.3 Modelos implementados desde cero

`ArbolDecisionArtesanal` (CART con criterios Gini y entropía, búsqueda vectorizada de cortes) y `BosqueAleatorioArtesanal` (*bagging* con *bootstrap*, submuestreo de variables por nodo y votación suave) siguen la API de Scikit-Learn (`fit`, `predict`, `predict_proba`, `classes_`), por lo que se integran en Pipelines, `cross_validate` y `RandomizedSearchCV` y se comparan en igualdad de condiciones con sus equivalentes de la biblioteca.

---

## 3. Prevención de fuga de información

1. **Partición antes de cualquier análisis.** El Cuaderno 01 genera una partición maestra 80/20 mediante `StratifiedShuffleSplit` sobre la clave conjunta `loan_status × loan_grade` (las combinaciones con menos de 10 casos se agregan a la combinación mayoritaria de su grado). Las tres tareas comparten exactamente las mismas filas de prueba (25,927 / 6,482), de modo que una fila de prueba de un problema nunca forma parte del entrenamiento de otro. El EDA y los contrastes se calculan solo sobre entrenamiento.
2. **Transformaciones dentro del Pipeline.** Imputación, escalado, codificación, ruido y sobremuestreo se ajustan pliegue a pliegue dentro de la validación cruzada.
3. **Aislamiento de objetivos.** `loan_grade` explica el 90 % de la varianza de `loan_int_rate` (η² = 0.903) y se asocia fuertemente al incumplimiento (χ² = 4,464; gl = 6; la tasa de incumplimiento pasa del 10 % en el grado A al 98 % en el G). Además, la calificación y la tasa se asignan durante la evaluación y el incumplimiento se observa tras el desembolso; por ello ningún objetivo se usa como predictor.
4. **Objetivo de regresión sin imputar.** Las filas con `loan_int_rate` nula se descartan en la Tarea 3 (la ausencia no se asocia con `loan_status`, χ² p = 0.095, ni con `loan_grade`, p = 0.070).
5. **Decisiones calibradas fuera de prueba.** El umbral de clasificación, el exponente de corrección de prior (λ) y el intervalo de tasa se calibran con predicciones *Out-of-Fold* del conjunto de entrenamiento. El conjunto de prueba se evalúa una única vez al final de cada cuaderno.

---

## 4. Fundamentos estadísticos (Cuaderno 01)

- **Estratificación.** En 200 semillas, la estratificación conjunta reduce la desviación media de la tasa de incumplimiento en prueba de 0.35 a 0.006 p.p. y la desviación máxima por grado de 0.66 a 0.02 p.p. frente a una partición aleatoria.
- **Contrastes de hipótesis (α = 0.05).** ANOVA de un factor con tamaño del efecto η² (justificado por el Teorema Central del Límite: grupos de al menos 51 observaciones), χ² de independencia y correlación de Pearson. `loan_percent_income` es el predictor más asociado al incumplimiento (F = 4,270; η² = 0.14); `cb_person_default_on_file` domina frente a la calificación (χ² = 10,526; gl = 6) y la tasa (η² = 0.255).
- **Ingeniería de características.** Las dos variables derivadas superan el contraste de significancia frente a los tres objetivos (p < 0.001) y la ablación 9 frente a 11 variables con pliegues idénticos (p. ej., PR-AUC del *boosting* +0.0055, p = 0.010). Se aceptan las 11 variables.
- **Multicolinealidad.** La matriz de Pearson muestra correlaciones fuertes entre `person_emp_length` y `emp_to_age_ratio` (r = 0.95, por construcción) y entre `person_age` y `cb_person_cred_hist_length` (r = 0.88). Los modelos lineales se regularizan y los de árboles no se ven afectados.
- **Implicación.** Con las variables de originación, la Tarea 1 es bien separable; las Tareas 2 y 3 tienen un techo de desempeño limitado.

---

## 5. Protocolo experimental común (Cuadernos 02–04)

1. Comparación de esquemas de validación cruzada (`StratifiedKFold` frente a `KFold`; `KFold` frente a `ShuffleSplit` en regresión).
2. Modelos base con hiperparámetros por defecto: lineales (`LogisticRegression`/`Ridge`, `SGD`, `LinearSVC`/`LinearSVR`, OvR y OvO), árboles, bosques (de la biblioteca y artesanales) y `XGBoost`.
3. Escalabilidad de `SVC`/`SVR` con kernel RBF y polinómico: submuestra de 6,000 filas frente a entrenamiento completo.
4. Ensambles: *bagging* (con estimación *Out-of-Bag*), *pasting*, votación dura y suave, AdaBoost, Gradient Boosting, HistGradientBoosting y *stacking*.
5. Diseño factorial 2×2 **Jitter × SMOTE** sobre cuatro familias con pliegues idénticos (en regresión, solo Jitter).
6. Optimización: `GridSearchCV` para espacios pequeños, `RandomizedSearchCV` para espacios continuos y *early stopping* para XGBoost.
7. Selección de Champion y Runner-Up según la métrica principal en validación cruzada, calibración de la regla de decisión sobre predicciones OOF, curva de aprendizaje y evaluación única en prueba.
8. **Dictamen** con justificación estadística y financiera.

Todas las llamadas usan `n_jobs=1` y `random_state=42`.

---

## 6. Conclusiones técnicas

### 6.1 Tarea 1 — Incumplimiento (`loan_status`)

- **Champion:** `StackingClassifier` de los estimadores ajustados (PR-AUC CV 0.8266 ± 0.0054). **Runner-Up:** `XGBClassifier` (0.8234 ± 0.0045).
- En prueba: **PR-AUC 0.833**, ROC-AUC 0.911 (referencia `LogisticRegression`: PR-AUC 0.638).
- **Regla de decisión:** rechazar o derivar a revisión si P(incumplimiento) ≥ 0.172. El umbral se calibró sobre predicciones OOF para maximizar F1 con *recall* ≥ 0.80; en prueba, el *recall* es 0.802 y la precisión 0.598.
- **Impacto:** se aprueba el 70.7 % de las solicitudes y la tasa de incumplimiento entre los aprobados baja del 21.9 % al 6.1 %. El costo esperado (FN:FP = 5:1) baja de 0.414 por solicitud con el umbral 0.50 a 0.334 (−19 %).
- `BosqueAleatorioArtesanal` (PR-AUC CV 0.781) iguala al `RandomForestClassifier` de la biblioteca con parámetros por defecto (0.777).

### 6.2 Tarea 2 — Calificación crediticia (`loan_grade`)

- **Champion:** `RandomForestClassifier` (F1-Macro CV 0.2834 ± 0.0136; `class_weight="balanced_subsample"`). **Runner-Up:** `HistGradientBoostingClassifier` (0.2673 ± 0.0071).
- En prueba: F1-Macro 0.259, exactitud 46.8 %, **adyacencia ±1 grado 84.5 %**, ROC-AUC OvR 0.744. El Runner-Up obtiene un F1-Macro equivalente (0.261) con menor capacidad discriminante (ROC-AUC 0.705).
- El desempeño decrece con la prevalencia de la calificación (F1: A 0.55 → G 0.00). El 34 % de las solicitudes recibe una calificación más favorable que la real.
- La corrección de prior (λ* = 0.1, calibrada sobre OOF) no se transfiere a prueba; se recomienda revalidarla con datos posteriores.
- **Uso recomendado:** pre-calificación con revisión humana, especialmente en los grados D–G.

### 6.3 Tarea 3 — Tasa de interés (`loan_int_rate`)

- **Champion:** `StackingRegressor` (RMSE CV 2.6907 ± 0.0417). **Runner-Up:** `XGBRegressor` (2.6929 ± 0.0440), estadísticamente equivalente y preferible operativamente por su simplicidad.
- En prueba: RMSE 2.718 p.p., MAE 2.173 p.p., R² 0.301 (referencia `Ridge`: RMSE 2.774, R² 0.273).
- **Intervalo de fijación de precio del 80 %:** [ŷ − 3.34, ŷ + 3.63] p.p., con cobertura empírica en prueba del 79.7 %.
- El R² limitado se debe a la exclusión deliberada de `loan_grade` (η² = 0.903 con la tasa). **Uso recomendado:** banda preliminar de tasa y control de consistencia, no fijación automática.

### 6.4 Conclusiones transversales

- En las tres tareas, la configuración **sin Jitter y sin SMOTE** obtuvo el mejor desempeño medio del diseño factorial. El desbalanceo se gestionó mejor mediante `class_weight`/`scale_pos_weight` y mediante la calibración de la regla de decisión que mediante sobremuestreo sintético.
- Los métodos de *boosting* y los ensambles de árboles dominan sistemáticamente a los modelos lineales; los `SVC`/`SVR` con kernel crecen de forma aproximadamente cuadrática en tiempo de ajuste (entre ≈ 13× y 58× para unas 4× más filas, según la tarea; los tiempos absolutos dependen de la carga de la máquina) sin superar a los ensambles.
- Las versiones artesanales del árbol y el bosque reproducen el comportamiento de sus equivalentes de Scikit-Learn con un costo computacional mayor.

---

## 7. Ejecución reproducible

Requisitos: Python 3.11 o superior.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd notebooks
jupyter notebook
```

Los cuadernos deben ejecutarse **en orden** (01 → 04) desde la carpeta `notebooks/`. El Cuaderno 01 fija la decisión sobre ingeniería de características (`USE_FE = True`) que los cuadernos de modelado aplican. Para ejecutarlos sin interfaz:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_eda_and_statistical_tests.ipynb
```

Tiempos de referencia en un único núcleo (`n_jobs=1`): Cuaderno 01 ≈ 2 min; Cuadernos 02, 03 y 04 ≈ 75–80 min cada uno, dominados por las búsquedas aleatorias de hiperparámetros y el *stacking*.

### Supuestos

- La razón de costos FN:FP = 5:1 de la Tarea 1 es un supuesto de negocio (la pérdida por un incumplimiento no detectado frente al margen perdido por un rechazo injustificado) y debe sustituirse por la estimación interna de la entidad.
- El piso de *recall* de 0.80 para la calibración del umbral responde a una política de apetito de riesgo conservadora y es parametrizable.
