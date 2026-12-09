# Pipeline de producción — Riesgo crediticio

Este documento describe el pipeline que lleva a un flujo ejecutable de extremo a extremo las decisiones de los Cuadernos 01–04. **No modifica** ningún módulo existente (`data_preparation`, `custom_transformers`, `scratch_models`, `evaluation_utils`) ni los cuadernos: los reutiliza tal cual y se añade como subpaquete independiente.

## 1. Archivos añadidos

```
├── run_pipeline.py              # CLI: train | predict | info
├── PIPELINE.md                  # este documento
└── src/pipeline/
    ├── __init__.py
    ├── config.py                # hiperparámetros congelados, Champion/Runner-Up, reglas y cifras de referencia
    ├── decision_rules.py        # umbral (T1), corrección de prior λ (T2), intervalo de residuos (T3)
    ├── training.py              # orquestador de entrenamiento, evaluación y persistencia
    └── inference.py             # validación de entrada y puntuación de solicitudes nuevas
```

`artifacts/` se genera al entrenar.

## 2. Flujo

```
data/credit_risk_dataset.csv
   │
   ▼  load_and_clean_structure ........ duplicados y registros imposibles (32,575 → 32,409)
   ▼  stratification_key + split_holdout_data
   │                                    partición maestra 80/20 estratificada (25,927 / 6,482),
   │                                    común a las tres tareas
   ▼  get_task_dataset ................ 9 predictores de originación; ningún objetivo entra en X
   │
   ├── Tarea 1 · loan_status ─┐
   ├── Tarea 2 · loan_grade  ─┼─ por cada modelo (Champion y Runner-Up):
   └── Tarea 3 · loan_int_rate┘    a. predicciones Out-of-Fold (5 pliegues) → métrica CV
                                   b. regla de decisión calibrada sobre OOF
                                   c. ajuste sobre Train completo
                                   d. evaluación única en Test
                                   e. model.joblib + report.json + oof_predictions.csv
   ▼
artifacts/manifest.json ............... hash del dataset, versiones, configuración y métricas
```

Cada modelo guardado es el `imblearn.Pipeline` completo de `build_model_pipeline` (o un *stacking* de ellos):

```
DomainFeatureEngineer → ColumnTransformer ─┬─ numéricas:   SimpleImputer(median) → StandardScaler
                                           └─ categóricas: SimpleImputer(most_frequent) → OneHotEncoder
                      → estimador
```

Por eso recibe las 9 columnas originales sin transformar, tanto al entrenar como al predecir.

## 3. Modelos y reglas de decisión

Los hiperparámetros son los `best_params_` de las búsquedas de cada cuaderno y se transcriben en `src/pipeline/config.py`; el pipeline **no** vuelve a optimizarlos. La configuración de preprocesamiento es la ganadora del diseño factorial (sin Jitter ni SMOTE).

| Tarea | Champion | Runner-Up | Regla de decisión (calibrada sobre OOF) |
|---|---|---|---|
| 1 · `loan_status` | `StackingClassifier` (LR + RF + HGB + XGB → LR) | `XGBClassifier` | Umbral que maximiza F1 con *recall* ≥ 0.80. Si P(incumplimiento) ≥ umbral: rechazar o derivar a revisión |
| 2 · `loan_grade` | `RandomForestClassifier` | `HistGradientBoostingClassifier` | ĝ = argmax p_k / π_k^λ, con λ elegido en {0, 0.1, …, 1} por F1-Macro |
| 3 · `loan_int_rate` | `StackingRegressor` (Ridge + RF + HGB + XGB → RidgeCV) | `XGBRegressor` | Intervalo [ŷ + q₁₀, ŷ + q₉₀] con los cuantiles de los residuos OOF |

Las reglas se recalculan en cada entrenamiento con el mismo procedimiento que los cuadernos; con los mismos datos y semillas reproducen sus valores (ver la sección 6).

## 4. Uso

Requisitos: los de `requirements.txt` (no se añade ninguna dependencia).

```bash
# Entrenar Champion y Runner-Up de las tres tareas
python run_pipeline.py train

# Solo los Runner-Up (modelos individuales; pocos minutos)
python run_pipeline.py train --roles runner_up

# Una tarea y un rol concretos
python run_pipeline.py train --tasks classification_grade --roles champion

# Resumen de lo entrenado
python run_pipeline.py info

# Puntuar solicitudes nuevas (CSV con, al menos, los 9 predictores)
python run_pipeline.py predict --input solicitudes.csv --output predicciones.csv
python run_pipeline.py predict --input solicitudes.csv --output predicciones.csv --role runner_up
```

Desde Python:

```python
from src.pipeline import CreditRiskPredictor, CreditRiskTrainingPipeline

manifest, results = CreditRiskTrainingPipeline(roles=["champion"]).run()

predictor = CreditRiskPredictor.load("artifacts", role="champion")
predicciones = predictor.predict(solicitudes_df)
```

### Columnas de salida de `predict`

| Columna | Tarea | Contenido |
|---|---|---|
| `registro_inconsistente` | — | `True` si edad > 100 o antigüedad laboral > edad (mismas reglas de la higienización; se marca, no se elimina) |
| `prob_incumplimiento` | 1 | P(`loan_status` = 1) |
| `decision_credito` | 1 | `APROBAR` o `RECHAZAR/REVISAR` según el umbral calibrado |
| `grado_predicho` | 2 | Calificación A–G con la corrección de prior |
| `prob_grado_predicho`, `prob_grado_A` … `prob_grado_G` | 2 | Probabilidades por calificación |
| `grado_requiere_revision` | 2 | `True` en los grados D–G (revisión humana recomendada en el dictamen del Cuaderno 03) |
| `tasa_predicha`, `tasa_intervalo_inf`, `tasa_intervalo_sup` | 3 | Tasa puntual y banda del 80 % (p.p.) |

## 5. Artefactos

```
artifacts/
├── manifest.json                       # resumen global
├── train.log                           # registro de la ejecución
└── <tarea>/<champion|runner_up>/
    ├── model.joblib                    # estimador ajustado + regla + metadatos (versiones, hash del dataset)
    ├── report.json                     # CV por pliegue, regla, métricas OOF y Test, comparación con el cuaderno
    └── oof_predictions.csv             # predicciones Out-of-Fold del Train
```

`oof_predictions.csv` permite recalibrar la regla sin reentrenar, por ejemplo si cambia la razón de costos FN:FP de la Tarea 1, como indica el dictamen del Cuaderno 02.

## 6. Verificación frente a los cuadernos

`report.json` incluye la clave `comparacion_cuaderno`, que contrasta cada cifra obtenida con la publicada en el cuaderno correspondiente (`NOTEBOOK_REFERENCE` en `config.py`).

### 6.1 Resultados de la validación

Entorno: Python 3.15.2, scikit-learn 1.9.1, imbalanced-learn 0.14.2, pandas 3.1.2, numpy 2.5.5. Los cuadernos se ejecutaron con Python 3.11.9; no registran la versión de xgboost. La columna «xgboost 3.4.1» corresponde a los artefactos de `artifacts/` (la versión que instala hoy `requirements.txt`). La columna «xgboost 3.1.0» repite los modelos que contienen XGBoost con esa versión, solo para la verificación.

| Tarea · rol | Modelo | Indicador | Cuaderno | Pipeline · xgboost 3.4.1 | Pipeline · xgboost 3.1.0 |
|---|---|---|---|---|---|
| T1 · Champion | `StackingClassifier` | PR-AUC CV | 0.8266 ± 0.0054 | 0.8293 ± 0.0043 | 0.8269 ± 0.0055 |
| | | Umbral (OOF) | 0.172 | 0.181 | 0.175 |
| | | PR-AUC Test | 0.8326 | 0.8335 | 0.8335 |
| T1 · Runner-Up | `XGBClassifier` | PR-AUC CV | 0.8234 | 0.8273 | 0.8235 |
| | | Umbral (OOF) | 0.409 | 0.421 | 0.409 |
| | | PR-AUC Test | 0.8278 | 0.8294 | 0.8288 |
| T2 · Champion | `RandomForestClassifier` | F1-Macro CV | 0.2834 ± 0.0136 | **0.2834 ± 0.0136** | no usa XGBoost |
| | | λ* (OOF) | 0.1 | **0.1** | |
| | | F1-Macro Test | 0.2588 | **0.2588** | |
| T2 · Runner-Up | `HistGradientBoostingClassifier` | F1-Macro CV | 0.2673 ± 0.0071 | **0.2673 ± 0.0071** | no usa XGBoost |
| | | λ* (OOF) | 0.3 | **0.3** | |
| | | F1-Macro Test | 0.2610 | **0.2610** | |
| T3 · Champion | `StackingRegressor` | RMSE CV | 2.6907 ± 0.0417 | 2.6888 ± 0.0417 | 2.6904 ± 0.0418 |
| | | Intervalo 80 % (OOF) | [−3.34, +3.63] | [−3.34, +3.62] | [−3.34, +3.63] |
| | | RMSE Test | 2.7181 | 2.7161 | 2.7178 |
| | | Cobertura Test | 0.797 | 0.798 | 0.797 |
| T3 · Runner-Up | `XGBRegressor` | RMSE CV | 2.6929 | 2.6895 | 2.6925 |
| | | RMSE Test | 2.7188 | 2.7157 | 2.7185 |

Conclusiones:

- **Los modelos sin XGBoost reproducen exactamente los cuadernos** (Tarea 2: métricas CV, λ* y todas las métricas de Test). Esto confirma que partición, preprocesamiento, validación cruzada, calibración de reglas y evaluación son las mismas.
- **Los modelos con XGBoost dependen de la versión de xgboost.** Con 3.0.0, 3.0.2, 3.0.5 y 3.1.0 (todas dan el mismo resultado) quedan a ≤ 0.003 del cuaderno; con 3.4.1 la métrica principal se desplaza hasta 0.004 y el umbral de la Tarea 1 hasta 0.01. En todos los casos la diferencia es menor que la desviación entre pliegues. Para la máxima fidelidad con los cuadernos: `pip install "xgboost>=3.0,<3.2"`.
- **La inferencia desde los artefactos reproduce al decimal las métricas de Test** registradas en `report.json` (PR-AUC y *recall* de T1, F1-Macro de T2, RMSE y cobertura de T3), tanto con los Champion como con los Runner-Up.

Tiempos de referencia en esta máquina: Runner-Up de las tres tareas ≈ 0.3 min; Champion ≈ 14.5 min (dominados por los dos *stacking*).
