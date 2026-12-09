"""
Configuración congelada del pipeline de producción.

Este módulo solo transcribe decisiones ya tomadas en los cuadernos; no introduce
criterios nuevos:

- ``USE_FE`` y las variables derivadas: dictamen del Cuaderno 01.
- ``PREPROCESSING``: configuración ganadora del diseño factorial Jitter × SMOTE
  (sin Jitter y sin SMOTE en las tres tareas, Cuadernos 02–04).
- Hiperparámetros: ``best_params_`` de las búsquedas ``GridSearchCV`` /
  ``RandomizedSearchCV`` de cada cuaderno (no se vuelven a optimizar).
- Champion / Runner-Up y reglas de decisión: dictamen de cada cuaderno.
- ``NOTEBOOK_REFERENCE``: cifras publicadas en los cuadernos, usadas solo para
  verificar que el pipeline las reproduce.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor, StackingClassifier,
                              StackingRegressor)
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from xgboost import XGBClassifier, XGBRegressor

from ..custom_transformers import build_model_pipeline

# --------------------------------------------------------------------------- rutas
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = ROOT / "data" / "credit_risk_dataset.csv"
DEFAULT_ARTIFACTS_DIR = ROOT / "artifacts"

# --------------------------------------------------------------------------- protocolo común
RANDOM_STATE = 42
TEST_SIZE = 0.20          # partición maestra 80/20 (Cuaderno 01)
N_SPLITS = 5              # validación cruzada externa: predicciones Out-of-Fold
INNER_SPLITS = 3          # validación interna del meta-estimador del stacking
USE_FE = True             # Cuaderno 01: se aceptan las 2 variables derivadas
PREPROCESSING = {"jitter_std": None, "smote": False}

# --------------------------------------------------------------------------- reglas de decisión
MIN_RECALL = 0.80                                  # Tarea 1: piso de recall del umbral
COST_FN, COST_FP = 5.0, 1.0                        # Tarea 1: razón de costos FN:FP
LAMBDA_GRID = np.round(np.arange(0, 1.01, 0.1), 2)  # Tarea 2: corrección de prior
INTERVAL_QUANTILES = (0.10, 0.90)                  # Tarea 3: intervalo empírico del 80 %
REVIEW_GRADES = ("D", "E", "F", "G")               # Tarea 2: grados que exigen revisión humana

TASKS = ("classification_default", "classification_grade", "regression_rate")
ROLES = ("champion", "runner_up")


def neg_pos_ratio(y):
    """Razón negativos:positivos, valor de ``scale_pos_weight`` elegido en el Cuaderno 02."""
    y = np.asarray(y)
    return float((y == 0).sum() / (y == 1).sum())


def _pipe(estimator):
    """Equivalente al ``PB`` de los cuadernos: pipeline completo con la configuración adoptada."""
    return build_model_pipeline(estimator, feature_engineering=USE_FE, random_state=RANDOM_STATE,
                                **PREPROCESSING)


# --------------------------------------------------------------------------- Tarea 1: loan_status
def _t1_logistic(y):
    return _pipe(LogisticRegression(max_iter=2000, C=0.01, class_weight=None))


def _t1_random_forest(y):
    return _pipe(RandomForestClassifier(
        random_state=RANDOM_STATE, n_estimators=357, max_depth=30, max_features=0.5,
        min_samples_leaf=2, class_weight=None))


def _t1_hist_gb(y):
    return _pipe(HistGradientBoostingClassifier(
        random_state=RANDOM_STATE, early_stopping=True, learning_rate=0.03896217029789141,
        max_iter=575, max_leaf_nodes=30, min_samples_leaf=24, l2_regularization=0.04206039057901997,
        class_weight=None))


def _t1_xgb(y):
    return _pipe(XGBClassifier(
        random_state=RANDOM_STATE, n_estimators=280, learning_rate=0.10678883315833304, max_depth=5,
        subsample=0.8010716092915446, colsample_bytree=0.6269577069671723, min_child_weight=1,
        gamma=1.234380314193006, reg_lambda=0.3416347415306915, scale_pos_weight=neg_pos_ratio(y)))


def _t1_stacking(y):
    return StackingClassifier(
        estimators=[("lr", _t1_logistic(y)), ("rf", _t1_random_forest(y)),
                    ("hgb", _t1_hist_gb(y)), ("xgb", _t1_xgb(y))],
        final_estimator=LogisticRegression(),
        cv=StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE),
        stack_method="predict_proba", n_jobs=1)


# --------------------------------------------------------------------------- Tarea 2: loan_grade
def _t2_random_forest(y):
    return _pipe(RandomForestClassifier(
        random_state=RANDOM_STATE, n_estimators=221, max_depth=None, max_features="sqrt",
        min_samples_leaf=4, class_weight="balanced_subsample"))


def _t2_hist_gb(y):
    return _pipe(HistGradientBoostingClassifier(
        random_state=RANDOM_STATE, early_stopping=True, learning_rate=0.19030368381735815,
        max_iter=199, max_leaf_nodes=54, min_samples_leaf=33, l2_regularization=0.00019517224641449495,
        class_weight=None))


# --------------------------------------------------------------------------- Tarea 3: loan_int_rate
def _t3_ridge(y):
    return _pipe(Ridge(alpha=31.622776601683793))


def _t3_random_forest(y):
    return _pipe(RandomForestRegressor(
        random_state=RANDOM_STATE, n_estimators=287, max_depth=15, max_features=0.5, min_samples_leaf=5))


def _t3_hist_gb(y):
    return _pipe(HistGradientBoostingRegressor(
        random_state=RANDOM_STATE, early_stopping=True, learning_rate=0.010461499920091565,
        max_iter=700, max_leaf_nodes=28, min_samples_leaf=18, l2_regularization=0.017885301261862014))


def _t3_xgb(y):
    return _pipe(XGBRegressor(
        random_state=RANDOM_STATE, n_estimators=589, learning_rate=0.018585951462501547, max_depth=6,
        subsample=0.8270801311279966, colsample_bytree=0.5866823267538861, min_child_weight=2,
        gamma=0.7821212151464816, reg_lambda=0.26054534945804003))


def _t3_stacking(y):
    return StackingRegressor(
        estimators=[("ridge", _t3_ridge(y)), ("rf", _t3_random_forest(y)),
                    ("hgb", _t3_hist_gb(y)), ("xgb", _t3_xgb(y))],
        final_estimator=RidgeCV(), cv=KFold(INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=1)


# --------------------------------------------------------------------------- especificación por tarea
@dataclass(frozen=True)
class ModelSpec:
    name: str
    builder: Callable  # builder(y_train) -> estimador sin ajustar que recibe X crudo (9 predictores)


@dataclass(frozen=True)
class TaskSpec:
    task: str
    target: str
    kind: str                 # "binary" | "multiclass" | "regression"
    primary_metric: str
    greater_is_better: bool
    oof_method: str           # método de cross_val_predict
    models: dict = field(default_factory=dict)

    def make_cv(self):
        if self.kind == "regression":
            return KFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        return StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


TASK_SPECS = {
    "classification_default": TaskSpec(
        task="classification_default", target="loan_status", kind="binary",
        primary_metric="pr_auc", greater_is_better=True, oof_method="predict_proba",
        models={"champion": ModelSpec("StackingClassifier", _t1_stacking),
                "runner_up": ModelSpec("XGBClassifier", _t1_xgb)}),
    "classification_grade": TaskSpec(
        task="classification_grade", target="loan_grade", kind="multiclass",
        primary_metric="f1_macro", greater_is_better=True, oof_method="predict_proba",
        models={"champion": ModelSpec("RandomForestClassifier", _t2_random_forest),
                "runner_up": ModelSpec("HistGradientBoostingClassifier", _t2_hist_gb)}),
    "regression_rate": TaskSpec(
        task="regression_rate", target="loan_int_rate", kind="regression",
        primary_metric="rmse", greater_is_better=False, oof_method="predict",
        models={"champion": ModelSpec("StackingRegressor", _t3_stacking),
                "runner_up": ModelSpec("XGBRegressor", _t3_xgb)}),
}

# --------------------------------------------------------------------------- cifras de los cuadernos
# "cv": métrica principal en validación cruzada; "regla": valor calibrado sobre OOF;
# "test": evaluación única en prueba con la regla calibrada.
NOTEBOOK_REFERENCE = {
    ("classification_default", "champion"): {
        "cv": 0.8266, "regla": {"threshold": 0.1722},
        "test": {"pr_auc": 0.8326, "roc_auc": 0.9106, "precision": 0.5984, "recall": 0.8018}},
    ("classification_default", "runner_up"): {
        "cv": 0.8234, "regla": {"threshold": 0.4089},
        "test": {"pr_auc": 0.8278, "roc_auc": 0.9077, "precision": 0.5773, "recall": 0.8061}},
    ("classification_grade", "champion"): {
        "cv": 0.2834, "regla": {"lam": 0.1},
        "test": {"f1_macro": 0.2588, "accuracy": 0.4682, "adyacencia_pm1": 0.8451, "roc_auc_ovr": 0.7441}},
    ("classification_grade", "runner_up"): {
        "cv": 0.2673, "regla": {"lam": 0.3},
        "test": {"f1_macro": 0.2610, "accuracy": 0.4715, "adyacencia_pm1": 0.8527, "roc_auc_ovr": 0.7050}},
    ("regression_rate", "champion"): {
        "cv": 2.6907, "regla": {"q_low": -3.34, "q_high": 3.63},
        "test": {"rmse": 2.7181, "mae": 2.1730, "r2": 0.3013, "cobertura_intervalo": 0.7973}},
    ("regression_rate", "runner_up"): {
        "cv": 2.6929, "regla": {},
        "test": {"rmse": 2.7188, "mae": 2.1739, "r2": 0.3010}},
}
