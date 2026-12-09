"""
Pipeline de entrenamiento de extremo a extremo.

Etapas (idénticas al protocolo de los Cuadernos 01–04):

1. Carga e higienización estructural (``load_and_clean_structure``).
2. Partición maestra 80/20 estratificada por ``loan_status × loan_grade``
   (``stratification_key`` + ``split_holdout_data``), común a las tres tareas.
3. Por cada tarea: extracción de ``(X, y)`` con los 9 predictores de originación
   (``get_task_dataset``) y codificación ordinal A–G en la Tarea 2.
4. Por cada modelo (Champion / Runner-Up):
   a. predicciones Out-of-Fold con 5 pliegues → estimación CV de la métrica principal;
   b. calibración de la regla de decisión sobre esas predicciones OOF;
   c. ajuste sobre el Train completo;
   d. evaluación **única** en Test con la regla calibrada;
   e. persistencia del modelo, la regla, el informe y las predicciones OOF.
5. Manifiesto global con trazabilidad (hash del dataset, versiones, tiempos).
"""

import hashlib
import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder

from ..data_preparation import (BASE_CATEGORICAL_FEATURES, BASE_NUMERIC_FEATURES, GRADE_ORDER,
                                get_task_dataset, load_and_clean_structure, stratification_key)
from ..evaluation_utils import (evaluate_binary_predictions, evaluate_multiclass_predictions,
                                evaluate_regression_predictions, get_oof_predictions,
                                split_holdout_data)
from . import config as C
from .decision_rules import (PriorCorrectionRule, ResidualIntervalRule, ThresholdRule,
                             rule_to_dict)

logger = logging.getLogger("credit_risk.pipeline")

FEATURES = BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES
BUNDLE_FILE = "model.joblib"
REPORT_FILE = "report.json"
OOF_FILE = "oof_predictions.csv"
MANIFEST_FILE = "manifest.json"


# --------------------------------------------------------------------------- utilidades
def _to_builtin(obj):
    """Convierte tipos NumPy/pandas a tipos nativos serializables en JSON."""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json(path, data):
    path.write_text(json.dumps(_to_builtin(data), indent=2, ensure_ascii=False), encoding="utf-8")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def library_versions():
    import imblearn
    import sklearn
    import xgboost
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "imbalanced-learn": imblearn.__version__,
            "xgboost": xgboost.__version__}


def _fold_scores(spec, y, oof, cv, X):
    """Métrica principal por pliegue a partir de las predicciones OOF (mismos pliegues que la CV)."""
    y = np.asarray(y)
    scores = []
    for _, va in cv.split(X, y):
        if spec.kind == "binary":
            scores.append(average_precision_score(y[va], oof[va]))
        elif spec.kind == "multiclass":
            scores.append(f1_score(y[va], oof[va].argmax(axis=1), average="macro"))
        else:
            scores.append(np.sqrt(mean_squared_error(y[va], oof[va])))
    return np.array(scores)


def _compare(report, reference):
    """Contrasta las cifras obtenidas con las publicadas en el cuaderno."""
    if not reference:
        return {}
    out = {"cv": {"pipeline": report["cv"]["media"], "cuaderno": reference["cv"]}}
    for key, ref in reference.get("regla", {}).items():
        out[f"regla.{key}"] = {"pipeline": report["regla_decision"].get(key), "cuaderno": ref}
    for key, ref in reference.get("test", {}).items():
        out[f"test.{key}"] = {"pipeline": report["test"]["regla_calibrada"].get(key), "cuaderno": ref}
    for v in out.values():
        if v["pipeline"] is not None:
            v["diferencia"] = v["pipeline"] - v["cuaderno"]
    return out


# --------------------------------------------------------------------------- evaluación por tipo de tarea
def _calibrate(spec, y_train, oof):
    if spec.kind == "binary":
        return ThresholdRule.calibrate(y_train, oof, C.MIN_RECALL)
    if spec.kind == "multiclass":
        return PriorCorrectionRule.calibrate(y_train, oof, C.LAMBDA_GRID, len(GRADE_ORDER))
    return ResidualIntervalRule.calibrate(y_train, oof, C.INTERVAL_QUANTILES)


def _evaluate(spec, rule, y, scores):
    """
    Métricas con la regla calibrada y con la regla por defecto (umbral 0.50 / λ = 0);
    ``scores`` son probabilidades de la clase 1, matriz de probabilidades o predicción continua.
    """
    y = np.asarray(y)
    if spec.kind == "binary":
        out = {}
        for label, pred in [("regla_calibrada", rule.apply(scores)), ("regla_por_defecto", (scores >= 0.5).astype(int))]:
            m = evaluate_binary_predictions(y, pred, scores, cost_fn=C.COST_FN, cost_fp=C.COST_FP)
            approved = pred == 0
            m["tasa_aprobacion"] = float(approved.mean())
            m["tasa_default_aprobados"] = float(y[approved].mean()) if approved.any() else float("nan")
            out[label] = m
        return out
    if spec.kind == "multiclass":
        out = {}
        for label, pred in [("regla_calibrada", rule.apply(scores)), ("regla_por_defecto", scores.argmax(axis=1))]:
            m = evaluate_multiclass_predictions(y, pred, scores)
            m["subestimacion_riesgo"] = float(np.mean(pred < y))
            m["sobreestimacion_riesgo"] = float(np.mean(pred > y))
            m["f1_por_grado"] = dict(zip(GRADE_ORDER, f1_score(y, pred, labels=list(range(len(GRADE_ORDER))),
                                                               average=None, zero_division=0)))
            out[label] = m
        return out
    m = evaluate_regression_predictions(y, scores)
    resid = y - scores
    m["cobertura_intervalo"] = rule.coverage(y, scores)
    m["subestimacion_gt_1pp"] = float(np.mean(resid > 1))
    m["sobreestimacion_gt_1pp"] = float(np.mean(resid < -1))
    return {"regla_calibrada": m}


def _primary(spec, metrics):
    return metrics["regla_calibrada"][spec.primary_metric]


# --------------------------------------------------------------------------- pipeline
class CreditRiskTrainingPipeline:
    """
    Orquestador del entrenamiento de las tres tareas.

    Parameters
    ----------
    data_path : ruta del CSV original.
    output_dir : carpeta de artefactos (se crea si no existe).
    tasks : subconjunto de ``config.TASKS``.
    roles : subconjunto de ``config.ROLES`` ("champion", "runner_up").
    """

    def __init__(self, data_path=C.DEFAULT_DATA_PATH, output_dir=C.DEFAULT_ARTIFACTS_DIR,
                 tasks=C.TASKS, roles=C.ROLES):
        unknown = set(tasks) - set(C.TASKS) | set(roles) - set(C.ROLES)
        if unknown:
            raise ValueError(f"Valores no reconocidos: {sorted(unknown)}")
        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir)
        self.tasks = list(tasks)
        self.roles = list(roles)

    # ---------------------------------------------------------------- etapas 1-2
    def load_and_split(self):
        """Higienización estructural y partición maestra común a las tres tareas."""
        df_clean, audit = load_and_clean_structure(self.data_path)
        logger.info("Datos higienizados: %s filas (auditoría: %s)", f"{len(df_clean):,}",
                    "; ".join(f"{r.regla}: -{r.filas_eliminadas}" for r in audit.itertuples() if r.filas_eliminadas))
        train_df, test_df, _, _ = split_holdout_data(df_clean, stratification_key(df_clean), test_size=C.TEST_SIZE,
                                                     stratify=True, random_state=C.RANDOM_STATE)
        logger.info("Partición maestra: Train %s | Test %s", f"{len(train_df):,}", f"{len(test_df):,}")
        self.split_info = {
            "dataset": str(self.data_path), "sha256": _sha256(self.data_path),
            "filas_higienizadas": len(df_clean), "train": len(train_df), "test": len(test_df),
            "auditoria": audit.to_dict(orient="records"),
        }
        return train_df, test_df

    # ---------------------------------------------------------------- etapa 3
    @staticmethod
    def task_data(task, train_df, test_df):
        """``(X_train, y_train, X_test, y_test)``; en la Tarea 2 el grado se codifica 0–6 (A–G)."""
        X_train, y_train = get_task_dataset(train_df, task)
        X_test, y_test = get_task_dataset(test_df, task)
        if C.TASK_SPECS[task].kind == "multiclass":
            le = LabelEncoder().fit(GRADE_ORDER)
            y_train = pd.Series(le.transform(y_train), index=y_train.index, name=y_train.name)
            y_test = pd.Series(le.transform(y_test), index=y_test.index, name=y_test.name)
        return X_train, y_train, X_test, y_test

    # ---------------------------------------------------------------- etapa 4
    def train_model(self, task, role, X_train, y_train, X_test, y_test):
        spec = C.TASK_SPECS[task]
        model_spec = spec.models[role]
        estimator = model_spec.builder(y_train)
        cv = spec.make_cv()
        tag = f"[{task} | {role}: {model_spec.name}]"

        # a. Out-of-Fold
        t0 = time.perf_counter()
        logger.info("%s predicciones Out-of-Fold (%d pliegues)...", tag, C.N_SPLITS)
        oof = get_oof_predictions(estimator, X_train, y_train, cv, method=spec.oof_method)
        if spec.kind == "binary":
            oof = oof[:, 1]
        fold_scores = _fold_scores(spec, y_train, oof, cv, X_train)
        t_oof = time.perf_counter() - t0
        logger.info("%s %s CV = %.4f +/- %.4f (%.0fs)", tag, spec.primary_metric, fold_scores.mean(),
                    fold_scores.std(), t_oof)

        # b. regla de decisión calibrada sobre OOF
        rule = _calibrate(spec, y_train, oof)
        logger.info("%s regla de decisión: %s", tag, rule.describe())
        oof_metrics = _evaluate(spec, rule, y_train, oof)

        # c. ajuste final sobre el Train completo
        t0 = time.perf_counter()
        final = clone(estimator).fit(X_train, y_train)
        t_fit = time.perf_counter() - t0
        logger.info("%s ajuste sobre Train completo (%.0fs)", tag, t_fit)

        # d. evaluación única en Test
        test_scores = final.predict(X_test) if spec.kind == "regression" else final.predict_proba(X_test)
        if spec.kind == "binary":
            test_scores = test_scores[:, 1]
        test_metrics = _evaluate(spec, rule, y_test, test_scores)
        logger.info("%s Test %s = %.4f", tag, spec.primary_metric, _primary(spec, test_metrics))

        # e. persistencia
        report = {
            "tarea": task, "objetivo": spec.target, "rol": role, "modelo": model_spec.name,
            "metrica_principal": spec.primary_metric,
            "cv": {"media": fold_scores.mean(), "std": fold_scores.std(), "pliegues": fold_scores},
            "regla_decision": rule_to_dict(rule), "regla_descripcion": rule.describe(),
            "oof": oof_metrics, "test": test_metrics,
            "n_train": len(y_train), "n_test": len(y_test),
            "tiempos_s": {"oof": t_oof, "ajuste_final": t_fit},
        }
        report["comparacion_cuaderno"] = _compare(report, C.NOTEBOOK_REFERENCE.get((task, role)))
        self._save(task, role, final, rule, report, y_train, oof)
        return report

    def _save(self, task, role, estimator, rule, report, y_train, oof):
        out = self.output_dir / task / role
        out.mkdir(parents=True, exist_ok=True)
        spec = C.TASK_SPECS[task]
        bundle = {
            "task": task, "role": role, "model_name": report["modelo"], "target": spec.target,
            "kind": spec.kind, "features": FEATURES, "estimator": estimator,
            "decision_rule": rule_to_dict(rule),
            "classes": GRADE_ORDER if spec.kind == "multiclass" else None,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "versions": library_versions(), "dataset_sha256": self.split_info["sha256"],
        }
        joblib.dump(bundle, out / BUNDLE_FILE, compress=3)
        _write_json(out / REPORT_FILE, report)

        # Las OOF permiten recalibrar la regla (p. ej., otra razón de costos) sin reentrenar.
        oof_df = pd.DataFrame({"y_true": np.asarray(y_train)})
        if spec.kind == "multiclass":
            for k, g in enumerate(GRADE_ORDER):
                oof_df[f"proba_{g}"] = oof[:, k]
        else:
            oof_df["oof"] = oof
        oof_df.to_csv(out / OOF_FILE, index=False)
        logger.info("[%s | %s] artefactos guardados en %s", task, role, out)

    # ---------------------------------------------------------------- etapa 5
    def _update_manifest(self, results, elapsed):
        path = self.output_dir / MANIFEST_FILE
        manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"modelos": {}}
        if manifest.get("datos", {}).get("sha256") not in (None, self.split_info["sha256"]):
            logger.warning("El dataset cambió respecto del manifiesto previo: se reinicia el manifiesto.")
            manifest = {"modelos": {}}
        manifest["datos"] = self.split_info
        manifest["versiones"] = library_versions()
        manifest["configuracion"] = {
            "random_state": C.RANDOM_STATE, "test_size": C.TEST_SIZE, "n_splits": C.N_SPLITS,
            "feature_engineering": C.USE_FE, "preprocesamiento": C.PREPROCESSING,
            "min_recall": C.MIN_RECALL, "costos_fn_fp": [C.COST_FN, C.COST_FP],
            "cuantiles_intervalo": C.INTERVAL_QUANTILES,
        }
        for (task, role), rep in results.items():
            manifest["modelos"].setdefault(task, {})[role] = {
                "modelo": rep["modelo"], "artefacto": f"{task}/{role}/{BUNDLE_FILE}",
                "cv": {rep["metrica_principal"]: rep["cv"]["media"], "std": rep["cv"]["std"]},
                "regla_decision": rep["regla_descripcion"],
                "test": {k: v for k, v in rep["test"]["regla_calibrada"].items() if not isinstance(v, dict)},
            }
        manifest["ultima_ejecucion"] = {
            "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tareas": self.tasks, "roles": self.roles, "duracion_s": elapsed,
        }
        _write_json(path, manifest)
        return manifest

    def run(self):
        """Ejecuta todas las etapas y devuelve el manifiesto actualizado."""
        t0 = time.perf_counter()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Inicio del pipeline | tareas=%s | roles=%s", self.tasks, self.roles)
        train_df, test_df = self.load_and_split()
        results = {}
        for task in self.tasks:
            X_train, y_train, X_test, y_test = self.task_data(task, train_df, test_df)
            logger.info("Tarea %s: Train %s | Test %s", task, X_train.shape, X_test.shape)
            for role in self.roles:
                results[(task, role)] = self.train_model(task, role, X_train, y_train, X_test, y_test)
        elapsed = time.perf_counter() - t0
        manifest = self._update_manifest(results, elapsed)
        logger.info("Pipeline completado en %.1f min. Manifiesto: %s", elapsed / 60, self.output_dir / MANIFEST_FILE)
        return manifest, results
