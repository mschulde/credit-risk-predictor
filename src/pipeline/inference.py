"""
Inferencia sobre solicitudes nuevas con los artefactos del pipeline de entrenamiento.

Cada artefacto contiene el estimador ajustado (que recibe los 9 predictores de
originación sin transformar: la ingeniería de características, la imputación,
el escalado y la codificación viven dentro del propio pipeline) y su regla de
decisión calibrada sobre predicciones Out-of-Fold.
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..data_preparation import BASE_CATEGORICAL_FEATURES, BASE_NUMERIC_FEATURES
from . import config as C
from .decision_rules import rule_from_dict
from .training import BUNDLE_FILE, MANIFEST_FILE, library_versions

logger = logging.getLogger("credit_risk.pipeline")

FEATURES = BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES


def validate_applications(df):
    """
    Verifica el esquema de entrada y señala registros físicamente inconsistentes.

    Se exigen los 9 predictores de originación (las columnas adicionales, incluidos
    los objetivos si vinieran en el archivo, se ignoran). Los nulos se admiten: se
    imputan dentro del pipeline. Las reglas de inconsistencia son las mismas de
    ``load_and_clean_structure`` (edad > 100 o antigüedad laboral > edad); aquí no
    se eliminan filas, solo se marcan.

    Returns
    -------
    X : pandas.DataFrame con los 9 predictores.
    inconsistent : pandas.Series booleana.
    """
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")
    X = df[FEATURES].copy()
    for col in BASE_NUMERIC_FEATURES:
        try:
            X[col] = pd.to_numeric(X[col])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"La columna numérica '{col}' contiene valores no numéricos") from exc
    inconsistent = (X["person_age"] > 100) | (X["person_emp_length"] > X["person_age"])
    return X, inconsistent.rename("registro_inconsistente")


class CreditRiskPredictor:
    """
    Aplica los modelos de las tres tareas y sus reglas de decisión.

    Uso::

        predictor = CreditRiskPredictor.load("artifacts", role="champion")
        resultados = predictor.predict(solicitudes_df)
    """

    def __init__(self, bundles):
        if not bundles:
            raise ValueError("No se cargó ningún modelo.")
        self.bundles = bundles
        self.rules = {task: rule_from_dict(b["decision_rule"]) for task, b in bundles.items()}

    @classmethod
    def load(cls, artifacts_dir=C.DEFAULT_ARTIFACTS_DIR, role="champion", tasks=C.TASKS):
        artifacts_dir = Path(artifacts_dir)
        bundles = {}
        for task in tasks:
            path = artifacts_dir / task / role / BUNDLE_FILE
            if not path.exists():
                raise FileNotFoundError(f"No existe el artefacto {path}. Ejecute antes: "
                                        f"python run_pipeline.py train --tasks {task} --roles {role}")
            bundles[task] = joblib.load(path)
        current = library_versions()
        for task, b in bundles.items():
            diff = {k: (v, current.get(k)) for k, v in b["versions"].items() if k != "python" and current.get(k) != v}
            if diff:
                logger.warning("[%s] versiones distintas a las de entrenamiento: %s", task, diff)
        return cls(bundles)

    def describe(self):
        """Resumen de los modelos cargados y sus reglas."""
        return pd.DataFrame([{"tarea": t, "modelo": b["model_name"], "rol": b["role"],
                              "regla": self.rules[t].describe(), "entrenado": b["trained_at"]}
                             for t, b in self.bundles.items()]).set_index("tarea")

    # ---------------------------------------------------------------- por tarea
    def predict_default(self, X):
        """Tarea 1: probabilidad de incumplimiento y decisión con el umbral calibrado."""
        b, rule = self.bundles["classification_default"], self.rules["classification_default"]
        proba = b["estimator"].predict_proba(X)[:, 1]
        flag = rule.apply(proba)
        return pd.DataFrame({
            "prob_incumplimiento": proba,
            "decision_credito": np.where(flag == 1, "RECHAZAR/REVISAR", "APROBAR"),
        }, index=X.index)

    def predict_grade(self, X):
        """Tarea 2: calificación A–G con la corrección de prior calibrada."""
        b, rule = self.bundles["classification_grade"], self.rules["classification_grade"]
        proba = b["estimator"].predict_proba(X)
        codes = rule.apply(proba)
        grades = np.asarray(b["classes"])[codes]
        out = pd.DataFrame({
            "grado_predicho": grades,
            "prob_grado_predicho": proba[np.arange(len(codes)), codes],
            "grado_requiere_revision": np.isin(grades, C.REVIEW_GRADES),
        }, index=X.index)
        for k, g in enumerate(b["classes"]):
            out[f"prob_grado_{g}"] = proba[:, k]
        return out

    def predict_rate(self, X):
        """Tarea 3: tasa puntual (p.p.) y su intervalo empírico de fijación de precio."""
        b, rule = self.bundles["regression_rate"], self.rules["regression_rate"]
        pred = b["estimator"].predict(X)
        low, high = rule.apply(pred)
        return pd.DataFrame({"tasa_predicha": pred, "tasa_intervalo_inf": low,
                             "tasa_intervalo_sup": high}, index=X.index)

    # ---------------------------------------------------------------- conjunto
    def predict(self, df, keep_input=True):
        """Valida la entrada y aplica las tareas cargadas; devuelve una fila por solicitud."""
        X, inconsistent = validate_applications(df)
        if inconsistent.any():
            logger.warning("%d solicitud(es) con datos físicamente inconsistentes (marcadas en "
                           "'registro_inconsistente').", int(inconsistent.sum()))
        parts = [df if keep_input else X, inconsistent]
        dispatch = {"classification_default": self.predict_default,
                    "classification_grade": self.predict_grade,
                    "regression_rate": self.predict_rate}
        for task in C.TASKS:
            if task in self.bundles:
                parts.append(dispatch[task](X))
        return pd.concat(parts, axis=1)


def load_manifest(artifacts_dir=C.DEFAULT_ARTIFACTS_DIR):
    path = Path(artifacts_dir) / MANIFEST_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
