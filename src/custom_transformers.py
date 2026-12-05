"""
Transformadores compatibles con Scikit-Learn y constructores de pipelines.
"""

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_preparation import BASE_CATEGORICAL_FEATURES, BASE_NUMERIC_FEATURES, DERIVED_FEATURES


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Genera dos ratios financieros deterministas fila a fila:

    - ``income_to_loan_ratio = person_income / (loan_amnt + 1)``: cobertura anual del capital.
    - ``emp_to_age_ratio = person_emp_length / person_age``: estabilidad laboral relativa.

    No aprende parámetros; los nulos de ``person_emp_length`` se propagan y se
    imputan en la etapa posterior del pipeline.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["income_to_loan_ratio"] = X["person_income"] / (X["loan_amnt"] + 1.0)
        X["emp_to_age_ratio"] = X["person_emp_length"] / X["person_age"]
        return X


class GaussianJitterTransformer(BaseEstimator, TransformerMixin):
    """
    Inyecta ruido gaussiano N(0, noise_std²) únicamente durante el entrenamiento.

    ``fit_transform`` (invocado por el pipeline sobre los datos de ajuste) añade
    el ruido de forma reproducible; ``transform`` (validación y prueba) es la
    identidad.
    """

    def __init__(self, noise_std=0.05, random_state=42):
        self.noise_std = noise_std
        self.random_state = random_state

    def fit(self, X, y=None):
        self.n_features_in_ = np.shape(X)[1]
        return self

    def transform(self, X):
        return X

    def fit_transform(self, X, y=None, **fit_params):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        return X + rng.normal(0.0, self.noise_std, size=X.shape)


def build_preprocessor(feature_engineering=True, jitter_std=None, random_state=42):
    """ColumnTransformer: mediana + escalado (+ jitter opcional) en numéricas; moda + One-Hot en categóricas."""
    numeric = BASE_NUMERIC_FEATURES + (DERIVED_FEATURES if feature_engineering else [])
    num_steps = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    if jitter_std:
        num_steps.append(("jitter", GaussianJitterTransformer(noise_std=jitter_std, random_state=random_state)))
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", cat_pipe, BASE_CATEGORICAL_FEATURES),
    ])


def build_model_pipeline(estimator, feature_engineering=True, jitter_std=None, smote=False,
                         random_state=42, extra_steps=None):
    """
    Pipeline completo (imblearn) ajustado íntegramente dentro de cada pliegue:
    [DomainFeatureEngineer] → preprocesamiento → [pasos extra] → [SMOTE] → estimador.

    Los hiperparámetros del estimador se acceden con el prefijo ``model__``.
    """
    steps = []
    if feature_engineering:
        steps.append(("fe", DomainFeatureEngineer()))
    steps.append(("prep", build_preprocessor(feature_engineering, jitter_std, random_state)))
    steps.extend(extra_steps or [])
    if smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
    steps.append(("model", estimator))
    return ImbPipeline(steps)
