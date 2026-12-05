"""
Utilidades de partición, validación cruzada, calibración de umbral, métricas y gráficos.
"""

import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, log_loss,
    mean_absolute_error, mean_absolute_percentage_error, mean_squared_error,
    precision_recall_curve, precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedShuffleSplit, cross_val_predict, cross_validate, learning_curve, train_test_split,
)


# --------------------------------------------------------------------------- particiones
def split_holdout_data(X, y, test_size=0.2, stratify=True, random_state=42):
    """Partición Train/Test mediante ``StratifiedShuffleSplit`` o ``train_test_split`` aleatorio."""
    if stratify:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        tr, te = next(sss.split(X, y))
        return X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def compare_cv_splitters(estimator, X, y, splitters, scoring, task="classification"):
    """
    Contrasta esquemas de validación cruzada: desempeño medio, dispersión entre
    pliegues y fidelidad de la distribución del objetivo en cada pliegue de validación.

    Para clasificación se reporta la desviación absoluta máxima media de las
    proporciones de clase respecto de la distribución global; para regresión,
    la desviación estándar de la media del objetivo entre pliegues.
    """
    y_arr = np.asarray(y)
    rows = []
    for name, cv in splitters.items():
        res = cross_validate(clone(estimator), X, y, cv=cv, scoring=scoring, n_jobs=1)
        folds = [val for _, val in cv.split(X, y)]
        if task == "classification":
            classes, global_p = np.unique(y_arr, return_counts=True)
            global_p = global_p / len(y_arr)
            dev = [np.max(np.abs(np.array([np.mean(y_arr[v] == c) for c in classes]) - global_p))
                   for v in folds]
            dist = ("desv_max_prop_clase", float(np.mean(dev)))
        else:
            dist = ("std_media_objetivo", float(np.std([y_arr[v].mean() for v in folds])))
        rows.append({"esquema": name, "media": res["test_score"].mean(),
                     "std_entre_pliegues": res["test_score"].std(), dist[0]: dist[1]})
    return pd.DataFrame(rows).set_index("esquema")


def run_cv_benchmark(models, X, y, cv, scoring, sort_by, ascending=False):
    """
    Evalúa un diccionario ``{nombre: estimador}`` con ``cross_validate`` (``n_jobs=1``).
    Las métricas no disponibles para un modelo (p. ej. probabilidades en votación dura)
    se registran como NaN.
    """
    rows = []
    for name, model in models.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = cross_validate(clone(model), X, y, cv=cv, scoring=scoring, n_jobs=1,
                                     error_score=np.nan)
            except AttributeError:
                # Sin predict_proba ni decision_function utilizables: solo métricas basadas en etiquetas.
                label_only = {k: v for k, v in scoring.items()
                              if not any(t in v for t in ("auc", "log_loss", "average_precision", "brier"))}
                res = cross_validate(clone(model), X, y, cv=cv, scoring=label_only, n_jobs=1,
                                     error_score=np.nan)
        row = {"modelo": name}
        for metric in scoring:
            vals = res.get(f"test_{metric}", np.array([np.nan]))
            row[metric] = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
            row[f"{metric}_std"] = np.nanstd(vals) if np.isfinite(vals).any() else np.nan
        row["fit_time_s"] = res["fit_time"].mean()
        rows.append(row)
        print(f"  {name:<45s} {sort_by}={row[sort_by]:.4f}  ({row['fit_time_s']:.1f}s/pliegue)")
    return pd.DataFrame(rows).set_index("modelo").sort_values(sort_by, ascending=ascending)


def get_oof_predictions(estimator, X, y, cv, method="predict_proba"):
    """Predicciones Out-of-Fold mediante ``cross_val_predict``."""
    return cross_val_predict(clone(estimator), X, y, cv=cv, method=method, n_jobs=1)


def timed_fit(estimator, X, y):
    """Ajusta el estimador y devuelve ``(estimador, segundos)``."""
    t0 = time.perf_counter()
    estimator.fit(X, y)
    return estimator, time.perf_counter() - t0


# --------------------------------------------------------------------------- umbral
def tune_classification_threshold(y_true, y_proba, min_recall=0.70):
    """
    Umbral que maximiza F1 sujeto a ``recall >= min_recall`` sobre probabilidades OOF.

    Si ningún umbral satisface la restricción se devuelve el de máximo F1 global.

    Returns
    -------
    best_threshold : float
    curve : pandas.DataFrame con precision, recall y f1 por umbral.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    curve = pd.DataFrame({"threshold": thresholds, "precision": precision, "recall": recall, "f1": f1})
    feasible = curve[curve["recall"] >= min_recall]
    pool = feasible if len(feasible) else curve
    best = pool.loc[pool["f1"].idxmax()]
    return float(best["threshold"]), curve


# --------------------------------------------------------------------------- métricas
def evaluate_binary_predictions(y_true, y_pred, y_proba=None, cost_fn=5.0, cost_fp=1.0):
    """Métricas binarias, matriz de confusión y costo esperado por solicitud (FN:FP = cost_fn:cost_fp)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        out["roc_auc"] = roc_auc_score(y_true, y_proba)
        out["pr_auc"] = average_precision_score(y_true, y_proba)
    out.update({"TN": tn, "FP": fp, "FN": fn, "TP": tp,
                "costo_medio": (cost_fn * fn + cost_fp * fp) / len(y_true)})
    return out


def evaluate_multiclass_predictions(y_true, y_pred, y_proba=None):
    """Métricas multiclase con exactitud exacta y de adyacencia ordinal (±1 grado)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "accuracy": accuracy_score(y_true, y_pred),
        "adyacencia_pm1": np.mean(np.abs(y_true - y_pred) <= 1),
    }
    if y_proba is not None:
        labels = np.arange(y_proba.shape[1])
        out["roc_auc_ovr"] = roc_auc_score(y_true, y_proba, multi_class="ovr", labels=labels)
        out["log_loss"] = log_loss(y_true, y_proba, labels=labels)
    return out


def evaluate_regression_predictions(y_true, y_pred):
    """RMSE, MAE, R², MAPE (%) y proporción dentro de bandas de ±1 y ±2 p.p."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    err = np.abs(y_true - y_pred)
    return {
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "mape_pct": 100 * mean_absolute_percentage_error(y_true, y_pred),
        "banda_1pp": np.mean(err <= 1.0),
        "banda_2pp": np.mean(err <= 2.0),
    }


# --------------------------------------------------------------------------- gráficos
def plot_confusion_matrix(y_true, y_pred, labels, display_labels=None, title="Matriz de confusión", ax=None):
    """Matriz de confusión normalizada por fila, anotada con conteo absoluto y porcentaje."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = np.divide(cm, cm.sum(axis=1, keepdims=True), out=np.zeros(cm.shape),
                        where=cm.sum(axis=1, keepdims=True) > 0)
    if ax is None:
        _, ax = plt.subplots(figsize=(1.1 * len(labels) + 3, 1.0 * len(labels) + 2.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    names = display_labels if display_labels is not None else labels
    ax.set_xticks(range(len(labels)), names)
    ax.set_yticks(range(len(labels)), names)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n({100 * cm_norm[i, j]:.1f}%)", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=11 if len(labels) <= 3 else 8)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, label="Proporción de la clase real")
    return ax


def plot_learning_curve_analysis(estimator, X, y, cv, scoring, title, train_sizes=None, ax=None):
    """Curva de aprendizaje (media ± 1 desviación) en entrenamiento y validación."""
    train_sizes = np.linspace(0.1, 1.0, 5) if train_sizes is None else train_sizes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sizes, tr, va = learning_curve(clone(estimator), X, y, cv=cv, scoring=scoring,
                                       train_sizes=train_sizes, n_jobs=1)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    for scores, label in [(tr, "Entrenamiento"), (va, "Validación")]:
        m, s = scores.mean(axis=1), scores.std(axis=1)
        ax.plot(sizes, m, "o-", label=label)
        ax.fill_between(sizes, m - s, m + s, alpha=0.2)
    ax.set_xlabel("Tamaño del conjunto de entrenamiento (filas)")
    ax.set_ylabel(scoring)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    return pd.DataFrame({"n": sizes, "train": tr.mean(axis=1), "valid": va.mean(axis=1)})
