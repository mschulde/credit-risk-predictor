"""
Reglas de decisión de cada tarea, calibradas sobre predicciones Out-of-Fold.

Reproducen la sección 5.1 de los Cuadernos 02–04:

- Tarea 1 (``ThresholdRule``): umbral que maximiza F1 sujeto a ``recall >= min_recall``
  (se reutiliza ``tune_classification_threshold`` de ``evaluation_utils``).
- Tarea 2 (``PriorCorrectionRule``): ``ĝ = argmax_k p_k(x) / π_k^λ`` con λ elegido en
  una rejilla maximizando F1-Macro OOF.
- Tarea 3 (``ResidualIntervalRule``): intervalo ``[ŷ + q_low, ŷ + q_high]`` con los
  cuantiles de los residuos OOF.

Cada regla se serializa como diccionario plano para guardarse junto al modelo.
"""

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import f1_score

from ..evaluation_utils import tune_classification_threshold


@dataclass
class ThresholdRule:
    """P(incumplimiento) >= ``threshold`` → rechazar o derivar a revisión (clase 1)."""

    threshold: float
    min_recall: float
    kind: str = "threshold"

    @classmethod
    def calibrate(cls, y_true, oof_proba, min_recall):
        threshold, _ = tune_classification_threshold(y_true, oof_proba, min_recall=min_recall)
        return cls(threshold=float(threshold), min_recall=float(min_recall))

    def apply(self, proba_positive):
        return (np.asarray(proba_positive) >= self.threshold).astype(int)

    def describe(self):
        return f"umbral = {self.threshold:.4f} (max F1 con recall >= {self.min_recall:.2f}, OOF)"


@dataclass
class PriorCorrectionRule:
    """Calificación ``argmax_k p_k(x) / π_k^λ``; λ = 0 equivale a la regla de máxima probabilidad."""

    lam: float
    prior: list
    grid_scores: dict
    kind: str = "prior_correction"

    @staticmethod
    def decide(proba, prior, lam):
        return np.argmax(np.asarray(proba) / np.asarray(prior) ** lam, axis=1)

    @classmethod
    def calibrate(cls, y_true, oof_proba, lambdas, n_classes):
        y_true = np.asarray(y_true)
        prior = np.bincount(y_true, minlength=n_classes) / len(y_true)
        scores = np.array([f1_score(y_true, cls.decide(oof_proba, prior, lam), average="macro")
                           for lam in lambdas])
        best = int(np.argmax(scores))  # primera ocurrencia del máximo, como ``idxmax`` en el cuaderno
        return cls(lam=float(lambdas[best]), prior=prior.tolist(),
                   grid_scores={f"{float(l):.1f}": float(s) for l, s in zip(lambdas, scores)})

    def apply(self, proba):
        return self.decide(proba, self.prior, self.lam)

    def describe(self):
        return f"lambda = {self.lam:.1f} (max F1-Macro OOF en la rejilla 0.0-1.0)"


@dataclass
class ResidualIntervalRule:
    """Intervalo empírico de fijación de precio ``[ŷ + q_low, ŷ + q_high]`` en p.p."""

    q_low: float
    q_high: float
    quantiles: tuple
    kind: str = "residual_interval"

    @classmethod
    def calibrate(cls, y_true, oof_pred, quantiles):
        resid = np.asarray(y_true) - np.asarray(oof_pred)
        q_low, q_high = np.quantile(resid, quantiles)
        return cls(q_low=float(q_low), q_high=float(q_high), quantiles=tuple(float(q) for q in quantiles))

    def apply(self, pred):
        pred = np.asarray(pred)
        return pred + self.q_low, pred + self.q_high

    def coverage(self, y_true, pred):
        resid = np.asarray(y_true) - np.asarray(pred)
        return float(np.mean((resid >= self.q_low) & (resid <= self.q_high)))

    def describe(self):
        nominal = 100 * (self.quantiles[1] - self.quantiles[0])
        return f"intervalo {nominal:.0f} % = [pred {self.q_low:+.2f}, pred {self.q_high:+.2f}] p.p. (OOF)"


_RULES = {r.kind: r for r in (ThresholdRule, PriorCorrectionRule, ResidualIntervalRule)}


def rule_to_dict(rule):
    return asdict(rule)


def rule_from_dict(data):
    data = dict(data)
    cls = _RULES[data.pop("kind")]
    return cls(**data)
