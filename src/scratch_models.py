"""
Implementaciones artesanales en NumPy de un árbol CART y de un bosque aleatorio,
compatibles con la API de Scikit-Learn (``fit``, ``predict``, ``predict_proba``, ``classes_``).
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def _impurity(counts, n, criterion):
    """Impureza por fila de una matriz de conteos (m × k) con totales ``n`` (m,)."""
    p = np.divide(counts, n[:, None], out=np.zeros_like(counts, dtype=float), where=n[:, None] > 0)
    if criterion == "gini":
        return 1.0 - np.sum(p ** 2, axis=1)
    logp = np.log2(p, out=np.zeros_like(p), where=p > 0)
    return -np.sum(p * logp, axis=1)


class ArbolDecisionArtesanal(ClassifierMixin, BaseEstimator):
    """
    Árbol de decisión CART binario.

    Parameters
    ----------
    criterion : {"gini", "entropy"}
    max_depth : int o None
    min_samples_split : int
    min_samples_leaf : int
    max_features : None, int, float, "sqrt" o "log2"
        Número de características candidatas evaluadas en cada nodo (selección aleatoria).
    random_state : int o None
    """

    def __init__(self, criterion="gini", max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features=None, random_state=None):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _n_candidate_features(self, n_features):
        mf = self.max_features
        if mf is None:
            return n_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, float):
            return max(1, int(mf * n_features))
        return min(int(mf), n_features)

    def _best_split(self, X, Y, features):
        """Busca el corte de máxima reducción de impureza evaluando todos los umbrales de forma vectorizada."""
        n = len(Y)
        msl = self.min_samples_leaf
        total = Y.sum(axis=0)
        parent = _impurity(total[None, :], np.array([n], float), self.criterion)[0]
        best_gain, best_f, best_thr = 0.0, None, None
        n_left = np.arange(1, n, dtype=float)
        n_right = n - n_left
        size_ok = (n_left >= msl) & (n_right >= msl)
        for f in features:
            order = np.argsort(X[:, f], kind="mergesort")
            xs = X[order, f]
            valid = size_ok & (xs[1:] != xs[:-1])
            if not valid.any():
                continue
            left = np.cumsum(Y[order], axis=0)[:-1]
            right = total - left
            child = (n_left * _impurity(left, n_left, self.criterion)
                     + n_right * _impurity(right, n_right, self.criterion)) / n
            child[~valid] = np.inf
            i = int(np.argmin(child))
            gain = parent - child[i]
            if gain > best_gain:
                best_gain, best_f, best_thr = gain, f, 0.5 * (xs[i] + xs[i + 1])
        return best_f, best_thr

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_enc = np.unique(np.asarray(y), return_inverse=True)
        k = len(self.classes_)
        Y = np.eye(k)[y_enc]
        self.n_features_in_ = X.shape[1]
        n_cand = self._n_candidate_features(self.n_features_in_)
        rng = np.random.default_rng(self.random_state)
        max_depth = np.inf if self.max_depth is None else self.max_depth

        feature, threshold, left, right, value = [], [], [], [], []

        def new_node(idx):
            feature.append(-1); threshold.append(0.0); left.append(-1); right.append(-1)
            value.append(Y[idx].mean(axis=0))
            return len(feature) - 1

        root = new_node(np.arange(len(y_enc)))
        stack = [(root, np.arange(len(y_enc)), 0)]
        while stack:
            node, idx, depth = stack.pop()
            if (depth >= max_depth or len(idx) < self.min_samples_split
                    or len(idx) < 2 * self.min_samples_leaf or value[node].max() == 1.0):
                continue
            feats = rng.choice(self.n_features_in_, n_cand, replace=False) if n_cand < self.n_features_in_ \
                else np.arange(self.n_features_in_)
            f, thr = self._best_split(X[idx], Y[idx], feats)
            if f is None:
                continue
            mask = X[idx, f] <= thr
            li, ri = idx[mask], idx[~mask]
            feature[node], threshold[node] = f, thr
            left[node], right[node] = new_node(li), new_node(ri)
            stack.append((left[node], li, depth + 1))
            stack.append((right[node], ri, depth + 1))

        self.feature_ = np.array(feature)
        self.threshold_ = np.array(threshold)
        self.left_ = np.array(left)
        self.right_ = np.array(right)
        self.value_ = np.array(value)
        return self

    def apply(self, X):
        """Índice de la hoja alcanzada por cada observación."""
        X = np.asarray(X, dtype=float)
        node = np.zeros(len(X), dtype=int)
        active = self.feature_[node] >= 0
        while active.any():
            a = np.where(active)[0]
            n = node[a]
            go_left = X[a, self.feature_[n]] <= self.threshold_[n]
            node[a] = np.where(go_left, self.left_[n], self.right_[n])
            active = self.feature_[node] >= 0
        return node

    def predict_proba(self, X):
        return self.value_[self.apply(X)]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class BosqueAleatorioArtesanal(ClassifierMixin, BaseEstimator):
    """
    Ensamble Bagging de ``ArbolDecisionArtesanal`` con muestreo bootstrap con
    reemplazo, submuestreo aleatorio de características por nodo y votación suave
    (promedio de probabilidades).
    """

    def __init__(self, n_estimators=30, criterion="gini", max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features="sqrt", random_state=None):
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_enc = np.unique(np.asarray(y), return_inverse=True)
        self.n_features_in_ = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        n = len(y_enc)
        self.estimators_ = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, n)
            tree = ArbolDecisionArtesanal(
                criterion=self.criterion, max_depth=self.max_depth,
                min_samples_split=self.min_samples_split, min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features, random_state=int(rng.integers(0, 2**31 - 1)),
            ).fit(X[idx], y_enc[idx])
            self.estimators_.append(tree)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        proba = np.zeros((len(X), len(self.classes_)))
        for tree in self.estimators_:
            # Una muestra bootstrap puede omitir clases: se ubican en su columna global.
            proba[:, tree.classes_] += tree.predict_proba(X)
        return proba / len(self.estimators_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
