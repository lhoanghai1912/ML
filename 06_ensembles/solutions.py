"""Module 06 — Bài giải mẫu."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def bootstrap_sample(n, rng):
    idx = rng.integers(0, n, n)
    oob_mask = np.ones(n, dtype=bool)
    oob_mask[idx] = False
    return idx, oob_mask


class RandomForestClassifier:
    def __init__(self, n_estimators=100, max_features="sqrt", max_depth=None, seed=0):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.seed = seed

    def _tree_proba(self, tree, X):
        # cây có thể chỉ thấy một phần các lớp → đặt cột xác suất theo tree.classes_
        proba = np.zeros((len(X), self.n_classes_))
        proba[:, tree.classes_.astype(int)] = tree.predict_proba(X)
        return proba

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        n = len(X)
        self.n_classes_ = y.max() + 1
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        oob_votes = np.zeros((n, self.n_classes_))
        for _ in range(self.n_estimators):
            idx, oob = bootstrap_sample(n, rng)
            tree = DecisionTreeClassifier(max_features=self.max_features, max_depth=self.max_depth,
                                          random_state=int(rng.integers(1 << 31)))
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
            if oob.any():
                oob_votes[oob] += self._tree_proba(tree, X[oob])
        has_oob = oob_votes.sum(axis=1) > 0
        self.oob_score_ = float(np.mean(oob_votes[has_oob].argmax(1) == y[has_oob]))
        return self

    def predict_proba(self, X):
        return np.mean([self._tree_proba(t, X) for t in self.trees_], axis=0)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


class AdaBoostClassifier:
    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators

    def fit(self, X, y):
        n = len(X)
        w = np.full(n, 1 / n)
        self.stumps_, self.alphas_ = [], []
        for _ in range(self.n_estimators):
            stump = DecisionTreeClassifier(max_depth=1).fit(X, y, sample_weight=w)
            pred = stump.predict(X)
            eps = np.clip(np.sum(w[pred != y]), 1e-10, 1 - 1e-10)
            alpha = 0.5 * np.log((1 - eps) / eps)
            w = w * np.exp(-alpha * y * pred)  # đúng: y·h = 1 → giảm; sai: y·h = −1 → tăng
            w /= w.sum()
            self.stumps_.append(stump)
            self.alphas_.append(alpha)
        return self

    def decision_function(self, X):
        return sum(a * s.predict(X) for a, s in zip(self.alphas_, self.stumps_))

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)


class GradientBoostingRegressor:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def fit(self, X, y):
        self.init_ = float(np.mean(y))
        F = np.full(len(y), self.init_)
        self.trees_, self.train_loss_ = [], []
        for _ in range(self.n_estimators):
            residual = y - F  # gradient âm của ½(y − F)²
            tree = DecisionTreeRegressor(max_depth=self.max_depth).fit(X, residual)
            F += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
            self.train_loss_.append(float(np.mean((y - F) ** 2)))
        return self

    def predict(self, X):
        return self.init_ + self.learning_rate * sum(t.predict(X) for t in self.trees_)
