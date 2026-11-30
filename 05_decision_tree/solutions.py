"""Module 05 — Bài giải mẫu."""
import numpy as np


def _proportions(y):
    _, counts = np.unique(y, return_counts=True)
    return counts / counts.sum()


def gini(y):
    if len(y) == 0:
        return 0.0
    p = _proportions(y)
    return float(1.0 - np.sum(p ** 2))


def entropy(y):
    if len(y) == 0:
        return 0.0
    p = _proportions(y)  # np.unique chỉ trả lớp có mặt → p > 0
    return float(-np.sum(p * np.log2(p)))


_CRITERIA = {"gini": gini, "entropy": entropy}


def information_gain(y, y_left, y_right, criterion="gini"):
    f = _CRITERIA[criterion]
    n = len(y)
    return f(y) - len(y_left) / n * f(y_left) - len(y_right) / n * f(y_right)


def best_split(X, y, criterion="gini"):
    best = (None, None, 0.0)
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        thresholds = (values[:-1] + values[1:]) / 2  # trung điểm giữa các giá trị liên tiếp
        for t in thresholds:
            mask = X[:, j] <= t
            gain = information_gain(y, y[mask], y[~mask], criterion)
            if gain > best[2]:
                best = (j, float(t), gain)
    return best


class DecisionTreeClassifier:
    def __init__(self, max_depth=None, min_samples_split=2, criterion="gini"):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.root = None

    def fit(self, X, y):
        self.root = self._build(np.asarray(X, float), np.asarray(y).astype(int), 0)
        return self

    def _leaf(self, y):
        return {"leaf": True, "value": int(np.bincount(y).argmax())}

    def _build(self, X, y, depth):
        if (len(np.unique(y)) == 1
                or (self.max_depth is not None and depth >= self.max_depth)
                or len(y) < self.min_samples_split):
            return self._leaf(y)
        j, t, gain = best_split(X, y, self.criterion)
        if j is None or gain <= 0:
            return self._leaf(y)
        mask = X[:, j] <= t
        return {
            "leaf": False, "feature": j, "threshold": t,
            "left": self._build(X[mask], y[mask], depth + 1),
            "right": self._build(X[~mask], y[~mask], depth + 1),
        }

    def _predict_one(self, x):
        node = self.root
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["value"]

    def predict(self, X):
        return np.array([self._predict_one(x) for x in np.asarray(X, float)])

    def depth(self):
        def _d(node):
            return 0 if node["leaf"] else 1 + max(_d(node["left"]), _d(node["right"]))
        return _d(self.root)
