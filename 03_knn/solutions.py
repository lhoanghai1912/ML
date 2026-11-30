"""Module 03 — Bài giải mẫu."""
import numpy as np


def euclidean_distances(A, B):
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.sqrt(np.maximum(sq, 0.0))


def _neighbors(X_train, X, k):
    D = euclidean_distances(X, X_train)
    # stable sort: khi khoảng cách bằng nhau, điểm train xuất hiện trước được ưu tiên (giống sklearn)
    return np.argsort(D, axis=1, kind="stable")[:, :k]


class KNNClassifier:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y).astype(int)
        return self

    def predict(self, X):
        idx = _neighbors(self.X_, np.asarray(X, dtype=float), self.k)
        votes = self.y_[idx]  # (m, k)
        n_classes = self.y_.max() + 1
        # bincount từng hàng; argmax trả về chỉ số nhỏ nhất khi hoà
        return np.array([np.bincount(row, minlength=n_classes).argmax() for row in votes])


class KNNRegressor:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y, dtype=float)
        return self

    def predict(self, X):
        idx = _neighbors(self.X_, np.asarray(X, dtype=float), self.k)
        return self.y_[idx].mean(axis=1)


def k_fold_indices(n, k=5, seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    out = []
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        out.append((train, val))
    return out


def cross_val_score(model_factory, X, y, k=5, seed=0):
    scores = []
    for train, val in k_fold_indices(len(X), k, seed):
        model = model_factory()  # model mới cho mỗi fold
        model.fit(X[train], y[train])
        scores.append(np.mean(model.predict(X[val]) == y[val]))
    return np.array(scores)
