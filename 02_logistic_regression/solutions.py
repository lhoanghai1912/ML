"""Module 02 — Bài giải mẫu."""
import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    # σ(z) = exp(-log(1 + e^{-z})); logaddexp(0, -z) = log(1 + e^{-z}) tính ổn định
    return np.exp(-np.logaddexp(0.0, -z))


def binary_cross_entropy(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class LogisticRegressionGD:
    def __init__(self, lr=0.1, n_iters=2000, l2=0.0):
        self.lr = lr
        self.n_iters = n_iters
        self.l2 = l2
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        for _ in range(self.n_iters):
            p = sigmoid(X @ self.w + self.b)
            error = p - y                       # (n,)
            grad_w = X.T @ error / n + self.l2 * self.w
            grad_b = error.mean()
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


def confusion_matrix(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def precision_recall_f1(y_true, y_pred):
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return float(precision), float(recall), float(f1)


def roc_auc(y_true, scores):
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    # so sánh mọi cặp (pos, neg) bằng broadcasting — O(n₊·n₋), đủ cho bài tập
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def pr_auc(y_true, scores):
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], y_true[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    # mỗi ngưỡng = một giá trị điểm phân biệt → lấy vị trí cuối của mỗi nhóm điểm bằng nhau
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp, fp = tp[last], fp[last]
    precision = tp / (tp + fp)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def best_threshold_by_cost(y_true, scores, cost_fn, cost_fp):
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    candidates = np.r_[np.unique(scores), scores.max() + 1.0]   # phần tử cuối: dự đoán toàn âm
    pred = scores[None, :] >= candidates[:, None]                # (n_ngưỡng, n)
    fn = np.sum(~pred & (y_true == 1), axis=1)
    fp = np.sum(pred & (y_true == 0), axis=1)
    costs = cost_fn * fn + cost_fp * fp
    best = int(np.argmin(costs))
    return float(candidates[best]), float(costs[best])

