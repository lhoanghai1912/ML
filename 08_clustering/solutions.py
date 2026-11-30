"""Module 08 — Bài giải mẫu."""
from collections import deque

import numpy as np


def _sq_dist(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0.0)


def kmeans_plus_plus_init(X, k, rng):
    n = len(X)
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        D2 = _sq_dist(X, np.array(centers)).min(axis=1)  # bình phương khoảng cách tới tâm gần nhất
        centers.append(X[rng.choice(n, p=D2 / D2.sum())])
    return np.array(centers)


class KMeans:
    def __init__(self, n_clusters=3, n_init=5, max_iter=300, seed=0):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.seed = seed

    def _run(self, X, rng):
        centers = kmeans_plus_plus_init(X, self.n_clusters, rng)
        for _ in range(self.max_iter):
            labels = _sq_dist(X, centers).argmin(axis=1)
            new = np.array([X[labels == k].mean(axis=0) if np.any(labels == k) else centers[k]
                            for k in range(self.n_clusters)])
            if np.allclose(new, centers):
                break
            centers = new
        D = _sq_dist(X, centers)
        labels = D.argmin(axis=1)
        return centers, labels, float(D[np.arange(len(X)), labels].sum())

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        best = min((self._run(X, rng) for _ in range(self.n_init)), key=lambda r: r[2])
        self.cluster_centers_, self.labels_, self.inertia_ = best
        return self

    def predict(self, X):
        return _sq_dist(X, self.cluster_centers_).argmin(axis=1)


def silhouette_score(X, labels):
    D = np.sqrt(_sq_dist(X, X))
    clusters = np.unique(labels)
    s = np.zeros(len(X))
    for i in range(len(X)):
        same = labels == labels[i]
        if same.sum() == 1:
            continue  # cụm 1 phần tử → s = 0
        a = D[i, same].sum() / (same.sum() - 1)  # trừ chính nó (khoảng cách 0)
        b = min(D[i, labels == c].mean() for c in clusters if c != labels[i])
        s[i] = (b - a) / max(a, b)
    return float(s.mean())


class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X):
        n = len(X)
        neighbors = [np.flatnonzero(row) for row in _sq_dist(X, X) <= self.eps ** 2]
        is_core = np.array([len(nb) >= self.min_samples for nb in neighbors])
        labels = np.full(n, -1)
        cluster = 0
        for i in range(n):
            if labels[i] != -1 or not is_core[i]:
                continue
            labels[i] = cluster
            queue = deque([i])
            while queue:
                p = queue.popleft()
                for q in neighbors[p]:
                    if labels[q] == -1:
                        labels[q] = cluster
                        if is_core[q]:  # chỉ core mới mở rộng cụm; border dừng ở đây
                            queue.append(q)
            cluster += 1
        self.labels_ = labels
        self.core_sample_mask_ = is_core
        return self


def _logsumexp(A, axis):
    mx = A.max(axis=axis, keepdims=True)
    return (mx + np.log(np.exp(A - mx).sum(axis=axis, keepdims=True))).squeeze(axis)


class GaussianMixture:
    def __init__(self, n_components=2, max_iter=200, tol=1e-6, reg=1e-6, seed=0):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg = reg
        self.seed = seed

    def _log_gaussian(self, X):
        n, d = X.shape
        out = np.empty((n, self.n_components))
        for k in range(self.n_components):
            diff = X - self.means_[k]
            _, logdet = np.linalg.slogdet(self.covariances_[k])
            maha = np.sum(diff * np.linalg.solve(self.covariances_[k], diff.T).T, axis=1)
            out[:, k] = -0.5 * (d * np.log(2 * np.pi) + logdet + maha)
        return out

    def _e_step(self, X):
        weighted = np.log(self.weights_)[None] + self._log_gaussian(X)
        log_norm = _logsumexp(weighted, axis=1)
        return np.exp(weighted - log_norm[:, None]), float(log_norm.mean())

    def fit(self, X):
        n, d = X.shape
        k = self.n_components
        rng = np.random.default_rng(self.seed)
        self.means_ = X[rng.choice(n, k, replace=False)].copy()
        self.covariances_ = np.array([np.cov(X.T) + self.reg * np.eye(d)] * k)
        self.weights_ = np.full(k, 1 / k)
        self.log_likelihood_history = []
        for _ in range(self.max_iter):
            resp, ll = self._e_step(X)
            self.log_likelihood_history.append(ll)
            Nk = resp.sum(axis=0) + 1e-12
            self.weights_ = Nk / n
            self.means_ = resp.T @ X / Nk[:, None]
            for j in range(k):
                diff = X - self.means_[j]
                self.covariances_[j] = (resp[:, j, None] * diff).T @ diff / Nk[j] + self.reg * np.eye(d)
            h = self.log_likelihood_history
            if len(h) > 1 and abs(h[-1] - h[-2]) < self.tol:
                break
        return self

    def predict_proba(self, X):
        return self._e_step(X)[0]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
