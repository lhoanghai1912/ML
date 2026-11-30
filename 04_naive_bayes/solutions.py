"""Module 04 — Bài giải mẫu."""
import numpy as np


class GaussianNB:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        eps = self.var_smoothing * X.var(axis=0).max()
        self.theta_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        self.var_ = np.array([X[y == c].var(axis=0) for c in self.classes_]) + eps
        counts = np.array([np.sum(y == c) for c in self.classes_])
        self.log_prior_ = np.log(counts / counts.sum())
        return self

    def joint_log_likelihood(self, X):
        # broadcasting: X (n,1,d) với theta (1,K,d) → (n,K,d), rồi cộng theo d
        diff = X[:, None, :] - self.theta_[None, :, :]
        log_pdf = -0.5 * np.log(2 * np.pi * self.var_)[None] - diff ** 2 / (2 * self.var_[None])
        return self.log_prior_[None, :] + log_pdf.sum(axis=2)

    def predict(self, X):
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]


class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        counts = np.array([X[y == c].sum(axis=0) for c in self.classes_])  # (K, d) = N_cj
        smoothed = counts + self.alpha  # mẫu số (N_c + α·d) = tổng hàng của smoothed
        self.feature_log_prob_ = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        n_c = np.array([np.sum(y == c) for c in self.classes_])
        self.log_prior_ = np.log(n_c / n_c.sum())
        return self

    def joint_log_likelihood(self, X):
        return self.log_prior_[None, :] + X @ self.feature_log_prob_.T

    def predict(self, X):
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]
