"""Module 09 — Bài giải mẫu."""
import numpy as np


def covariance_matrix(X):
    Xc = X - X.mean(axis=0)
    return Xc.T @ Xc / (len(X) - 1)


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        n = len(X)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)  # S đã sắp giảm dần
        # cố định dấu: phần tử lớn nhất (trị tuyệt đối) của mỗi component là dương
        signs = np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(axis=1)])
        Vt = Vt * signs[:, None]
        var = S ** 2 / (n - 1)
        k = self.n_components
        self.components_ = Vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = var[:k] / var.sum()
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_


def n_components_for_variance(ratios, threshold=0.95):
    # sai số làm tròn: trừ một lượng nhỏ để 0.95 tích luỹ "đúng bằng" vẫn tính là đạt
    return int(np.searchsorted(np.cumsum(ratios), threshold - 1e-12) + 1)


def reconstruction_error(X, X_hat):
    return float(np.mean((X - X_hat) ** 2))
