"""Module 09 — PCA. Chấm bài: python run.py 09"""
import numpy as np


def covariance_matrix(X):
    """Bài 1. Ma trận hiệp phương sai (d, d), chia n − 1. Không dùng np.cov."""
    raise NotImplementedError


class PCA:
    """Bài 2. PCA bằng SVD (np.linalg.svd(Xc, full_matrices=False)).

    fit(X):
        self.mean_
        self.components_               (k, d) — k hàng đầu của Vᵀ
        self.explained_variance_       (k,)   — s² / (n − 1)
        self.explained_variance_ratio_ (k,)   — chia cho TỔNG phương sai của mọi thành phần
    Quy ước dấu: đổi dấu mỗi component sao cho phần tử có trị tuyệt đối lớn nhất là dương.
    transform(X) = (X − mean) @ components_.T
    inverse_transform(Z) = Z @ components_ + mean
    fit phải trả về self (test gọi nối chuỗi, ví dụ PCA(...).fit(X).transform(X)).
    """

    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        raise NotImplementedError

    def transform(self, X):
        raise NotImplementedError

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        raise NotImplementedError


def n_components_for_variance(ratios, threshold=0.95):
    """Bài 3. Số thành phần nhỏ nhất để tổng tích luỹ ratios >= threshold."""
    raise NotImplementedError


def reconstruction_error(X, X_hat):
    """Bài 4. Mean squared error trên mọi phần tử."""
    raise NotImplementedError
