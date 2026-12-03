"""Module 04 — Naive Bayes. Chấm bài: python run.py 04"""
import numpy as np


class GaussianNB:
    """Bài 1. Gaussian Naive Bayes.

    fit(X, y):
        self.classes_  : các nhãn duy nhất (np.unique)
        self.log_prior_: (K,) log P(y=c)
        self.theta_    : (K, d) mean mỗi đặc trưng theo lớp
        self.var_      : (K, d) variance theo lớp + epsilon,
                         epsilon = var_smoothing * max variance của toàn bộ X (giống sklearn)
    joint_log_likelihood(X): (n, K) = log P(y=c) + Σ_j log N(x_j; μ_cj, σ²_cj)
    predict(X): nhãn có joint log-likelihood lớn nhất.
    fit phải trả về self (test gọi nối chuỗi, ví dụ GaussianNB(...).fit(X, y).predict(X)).
    """

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        raise NotImplementedError

    def joint_log_likelihood(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError


class MultinomialNB:
    """Bài 2. Multinomial Naive Bayes cho dữ liệu đếm.

    fit(X, y):
        self.classes_, self.log_prior_ như trên
        self.feature_log_prob_: (K, d) log θ_cj, θ_cj = (N_cj + α) / (N_c + α·d)
    joint_log_likelihood(X): (n, K) = log_prior + X @ feature_log_prob_.T
    predict(X)
    fit phải trả về self (test gọi nối chuỗi, ví dụ MultinomialNB(...).fit(X, y).predict(X)).
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        raise NotImplementedError

    def joint_log_likelihood(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
