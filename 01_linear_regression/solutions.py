"""Module 01 — Bài giải mẫu."""
import numpy as np


def add_bias(X):
    return np.hstack([np.ones((X.shape[0], 1)), X])


def fit_normal_equation(X, y):
    Xb = add_bias(X)
    # lstsq giải min ‖Xb w − y‖² ổn định số, kể cả khi XᵀX suy biến
    w, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    return w


class LinearRegressionGD:
    def __init__(self, lr=0.1, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.w = None
        self.loss_history = []

    def fit(self, X, y):
        Xb = add_bias(X)
        n, d = Xb.shape
        self.w = np.zeros(d)
        self.loss_history = []
        for _ in range(self.n_iters):
            residual = Xb @ self.w - y
            self.loss_history.append(float(np.mean(residual ** 2)))
            grad = (2 / n) * Xb.T @ residual
            self.w -= self.lr * grad
        return self

    def predict(self, X):
        return add_bias(X) @ self.w


def polynomial_features(x, degree):
    x = np.asarray(x).ravel()
    return np.column_stack([x ** p for p in range(1, degree + 1)])


def ridge_closed_form(X, y, alpha):
    Xb = add_bias(X)
    I = np.eye(Xb.shape[1])
    I[0, 0] = 0.0  # không phạt bias
    # lstsq thay solve: alpha = 0 với X̃ suy biến vẫn cho nghiệm (chuẩn nhỏ nhất)
    w, *_ = np.linalg.lstsq(Xb.T @ Xb + alpha * I, Xb.T @ y, rcond=None)
    return w


def r2_score(y, y_pred):
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1.0 - ss_res / ss_tot


def validation_curve(x, y, degrees, alpha=0.0, val_ratio=0.25, seed=0):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float)
    idx = np.random.default_rng(seed).permutation(len(x))
    n_val = int(round(val_ratio * len(x)))
    val, tr = idx[:n_val], idx[n_val:]
    train_mse, val_mse = [], []
    for p in degrees:
        w = ridge_closed_form(polynomial_features(x[tr], p), y[tr], alpha)
        pred_tr = add_bias(polynomial_features(x[tr], p)) @ w
        pred_val = add_bias(polynomial_features(x[val], p)) @ w
        train_mse.append(np.mean((y[tr] - pred_tr) ** 2))
        val_mse.append(np.mean((y[val] - pred_val) ** 2))
    return np.array(train_mse), np.array(val_mse)
