"""Module 00 — Bài giải mẫu."""
import numpy as np


def standardize(X_train, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std == 0, 1.0, std)  # cột hằng số: tránh chia 0
    return (X_train - mean) / std, (X_test - mean) / std


def train_test_split(X, y, test_size=0.2, seed=0):
    n = len(X)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = int(round(n * test_size))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def one_hot(y, n_classes):
    out = np.zeros((len(y), n_classes))
    out[np.arange(len(y)), y] = 1.0  # fancy indexing: hàng i, cột y[i]
    return out


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)  # không đổi kết quả, tránh exp tràn số
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def numerical_gradient(f, x, eps=1e-5):
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = eps
        grad[i] = (f(x + e) - f(x - e)) / (2 * eps)
    return grad


def gradient_descent(grad, x0, lr=0.1, n_iters=100):
    x = np.asarray(x0, dtype=float).copy()
    history = [x.copy()]
    for _ in range(n_iters):
        x = x - lr * grad(x)
        history.append(x.copy())
    return x, history


def pairwise_sq_distances(A, B):
    A_sq = (A ** 2).sum(axis=1)[:, None]  # (m, 1)
    B_sq = (B ** 2).sum(axis=1)[None, :]  # (1, n)
    D = A_sq + B_sq - 2 * A @ B.T          # (m, n)
    return np.maximum(D, 0.0)
