"""Module 07 — Bài giải mẫu."""
import numpy as np


def _sign(z):
    return np.where(z >= 0, 1, -1)


def hinge_loss(w, b, X, y, lam):
    margins = y * (X @ w + b)
    return float(0.5 * lam * w @ w + np.mean(np.maximum(0.0, 1.0 - margins)))


class Perceptron:
    def __init__(self, lr=1.0, n_epochs=100):
        self.lr = lr
        self.n_epochs = n_epochs

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        for _ in range(self.n_epochs):
            errors = 0
            for xi, yi in zip(X, y):
                if yi * (xi @ self.w + self.b) <= 0:
                    self.w += self.lr * yi * xi
                    self.b += self.lr * yi
                    errors += 1
            if errors == 0:
                break
        return self

    def predict(self, X):
        return _sign(X @ self.w + self.b)


class LinearSVM:
    def __init__(self, lam=0.01, lr=0.1, n_iters=1000):
        self.lam = lam
        self.lr = lr
        self.n_iters = n_iters

    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        self.loss_history = []
        for _ in range(self.n_iters):
            margin = y * (X @ self.w + self.b)
            active = margin < 1  # chỉ mẫu vi phạm lề đóng góp gradient
            grad_w = self.lam * self.w - (y[active] @ X[active]) / n
            grad_b = -y[active].sum() / n
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
            self.loss_history.append(hinge_loss(self.w, self.b, X, y, self.lam))
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return _sign(self.decision_function(X))


def rbf_kernel(A, B, gamma):
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(sq, 0.0))


class KernelPerceptron:
    def __init__(self, gamma=1.0, n_epochs=20):
        self.gamma = gamma
        self.n_epochs = n_epochs

    def fit(self, X, y):
        self.X_, self.y_ = X, y
        self.alpha = np.zeros(len(X))
        K = rbf_kernel(X, X, self.gamma)
        for _ in range(self.n_epochs):
            errors = 0
            for i in range(len(X)):
                if y[i] * np.sum(self.alpha * y * K[:, i]) <= 0:
                    self.alpha[i] += 1
                    errors += 1
            if errors == 0:
                break
        return self

    def predict(self, X):
        K = rbf_kernel(self.X_, X, self.gamma)  # (n_train, m)
        return _sign((self.alpha * self.y_) @ K)
