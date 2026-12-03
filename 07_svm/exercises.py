"""Module 07 — Perceptron & SVM. Chấm bài: python run.py 07

Mọi nhãn y ∈ {−1, +1}.
"""
import numpy as np


def hinge_loss(w, b, X, y, lam):
    """Bài 1. (lam/2)·‖w‖² + mean(max(0, 1 − y·(Xw + b)))."""
    raise NotImplementedError


class Perceptron:
    """Bài 2. Perceptron cổ điển.

    fit: w = 0, b = 0. Lặp tối đa n_epochs; mỗi epoch duyệt mẫu theo thứ tự,
    nếu y_i(wᵀx_i + b) <= 0 thì w += lr·y_i·x_i, b += lr·y_i.
    Dừng sớm khi một epoch không có lỗi.
    predict: sign (0 → +1).
    fit phải trả về self (test gọi nối chuỗi, ví dụ Perceptron(...).fit(X, y).predict(X)).
    """

    def __init__(self, lr=1.0, n_epochs=100):
        self.lr = lr
        self.n_epochs = n_epochs

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError


class LinearSVM:
    """Bài 3. SVM tuyến tính bằng sub-gradient descent trên toàn bộ dữ liệu.

    Tối thiểu (lam/2)‖w‖² + mean(hinge). Mỗi bước:
        margin = y·(Xw + b); active = margin < 1
        grad_w = lam·w − (y[active] @ X[active]) / n
        grad_b = −y[active].sum() / n
    Lưu self.loss_history.
    Lưu trọng số vào self.w shape (d,) và bias vào self.b (float).
    decision_function(X) = Xw + b;  predict = sign (0 → +1).
    fit phải trả về self (test gọi nối chuỗi, ví dụ LinearSVM(...).fit(X, y).predict(X)).
    """

    def __init__(self, lam=0.01, lr=0.1, n_iters=1000):
        self.lam = lam
        self.lr = lr
        self.n_iters = n_iters

    def fit(self, X, y):
        raise NotImplementedError

    def decision_function(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError


def rbf_kernel(A, B, gamma):
    """Bài 4. K[i, j] = exp(−gamma·‖A_i − B_j‖²), shape (m, n). Vectorize."""
    raise NotImplementedError


class KernelPerceptron:
    """Bài 5. Perceptron dạng đối ngẫu với kernel RBF.

    Lưu alpha (n,) = số lần mẫu i bị sai. f(x) = Σ alpha_i y_i K(x_i, x).
    fit: tính trước K = rbf_kernel(X, X); lặp n_epochs, duyệt i:
         nếu y_i · Σ_j alpha_j y_j K[j, i] <= 0 thì alpha_i += 1.
    predict: sign(f(x)) (0 → +1).
    fit phải trả về self (test gọi nối chuỗi, ví dụ KernelPerceptron(...).fit(X, y).predict(X)).
    """

    def __init__(self, gamma=1.0, n_epochs=20):
        self.gamma = gamma
        self.n_epochs = n_epochs

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
