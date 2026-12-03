"""Module 01 — Linear Regression. Chấm bài: python run.py 01"""
import numpy as np


def add_bias(X):
    """Bài 1. Thêm cột toàn số 1 vào BÊN TRÁI X (n, d) → (n, d+1)."""
    raise NotImplementedError


def fit_normal_equation(X, y):
    """Bài 2. Giải OLS bằng công thức đóng. Trả về w shape (d+1,), w[0] là bias.

    Dùng np.linalg.lstsq hoặc np.linalg.solve, không dùng np.linalg.inv.
    """
    raise NotImplementedError


class LinearRegressionGD:
    """Bài 3. Linear regression bằng batch gradient descent trên MSE.

    - fit(X, y): khởi tạo w = 0 (gồm bias), lặp n_iters bước,
      lưu MSE mỗi bước vào self.loss_history (list).
    - predict(X): trả về ŷ.
    Thuộc tính sau khi fit: self.w (d+1,), w[0] là bias.
    fit phải trả về self (test gọi nối chuỗi, ví dụ LinearRegressionGD(...).fit(X, y).predict(X)).
    """

    def __init__(self, lr=0.1, n_iters=1000):
        self.lr = lr
        self.n_iters = n_iters
        self.w = None
        self.loss_history = []

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError


def polynomial_features(x, degree):
    """Bài 4. x shape (n,) → ma trận (n, degree) gồm các cột x, x², ..., x^degree."""
    raise NotImplementedError


def ridge_closed_form(X, y, alpha):
    """Bài 5. Ridge: w = (X̃ᵀX̃ + αI')⁻¹X̃ᵀy, I' có phần tử [0,0] = 0 (không phạt bias).

    Trả về w shape (d+1,), w[0] là bias.
    Lưu ý: alpha = 0 và X có cột phụ thuộc tuyến tính → X̃ᵀX̃ suy biến, np.linalg.solve báo lỗi.
    Giải hệ (X̃ᵀX̃ + αI')w = X̃ᵀy bằng np.linalg.lstsq để mọi trường hợp đều có nghiệm.
    """
    raise NotImplementedError


def r2_score(y, y_pred):
    """Bài 6. R² = 1 − SS_res / SS_tot."""
    raise NotImplementedError


def validation_curve(x, y, degrees, alpha=0.0, val_ratio=0.25, seed=0):
    """Bài 7. Validation curve theo bậc đa thức.

    x shape (n,), y shape (n,). Chia train/val một lần:
        idx = np.random.default_rng(seed).permutation(n)
        n_val = int(round(val_ratio * n)); val = idx[:n_val]; train = idx[n_val:]
    Với mỗi bậc p trong degrees: polynomial_features(x, p) → ridge_closed_form(..., alpha)
    trên tập train (không chuẩn hoá thêm) → tính MSE trên train và trên val.
    Trả về (train_mse, val_mse), hai mảng shape (len(degrees),).
    """
    raise NotImplementedError
