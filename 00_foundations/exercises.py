"""Module 00 — Nền tảng. Điền code vào các chỗ `raise NotImplementedError`.

Chấm bài: python run.py 00
"""
import numpy as np


def standardize(X_train, X_test):
    """Bài 1. Chuẩn hoá về mean 0, std 1 theo từng cột.

    Mean và std PHẢI tính trên X_train, rồi áp cho cả X_train và X_test.
    Nếu std của một cột = 0, thay bằng 1 để tránh chia cho 0.
    Trả về (X_train_scaled, X_test_scaled).
    """
    raise NotImplementedError


def train_test_split(X, y, test_size=0.2, seed=0):
    """Bài 2. Xáo trộn rồi chia dữ liệu.

    Dùng rng = np.random.default_rng(seed) và rng.permutation(n).
    Số mẫu test = int(round(n * test_size)), lấy từ đầu hoán vị.
    Trả về (X_train, X_test, y_train, y_test).
    """
    raise NotImplementedError


def one_hot(y, n_classes):
    """Bài 3. y: mảng số nguyên shape (n,) → ma trận (n, n_classes) toàn 0, có 1 ở cột y[i]."""
    raise NotImplementedError


def softmax(Z):
    """Bài 4. Softmax theo từng hàng của Z shape (n, k), ổn định số (trừ max mỗi hàng)."""
    raise NotImplementedError


def numerical_gradient(f, x, eps=1e-5):
    """Bài 5. Gradient số bằng sai phân trung tâm.

    f: hàm nhận vector x shape (d,) trả về số thực.
    Trả về vector shape (d,).
    """
    raise NotImplementedError


def gradient_descent(grad, x0, lr=0.1, n_iters=100):
    """Bài 6. Gradient descent cơ bản.

    grad: hàm nhận x trả về gradient tại x.
    Trả về (x_cuối, history) với history là list các x qua mỗi bước (gồm cả x0).
    """
    raise NotImplementedError


def pairwise_sq_distances(A, B):
    """Bài 7. Ma trận khoảng cách Euclid BÌNH PHƯƠNG giữa mọi hàng của A (m,d) và B (n,d).

    Kết quả shape (m, n). Không dùng vòng lặp Python.
    Gợi ý: ‖a − b‖² = ‖a‖² + ‖b‖² − 2 a·b. Kẹp kết quả >= 0 (sai số làm tròn).
    """
    raise NotImplementedError
