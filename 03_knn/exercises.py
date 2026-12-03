"""Module 03 — KNN & Cross-Validation. Chấm bài: python run.py 03"""
import numpy as np


def euclidean_distances(A, B):
    """Bài 1. Khoảng cách Euclid (không bình phương) giữa mọi hàng A (m,d) và B (n,d) → (m,n).

    Không dùng vòng lặp Python.
    """
    raise NotImplementedError


class KNNClassifier:
    """Bài 2. KNN phân loại.

    - fit(X, y): lưu dữ liệu.
    - predict(X): với mỗi điểm, lấy k láng giềng gần nhất (np.argsort hoặc np.argpartition),
      bỏ phiếu đa số. Hoà phiếu → chọn nhãn có giá trị nhỏ nhất (np.bincount + argmax làm sẵn điều này).
    Giả định nhãn là số nguyên không âm.
    fit phải trả về self (test gọi nối chuỗi, ví dụ KNNClassifier(...).fit(X, y).predict(X)).
    """

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError


class KNNRegressor:
    """Bài 3. KNN hồi quy: dự đoán = trung bình y của k láng giềng gần nhất.

    fit phải trả về self (test gọi nối chuỗi, ví dụ KNNRegressor(...).fit(X, y).predict(X)).
    """

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError


def k_fold_indices(n, k=5, seed=0):
    """Bài 4. Chia chỉ số 0..n-1 thành k fold.

    Xáo trộn bằng np.random.default_rng(seed).permutation(n), rồi np.array_split thành k phần.
    Trả về list k cặp (train_idx, val_idx).
    """
    raise NotImplementedError


def cross_val_score(model_factory, X, y, k=5, seed=0):
    """Bài 5. K-fold CV cho bài toán phân loại.

    model_factory: hàm không tham số trả về một model MỚI có fit/predict.
    Trả về np.array k giá trị accuracy.
    """
    raise NotImplementedError
