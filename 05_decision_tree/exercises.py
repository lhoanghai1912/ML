"""Module 05 — Decision Tree. Chấm bài: python run.py 05"""
import numpy as np


def gini(y):
    """Bài 1a. Gini impurity = 1 − Σ p_k². y rỗng → 0."""
    raise NotImplementedError


def entropy(y):
    """Bài 1b. Entropy = −Σ p_k log₂ p_k (bỏ qua p_k = 0). y rỗng → 0."""
    raise NotImplementedError


def information_gain(y, y_left, y_right, criterion="gini"):
    """Bài 2. IG = I(y) − (n_L/n) I(y_left) − (n_R/n) I(y_right). criterion: 'gini' | 'entropy'."""
    raise NotImplementedError


def best_split(X, y, criterion="gini"):
    """Bài 3. Tìm phép chia tốt nhất.

    Duyệt mọi đặc trưng j; ngưỡng ứng viên là trung điểm giữa các giá trị DUY NHẤT liên tiếp
    (đã sắp xếp) của X[:, j]. Trái: X[:, j] <= t, phải: X[:, j] > t.
    Trả về (feature, threshold, gain). Không có phép chia hợp lệ → (None, None, 0.0).
    """
    raise NotImplementedError


class DecisionTreeClassifier:
    """Bài 4. Cây phân loại đệ quy.

    Dừng tách khi: node thuần nhất, hoặc depth == max_depth, hoặc số mẫu < min_samples_split,
    hoặc gain tốt nhất <= 0. Lá dự đoán lớp đa số (hoà → nhãn nhỏ nhất).
    Gợi ý biểu diễn node: dict {"leaf": True, "value": c} hoặc
    {"leaf": False, "feature": j, "threshold": t, "left": ..., "right": ...}.

    - fit(X, y) → self
    - predict(X) → mảng nhãn
    - depth() → độ sâu cây (cây chỉ có 1 lá → 0)
    Giả định nhãn là số nguyên không âm.
    """

    def __init__(self, max_depth=None, min_samples_split=2, criterion="gini"):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.root = None

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def depth(self):
        raise NotImplementedError
