"""Module 02 — Logistic Regression. Chấm bài: python run.py 02"""
import numpy as np


def sigmoid(z):
    """Bài 1. σ(z) = 1/(1+e^{-z}). Không được sinh cảnh báo overflow với z = ±1000.

    Gợi ý: với z < 0 dùng e^z/(1+e^z), hoặc np.exp(-np.logaddexp(0, -z)).
    """
    raise NotImplementedError


def binary_cross_entropy(y, p, eps=1e-12):
    """Bài 2. BCE trung bình. Kẹp p vào [eps, 1-eps] trước khi lấy log."""
    raise NotImplementedError


class LogisticRegressionGD:
    """Bài 3. Logistic regression nhị phân bằng batch GD.

    Loss = BCE + (l2 / 2) * ‖w‖²   (không phạt bias b)
    - fit(X, y): w = zeros(d), b = 0, lặp n_iters bước.
    - predict_proba(X): trả về P(y=1|x) shape (n,).
    - predict(X, threshold=0.5): trả về nhãn 0/1.
    """

    def __init__(self, lr=0.1, n_iters=2000, l2=0.0):
        self.lr = lr
        self.n_iters = n_iters
        self.l2 = l2
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def predict(self, X, threshold=0.5):
        raise NotImplementedError


def confusion_matrix(y_true, y_pred):
    """Bài 4. Trả về np.array [[TN, FP], [FN, TP]] (kiểu int)."""
    raise NotImplementedError


def precision_recall_f1(y_true, y_pred):
    """Bài 5. Trả về (precision, recall, f1). Nếu mẫu số = 0 thì giá trị đó = 0.0."""
    raise NotImplementedError


def roc_auc(y_true, scores):
    """Bài 6. ROC-AUC bằng công thức thứ hạng (Mann–Whitney), xử lý điểm bằng nhau.

    Gợi ý: dùng vòng lặp hoặc so sánh mọi cặp (pos, neg):
        AUC = mean( 1[s_pos > s_neg] + 0.5 * 1[s_pos == s_neg] )
    """
    raise NotImplementedError
