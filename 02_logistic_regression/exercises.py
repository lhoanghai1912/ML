"""Module 02 — Logistic Regression. Chấm bài: python run.py 02"""
import numpy as np


def sigmoid(z):
    """Bài 1. σ(z) = 1/(1+e^{-z}). Không được sinh cảnh báo overflow với z = ±1000.

    Gợi ý: np.where(z >= 0, 1/(1+e^{-z}), e^z/(1+e^z)) VẪN overflow, vì np.where tính
    cả hai nhánh trên toàn mảng rồi mới chọn. Hai cách đúng:
    - mask boolean: pos = z >= 0; tính 1/(1+e^{-z}) chỉ trên z[pos],
      e^z/(1+e^z) chỉ trên z[~pos], ghi vào mảng kết quả;
    - một dòng: np.exp(-np.logaddexp(0, -z))   (vì log(1+e^{-z}) = logaddexp(0, -z)).
    """
    raise NotImplementedError


def binary_cross_entropy(y, p, eps=1e-12):
    """Bài 2. BCE trung bình. Kẹp p vào [eps, 1-eps] trước khi lấy log."""
    raise NotImplementedError


class LogisticRegressionGD:
    """Bài 3. Logistic regression nhị phân bằng batch GD.

    Loss = BCE trung bình + (l2 / 2) * ‖w‖²   (không phạt bias b)
    - fit(X, y): w = zeros(d), b = 0, lặp n_iters bước.
    - predict_proba(X): trả về P(y=1|x) shape (n,).
    - predict(X, threshold=0.5): trả về nhãn 0/1.
    fit phải trả về self (test gọi nối chuỗi, ví dụ LogisticRegressionGD(...).fit(X, y).predict(X)).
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


def pr_auc(y_true, scores):
    """Bài 7. PR-AUC dạng average precision (AP) bậc thang, khớp sklearn average_precision_score.

    AP = Σ_n (R_n − R_{n−1}) · P_n, với R_0 = 0, duyệt các ngưỡng là các giá trị điểm
    phân biệt từ cao xuống thấp (dự đoán dương khi score >= ngưỡng). Điểm bằng nhau
    đi chung một ngưỡng. Giả sử có ít nhất một positive.
    """
    raise NotImplementedError


def best_threshold_by_cost(y_true, scores, cost_fn, cost_fp):
    """Bài 8. Chọn ngưỡng làm tổng chi phí cost_fn·FN + cost_fp·FP nhỏ nhất.

    Dự đoán dương khi scores >= threshold. Ứng viên: np.unique(scores) cộng một ngưỡng
    lớn hơn max(scores) (dự đoán toàn âm). Trả về (threshold, total_cost).
    """
    raise NotImplementedError
