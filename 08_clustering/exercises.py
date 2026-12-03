"""Module 08 — Clustering. Chấm bài: python run.py 08"""
import numpy as np


def kmeans_plus_plus_init(X, k, rng):
    """Bài 1. Chọn k tâm theo K-Means++.

    Tâm đầu: X[rng.integers(n)]. Tâm tiếp theo: chọn chỉ số với xác suất ∝ D(x)²
    (rng.choice(n, p=...)), D = khoảng cách tới tâm gần nhất đã chọn.
    Trả về mảng (k, d).
    """
    raise NotImplementedError


class KMeans:
    """Bài 2. K-Means (Lloyd) với khởi tạo K-Means++.

    fit(X): chạy n_init lần (mỗi lần dùng cùng một rng = default_rng(seed) tiếp nối),
    mỗi lần lặp tối đa max_iter vòng gán/cập nhật, dừng khi tâm không đổi (np.allclose).
    Cụm rỗng → giữ nguyên tâm cũ. Giữ kết quả có inertia nhỏ nhất.
    Thuộc tính: cluster_centers_ (k, d), labels_ (n,), inertia_ (float).
    predict(X): nhãn tâm gần nhất.
    fit phải trả về self (test gọi nối chuỗi, ví dụ KMeans(...).fit(X).predict(X)).
    """

    def __init__(self, n_clusters=3, n_init=5, max_iter=300, seed=0):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.seed = seed

    def fit(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError


def silhouette_score(X, labels):
    """Bài 3. Silhouette trung bình. s_i = (b − a)/max(a, b).

    a = khoảng cách TB tới điểm khác cùng cụm (cụm 1 phần tử → s_i = 0),
    b = min trên các cụm khác của khoảng cách TB tới điểm cụm đó.
    Khoảng cách Euclid (không bình phương).
    """
    raise NotImplementedError


class DBSCAN:
    """Bài 4. DBSCAN. fit(X) gán self.labels_: 0, 1, 2, ... theo thứ tự phát hiện, noise = −1.

    Láng giềng của i: mọi j với ‖x_i − x_j‖ <= eps (gồm cả i).
    Core: số láng giềng >= min_samples.
    Duyệt i theo thứ tự 0..n-1; gặp core chưa gán nhãn → tạo cụm mới, BFS (dùng hàng đợi):
    gán nhãn mọi láng giềng chưa có cụm; chỉ mở rộng tiếp từ các điểm core.
    fit phải trả về self (test gọi nối chuỗi, ví dụ DBSCAN(...).fit(X).labels_).
    """

    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X):
        raise NotImplementedError


class GaussianMixture:
    """Bài 5. GMM bằng EM, covariance đầy đủ.

    Khởi tạo: means_ = k điểm ngẫu nhiên của X (rng.choice(n, k, replace=False)),
              covariances_ = cov(X) + reg·I cho mọi thành phần, weights_ = 1/k.
    Mỗi vòng:
        E-step: log_resp = log π_k + log N(x; μ_k, Σ_k); chuẩn hoá bằng log-sum-exp.
        M-step: cập nhật weights_, means_, covariances_ (+ reg·I).
    Lưu self.log_likelihood_history (list, mean log-likelihood mỗi vòng, tính ở E-step).
    Dừng khi cải thiện < tol.
    predict_proba(X): (n, k) responsibilities;  predict(X): argmax.
    Gợi ý log N: dùng np.linalg.slogdet và np.linalg.solve.
    fit phải trả về self (test gọi nối chuỗi, ví dụ GaussianMixture(...).fit(X).predict(X)).
    """

    def __init__(self, n_components=2, max_iter=200, tol=1e-6, reg=1e-6, seed=0):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg = reg
        self.seed = seed

    def fit(self, X):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
