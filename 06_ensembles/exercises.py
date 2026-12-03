"""Module 06 — Ensembles. Chấm bài: python run.py 06

Mô hình gốc: dùng sklearn.tree.DecisionTreeClassifier / DecisionTreeRegressor.
"""
import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: F401


def bootstrap_sample(n, rng):
    """Bài 1. Lấy n chỉ số có hoàn lại bằng rng.integers(0, n, n).

    Trả về (idx, oob_mask) với oob_mask[i] = True nếu mẫu i KHÔNG có trong idx.
    """
    raise NotImplementedError


class RandomForestClassifier:
    """Bài 2. Random Forest phân loại (nhãn số nguyên 0..K-1).

    fit(X, y):
        rng = np.random.default_rng(self.seed)
        Với mỗi cây: bootstrap → DecisionTreeClassifier(max_features=self.max_features,
        max_depth=self.max_depth, random_state=<số nguyên từ rng>) → fit trên mẫu bootstrap.
        Lưu self.trees_.
        Tính self.oob_score_: với mỗi mẫu i, cộng dồn predict_proba của các cây mà i là OOB,
        accuracy chỉ trên các mẫu có ít nhất một cây OOB.
        Lưu ý: cây huấn luyện trên bootstrap có thể thiếu lớp → dùng tree.classes_ để đặt
        xác suất vào đúng cột.
    predict_proba(X): trung bình predict_proba các cây (n, K).
    predict(X): argmax.
    fit phải trả về self (test gọi nối chuỗi, ví dụ RandomForestClassifier(...).fit(X, y).predict(X)).
    """

    def __init__(self, n_estimators=100, max_features="sqrt", max_depth=None, seed=0):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.seed = seed

    def fit(self, X, y):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError


class AdaBoostClassifier:
    """Bài 3. AdaBoost rời rạc, nhãn y ∈ {−1, +1}.

    Mỗi vòng: stump = DecisionTreeClassifier(max_depth=1), fit với sample_weight=w.
    ε = Σ w·1[sai] (w đã chuẩn hoá), kẹp ε vào [1e-10, 1 − 1e-10].
    α = 0.5·ln((1−ε)/ε); w ← w·exp(−α·y·h(x)); chuẩn hoá.
    Lưu self.stumps_, self.alphas_.
    decision_function(X) = Σ α_t h_t(x);  predict(X) = sign (0 → +1).
    fit phải trả về self (test gọi nối chuỗi, ví dụ AdaBoostClassifier(...).fit(X, y).predict(X)).
    """

    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators

    def fit(self, X, y):
        raise NotImplementedError

    def decision_function(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError


class GradientBoostingRegressor:
    """Bài 4. Gradient boosting với MSE.

    F0 = mean(y) (lưu self.init_). Mỗi vòng: r = y − F; cây = DecisionTreeRegressor(max_depth)
    fit (X, r); F += lr · cây.predict(X). Lưu self.trees_.
    Lưu self.train_loss_ (list MSE trên train sau mỗi vòng).
    predict(X) = init_ + lr · Σ cây.predict(X).
    fit phải trả về self (test gọi nối chuỗi, ví dụ GradientBoostingRegressor(...).fit(X, y).predict(X)).
    """

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
