"""Tạo data/ref/02_*.csv cho test R của module 02 (logistic regression và metric phân loại).

Chạy (từ thư mục nào cũng được): PYTHONDONTWRITEBYTECODE=1 python data/ref/make_02.py
Đã tạo bằng scikit-learn 1.9.1.

Chép đúng cách sinh dữ liệu của 02_logistic_regression/test.py (không import code trong repo).
Dữ liệu gốc breast cancer nằm ở data/breast_cancer.csv; ở đây chỉ lưu chỉ số chia (đã cộng 1),
mean/scale của StandardScaler và giá trị tham chiếu của scikit-learn.
Nếu sửa cách sinh dữ liệu trong test.py thì phải sửa và chạy lại script này.
"""
import pathlib

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

OUT = pathlib.Path(__file__).resolve().parent


def save(name, columns):
    pd.DataFrame(columns).to_csv(OUT / name, index=False)


def breast_cancer_split():
    """test_logistic_breast_cancer: split stratify, random_state=0 và StandardScaler fit trên train."""
    X, y = load_breast_cancer(return_X_y=True)
    idx = np.arange(len(y))
    Xtr, _, _, _, itr, ite = train_test_split(X, y, idx, test_size=0.25, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xtr)                  # scale_ là độ lệch chuẩn chia n (ddof = 0)
    save("02_bc_train.csv", {"train_idx": itr + 1})
    save("02_bc_test.csv", {"test_idx": ite + 1})
    save("02_bc_scaler.csv", {"mean": sc.mean_, "scale": sc.scale_})


def l2_reference():
    """test_l2_matches_sklearn: dữ liệu và hệ số của sklearn với C = 1/(n·l2)."""
    rng = np.random.default_rng(4)
    n, l2 = 200, 0.1
    X = rng.normal(size=(n, 3))
    y = (X @ np.array([1.5, -1.0, 0.5]) + 0.7 + rng.logistic(size=n) > 0).astype(int)
    ref = LogisticRegression(C=1 / (n * l2), tol=1e-12, max_iter=10000).fit(X, y)
    save("02_l2_data.csv", {"x1": X[:, 0], "x2": X[:, 1], "x3": X[:, 2], "y": y})
    save("02_l2_sklearn.csv", {"l2": [l2], "coef1": [ref.coef_[0, 0]], "coef2": [ref.coef_[0, 1]],
                               "coef3": [ref.coef_[0, 2]], "intercept": [ref.intercept_[0]]})


def roc_reference():
    """test_roc_auc: 300 mẫu, điểm làm tròn một chữ số nên có nhiều điểm bằng nhau."""
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.random(300) + 0.3 * y, 1)
    save("02_roc_data.csv", {"y": y, "score": s})
    save("02_roc_sklearn.csv", {"roc_auc": [roc_auc_score(y, s)]})


def pr_reference():
    """test_pr_auc: 5 lần thử ngẫu nhiên (trial0..trial4) và ca điểm trùng (ties)."""
    cases = {}
    rng = np.random.default_rng(5)
    for trial in range(5):
        y = (rng.random(200) < 0.2).astype(int)
        s = rng.random(200) + 0.4 * y
        if trial % 2:
            s = np.round(s, 1)
        cases[f"trial{trial}"] = (y, s)
    cases["ties"] = (np.array([1, 1, 0, 0, 0]), np.array([0.5, 0.5, 0.5, 0.2, 0.9]))

    data = pd.concat([pd.DataFrame({"case": name, "y": y, "score": s}) for name, (y, s) in cases.items()],
                     ignore_index=True)
    data.to_csv(OUT / "02_pr_data.csv", index=False)
    save("02_pr_sklearn.csv", {"case": list(cases),
                               "average_precision": [average_precision_score(y, s) for y, s in cases.values()]})


def main():
    breast_cancer_split()
    l2_reference()
    roc_reference()
    pr_reference()


if __name__ == "__main__":
    main()
