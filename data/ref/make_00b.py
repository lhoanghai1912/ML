"""Tạo data/ref/00b_*.csv cho test R của module 00b (xử lý dữ liệu bảng).

Chạy (từ thư mục nào cũng được): PYTHONDONTWRITEBYTECODE=1 python data/ref/make_00b.py
Đã tạo bằng scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.5.

File tạo ra:
- 00b_customers.csv: 400 khách hàng tổng hợp, sinh y hệt _make_data(n=400, seed=0) trong
  00b_data_handling/test.py (cột age, city, income, plan, n_items, target). Ô thiếu ghi thành ô trống.
  Test R tự chia hàng 1..300 làm train, 301..400 làm test, rồi sửa như _train_test():
  5 hàng test đầu có city = "Hue", hàng test thứ 6 thiếu age và income.
- 00b_summary.csv: kết quả pandas trên 400 khách đó (column, n_missing, pct_missing, n_unique),
  tức X.isna().sum(), X.isna().mean(), X.nunique().
- 00b_sk_train.csv, 00b_sk_test.csv: đầu ra của ColumnTransformer tham chiếu (median + StandardScaler
  cho age, income, n_items; most_frequent + OneHotEncoder(handle_unknown="ignore") cho city, plan)
  fit trên 300 hàng train, transform train (300 x 8) và test (100 x 8).
"""
import pathlib

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OUT = pathlib.Path(__file__).resolve().parent
NUM = ["age", "income", "n_items"]
CAT = ["city", "plan"]


def make_data(n=400, seed=0):
    """Chép nguyên văn _make_data của 00b_data_handling/test.py (không import code trong repo)."""
    rng = np.random.default_rng(seed)
    age = rng.normal(40, 12, n)
    income = rng.lognormal(3, 0.6, n)
    n_items = rng.integers(0, 10, n)
    city = rng.choice(["HN", "HCM", "DN"], size=n, p=[0.5, 0.3, 0.2]).astype(object)
    plan = rng.choice(["basic", "pro"], size=n, p=[0.7, 0.3]).astype(object)
    logit = 0.1 * (age - 40) + 1.2 * (city == "HN") - 1.0 * (plan == "pro") + 0.15 * n_items - 2.2
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    age[rng.random(n) < 0.1] = np.nan
    income[rng.random(n) < 0.05] = np.nan
    city[rng.random(n) < 0.08] = np.nan
    X = pd.DataFrame({"age": age, "city": city, "income": income, "plan": plan, "n_items": n_items})
    return X, y


def train_test(X, y):
    """Như _train_test của test.py."""
    X_tr, X_te = X.iloc[:300].copy(), X.iloc[300:].copy()
    X_te.iloc[:5, X_te.columns.get_loc("city")] = "Hue"
    X_te.iloc[5, [X_te.columns.get_loc(c) for c in ["age", "income"]]] = np.nan
    return X_tr, X_te


def reference_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUM),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT),
    ])


def main():
    X, y = make_data()
    X.assign(target=y).to_csv(OUT / "00b_customers.csv", index=False)

    pd.DataFrame({
        "column": X.columns,
        "n_missing": X.isna().sum().to_numpy(),
        "pct_missing": X.isna().mean().to_numpy(),
        "n_unique": X.nunique().to_numpy(),
    }).to_csv(OUT / "00b_summary.csv", index=False)

    X_tr, X_te = train_test(X, y)
    ref = reference_preprocessor().fit(X_tr)
    names = [n.replace("num__", "").replace("cat__", "") for n in ref.get_feature_names_out()]
    pd.DataFrame(ref.transform(X_tr), columns=names).to_csv(OUT / "00b_sk_train.csv", index=False)
    pd.DataFrame(ref.transform(X_te), columns=names).to_csv(OUT / "00b_sk_test.csv", index=False)


if __name__ == "__main__":
    main()
