"""Tạo data/ref/01_*.csv cho test R của module 01 (linear regression).

Bản R không sinh lại được số ngẫu nhiên của NumPy, nên dữ liệu sinh trong
01_linear_regression/test.py được xuất ra đây để test.R dùng đúng cùng dữ liệu:

- 01_linreg_data.csv: dữ liệu của _data(seed=0) (200 hàng, cột x1, x2, x3, y).
- 01_ridge_sklearn.csv: sklearn Ridge(alpha) fit trên 01_linreg_data.csv
  (cột alpha, intercept, coef1, coef2, coef3), với alpha = 0.5, 5, 50.
- 01_poly_data.csv: dữ liệu của _poly_data() (32 hàng, cột x, y).

Chạy (từ thư mục nào cũng được): PYTHONDONTWRITEBYTECODE=1 python data/ref/make_01.py
Đã tạo bằng scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.2.
"""
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

OUT = pathlib.Path(__file__).resolve().parent


def linreg_data(seed=0, n=200, d=3):
    # Chép nguyên _data() trong 01_linear_regression/test.py (không import code trong repo).
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w_true = np.array([2.0, -1.0, 0.5])[:d]
    y = 4.0 + X @ w_true + rng.normal(scale=0.1, size=n)
    return X, y


def poly_data():
    # Chép nguyên _poly_data() trong 01_linear_regression/test.py.
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, 32)
    y = 2 * x - 4 * x ** 3 + rng.normal(scale=0.2, size=32)
    return x, y


def main():
    X, y = linreg_data()
    pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "x3": X[:, 2], "y": y}).to_csv(
        OUT / "01_linreg_data.csv", index=False)

    rows = []
    for alpha in (0.5, 5.0, 50.0):
        sk = Ridge(alpha=alpha).fit(X, y)
        rows.append({"alpha": alpha, "intercept": sk.intercept_,
                     "coef1": sk.coef_[0], "coef2": sk.coef_[1], "coef3": sk.coef_[2]})
    pd.DataFrame(rows).to_csv(OUT / "01_ridge_sklearn.csv", index=False)

    x, y = poly_data()
    pd.DataFrame({"x": x, "y": y}).to_csv(OUT / "01_poly_data.csv", index=False)


if __name__ == "__main__":
    main()
