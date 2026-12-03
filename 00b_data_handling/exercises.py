"""Module 00b — Xử lý dữ liệu bảng. Điền code vào các chỗ `raise NotImplementedError`.

Chấm bài: python run.py 00b
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def summarize_columns(df):
    """Bài 1. Tóm tắt từng cột của DataFrame.

    Trả về DataFrame có index = tên cột của df (giữ thứ tự) và 4 cột:
      - "dtype": kiểu của cột (ví dụ str(df[c].dtype) → "float64", "object")
      - "n_missing": số giá trị thiếu (NaN/None)
      - "pct_missing": TỈ LỆ thiếu trong [0, 1] (không nhân 100)
      - "n_unique": số giá trị khác nhau, không tính NaN (đúng như df.nunique())
    """
    raise NotImplementedError


def split_columns(df):
    """Bài 2. Tách tên cột thành (num_cols, cat_cols), mỗi phần là list.

    Cột số: pd.api.types.is_numeric_dtype(df[c]) là True; còn lại là phân loại.
    Quy ước: cột bool cũng là cột SỐ (is_numeric_dtype(bool) là True). Lưu ý
    df.select_dtypes("number") KHÔNG gồm bool; nếu dùng nó thì thêm include="bool".
    Giữ thứ tự cột như trong df.
    """
    raise NotImplementedError


def build_preprocessor(num_cols, cat_cols):
    """Bài 3. Tạo ColumnTransformer CHƯA fit.

    - Cột số: SimpleImputer(strategy="median") rồi StandardScaler().
    - Cột phân loại: SimpleImputer(strategy="most_frequent") rồi
      OneHotEncoder(handle_unknown="ignore", sparse_output=False).
    Thứ tự đầu ra: các cột số trước, rồi các cột one-hot.
    Gợi ý: mỗi nhánh là một Pipeline; ColumnTransformer([("num", ..., num_cols), ("cat", ..., cat_cols)]).
    """
    raise NotImplementedError


def stratified_split(X, y, test_size=0.2, seed=0):
    """Bài 4. Chia train/test giữ tỉ lệ lớp, tự cài bằng NumPy (không gọi sklearn).

    rng = np.random.default_rng(seed). Với mỗi lớp c: lấy chỉ số các mẫu lớp c,
    xáo trộn bằng rng, đưa int(round(n_c * test_size)) mẫu đầu vào test.
    X có thể là DataFrame hoặc ndarray, y là Series hoặc ndarray:
    lấy hàng theo vị trí (.iloc với pandas) và giữ nguyên kiểu đầu vào.
    Trả về (X_tr, X_te, y_tr, y_te).
    """
    raise NotImplementedError


def make_pipeline_and_score(model, X_tr, y_tr, X_te, y_te, num_cols, cat_cols):
    """Bài 5. Ghép build_preprocessor(...) và model thành một Pipeline, trả về accuracy trên test.

    Preprocessor CHỈ được fit trên X_tr (fit pipeline trên train, rồi predict trên X_te).
    Không fit gì trên X_te hay trên dữ liệu gộp train + test.
    Trả về float = tỉ lệ dự đoán đúng trên (X_te, y_te).
    """
    raise NotImplementedError
