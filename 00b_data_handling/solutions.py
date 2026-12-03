"""Module 00b — Bài giải mẫu."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def summarize_columns(df):
    n_missing = df.isna().sum()
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "n_missing": n_missing.astype(int),
            "pct_missing": n_missing / len(df),  # tỉ lệ trong [0, 1], không phải %
            "n_unique": df.nunique(),  # mặc định dropna=True: NaN không tính là một giá trị
        },
        index=df.columns,
    )


def split_columns(df):
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in num_cols]
    return num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols):
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, list(num_cols)),
        ("cat", cat_pipe, list(cat_cols)),
    ])


def _take(a, idx):
    """Lấy hàng theo vị trí, giữ nguyên kiểu (DataFrame/Series dùng .iloc)."""
    return a.iloc[idx] if hasattr(a, "iloc") else np.asarray(a)[idx]


def stratified_split(X, y, test_size=0.2, seed=0):
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y)
    test_parts = []
    for c in np.unique(y_arr):
        idx_c = np.flatnonzero(y_arr == c)
        idx_c = rng.permutation(idx_c)  # xáo trong từng lớp
        n_test_c = int(round(len(idx_c) * test_size))
        test_parts.append(idx_c[:n_test_c])
    test_idx = rng.permutation(np.concatenate(test_parts))
    is_test = np.zeros(len(y_arr), dtype=bool)
    is_test[test_idx] = True
    train_idx = rng.permutation(np.flatnonzero(~is_test))
    return _take(X, train_idx), _take(X, test_idx), _take(y, train_idx), _take(y, test_idx)


def make_pipeline_and_score(model, X_tr, y_tr, X_te, y_te, num_cols, cat_cols):
    pipe = Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols)),
        ("model", model),
    ])
    pipe.fit(X_tr, y_tr)  # preprocessor chỉ thấy X_tr → không leakage
    y_pred = pipe.predict(X_te)  # test chỉ transform bằng thống kê của train
    return float(np.mean(y_pred == np.asarray(y_te)))
