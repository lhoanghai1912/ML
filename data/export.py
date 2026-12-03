"""Xuất bốn bộ dữ liệu có sẵn trong scikit-learn ra CSV cho bản R.

Cách chạy (từ thư mục nào cũng được, cần scikit-learn như requirements.txt):
    python data/export.py

Ghi đè data/iris.csv, data/wine.csv, data/breast_cancer.csv, data/digits.csv.
Mỗi file: một hàng tên cột, các cột đặc trưng theo đúng thứ tự của scikit-learn,
cột cuối là `target` (nhãn gốc 0..K-1, không cộng 1). Xem data/README.md.

Số thực được ghi bằng repr() của Python: chuỗi ngắn nhất đọc lại đúng từng bit;
số nguyên (kể cả 3.0 kiểu float) ghi không có phần thập phân ("3").
Sau khi ghi, script đọc lại từng file và so từng giá trị với mảng của scikit-learn.
"""
import csv
import pathlib
import re

import numpy as np
from sklearn import datasets

OUT_DIR = pathlib.Path(__file__).resolve().parent

LOADERS = {
    "iris": datasets.load_iris,
    "wine": datasets.load_wine,
    "breast_cancer": datasets.load_breast_cancer,
    "digits": datasets.load_digits,
}


def column_name(name):
    """Tên cột dễ dùng trong R: chữ thường, ký tự khác chữ/số thành "_".

    Ví dụ: "sepal length (cm)" -> "sepal_length_cm", "mean radius" -> "mean_radius",
    "od280/od315_of_diluted_wines" -> "od280_od315_of_diluted_wines".
    """
    return re.sub(r"[^0-9a-z]+", "_", str(name).lower()).strip("_")


def fmt(v):
    v = float(v)
    if not np.isfinite(v):
        raise ValueError(f"giá trị không hữu hạn: {v}")
    return str(int(v)) if v.is_integer() else repr(v)


def export(name, loader):
    bunch = loader()
    X = np.asarray(bunch.data, dtype=np.float64)
    y = np.asarray(bunch.target)
    cols = [column_name(c) for c in bunch.feature_names]
    if len(set(cols)) != len(cols) or "target" in cols:
        raise ValueError(f"{name}: tên cột trùng sau khi đổi: {cols}")
    if not np.array_equal(np.unique(y), np.arange(len(np.unique(y)))):
        raise ValueError(f"{name}: nhãn không phải 0..K-1")

    path = OUT_DIR / f"{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols + ["target"])
        for row, label in zip(X, y):
            w.writerow([fmt(v) for v in row] + [str(int(label))])

    # Đọc lại và so từng bit.
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == cols + ["target"]
    back = np.array([[float(v) for v in r] for r in rows[1:]])
    assert back.shape == (X.shape[0], X.shape[1] + 1)
    assert np.array_equal(back[:, :-1], X), f"{name}: đặc trưng đọc lại không khớp"
    assert np.array_equal(back[:, -1].astype(int), y), f"{name}: nhãn đọc lại không khớp"
    print(f"{path.name}: {X.shape[0]} hàng, {X.shape[1]} đặc trưng, nhãn {sorted(set(y.tolist()))}")


def main():
    for name, loader in LOADERS.items():
        export(name, loader)


if __name__ == "__main__":
    main()
