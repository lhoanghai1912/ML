import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

NUM = ["age", "income", "n_items"]
CAT = ["city", "plan"]


def _make_data(n=400, seed=0):
    """Dữ liệu khách hàng tổng hợp: cột số có NaN, cột phân loại có NaN, nhãn lệch lớp (~30% dương)."""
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
    city[rng.random(n) < 0.08] = np.nan  # read_csv cũng đọc ô trống thành NaN
    X = pd.DataFrame({"age": age, "city": city, "income": income, "plan": plan, "n_items": n_items})
    return X, y


def _train_test(seed=0):
    """Chia cố định 300/100; thêm giá trị 'Hue' chỉ có ở test và một hàng test thiếu hết cột số."""
    X, y = _make_data(seed=seed)
    X_tr, X_te = X.iloc[:300].copy(), X.iloc[300:].copy()
    y_tr, y_te = y[:300], y[300:]
    X_te.iloc[:5, X_te.columns.get_loc("city")] = "Hue"
    X_te.iloc[5, [X_te.columns.get_loc(c) for c in ["age", "income"]]] = np.nan
    return X_tr, X_te, y_tr, y_te


def _reference_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUM),
        ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                          ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT),
    ])


def _dense(Z):
    return Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z, dtype=float)


def test_summarize_columns(m):
    df = pd.DataFrame({
        "a": [1.0, np.nan, 3.0, 3.0, np.nan],
        "b": ["x", None, "y", "x", "x"],
        "c": [1, 2, 3, 4, 5],
        "d": pd.Categorical(["u", "v", np.nan, "u", "u"]),
    })
    before = df.copy()
    out = m.summarize_columns(df)
    assert isinstance(out, pd.DataFrame), "phải trả về pd.DataFrame"
    assert list(out.index) == ["a", "b", "c", "d"], "index phải là tên cột, giữ thứ tự"
    for col in ["dtype", "n_missing", "pct_missing", "n_unique"]:
        assert col in out.columns, f"thiếu cột {col!r}"
    # cột chữ là "object" ở pandas 2, "str" ở pandas 3 → so với dtype của chính dữ liệu đầu vào
    assert [str(v) for v in out["dtype"]] == [str(t) for t in before.dtypes], "dtype sai"
    assert np.array_equal(out["n_missing"].to_numpy(dtype=float), [2, 1, 0, 1]), "n_missing sai"
    assert np.allclose(out["pct_missing"].to_numpy(dtype=float), [0.4, 0.2, 0.0, 0.2]), \
        "pct_missing phải là tỉ lệ trong [0, 1] (không nhân 100)"
    assert np.array_equal(out["n_unique"].to_numpy(dtype=float), [2, 2, 5, 2]), \
        "n_unique phải như df.nunique(): không đếm NaN"
    pd.testing.assert_frame_equal(df, before)


def test_summarize_columns_matches_pandas(m):
    X, _ = _make_data()
    out = m.summarize_columns(X)
    assert list(out.index) == list(X.columns)
    assert np.array_equal(out["n_missing"].to_numpy(dtype=float), X.isna().sum().to_numpy(dtype=float))
    assert np.allclose(out["pct_missing"].to_numpy(dtype=float), X.isna().mean().to_numpy())
    assert np.array_equal(out["n_unique"].to_numpy(dtype=float), X.nunique().to_numpy(dtype=float))


def test_split_columns(m):
    df = pd.DataFrame({
        "city": ["HN", "DN"],
        "age": [30.5, np.nan],
        "plan": pd.Categorical(["basic", "pro"]),
        "n_items": np.array([1, 2], dtype=np.int64),
        "code": ["007", "042"],  # chuỗi chữ số vẫn là phân loại
        "income": np.array([1.0, 2.0], dtype=np.float32),
        "is_vip": [True, False],  # bool: pd.api.types.is_numeric_dtype(bool) là True → tính là cột số
    })
    num_cols, cat_cols = m.split_columns(df)
    assert list(num_cols) == ["age", "n_items", "income", "is_vip"], \
        f"cột số sai hoặc sai thứ tự (cột bool tính là số theo is_numeric_dtype): {list(num_cols)}"
    assert list(cat_cols) == ["city", "plan", "code"], f"cột phân loại sai hoặc sai thứ tự: {list(cat_cols)}"


def test_build_preprocessor_unfitted(m):
    ct = m.build_preprocessor(NUM, CAT)
    assert isinstance(ct, ColumnTransformer), "phải trả về ColumnTransformer"
    try:
        check_is_fitted(ct)
    except NotFittedError:
        return
    raise AssertionError("build_preprocessor chỉ tạo, không được fit")


def test_build_preprocessor_matches_sklearn(m):
    X_tr, X_te, _, _ = _train_test()
    ref = _reference_preprocessor().fit(X_tr)
    ct = m.build_preprocessor(NUM, CAT)
    ct.fit(X_tr)
    Z_tr, Z_te = ct.transform(X_tr), ct.transform(X_te)  # 'Hue' chưa gặp: không được báo lỗi
    assert not hasattr(Z_te, "toarray"), "đầu ra phải dense (sparse_output=False)"
    Z_tr, Z_te = _dense(Z_tr), _dense(Z_te)
    R_tr, R_te = ref.transform(X_tr), ref.transform(X_te)
    assert R_tr.shape == (len(X_tr), 8)
    assert Z_tr.shape == R_tr.shape, f"shape {Z_tr.shape}, mong đợi {R_tr.shape} (3 số + 3 city + 2 plan; NaN đã impute)"
    assert np.all(np.isfinite(Z_te)), "còn NaN: thiếu impute"
    assert np.allclose(Z_tr, R_tr), "train biến đổi khác sklearn (median → scale; most_frequent → one-hot)"
    assert np.allclose(Z_te, R_te), "test biến đổi khác sklearn"
    k = len(NUM)
    assert np.allclose(Z_te[:5, k:k + 3], 0), "giá trị chưa gặp ('Hue') phải ra toàn 0 trong khối one-hot city"


def test_build_preprocessor_output_is_dense(m):
    # 6 giá trị → mật độ one-hot = 1/6 < sparse_threshold (0.3) của ColumnTransformer:
    # quên sparse_output=False (hoặc sparse_threshold>0 với encoder thưa) sẽ ra ma trận thưa.
    # (Dữ liệu 5 cột của bài trên đủ dày nên ColumnTransformer tự chuyển thành dense, không bắt được lỗi này.)
    levels = list("abcdef")
    X = pd.DataFrame({"c": levels * 2 + ["a", "b"]})
    ct = m.build_preprocessor([], ["c"]).fit(X)  # không có cột số: nhánh số phải bị bỏ qua, không lỗi
    Z = ct.transform(X)
    assert not hasattr(Z, "toarray"), "đầu ra phải dense (OneHotEncoder(sparse_output=False)), đang là ma trận thưa"
    expected = (X["c"].to_numpy()[:, None] == np.array(levels)[None, :]).astype(float)
    assert np.asarray(Z).shape == expected.shape and np.allclose(Z, expected), "one-hot sai (thứ tự cột = thứ tự sắp xếp)"


def test_preprocessor_uses_train_statistics(m):
    X_tr, X_te, _, _ = _train_test()
    ct = m.build_preprocessor(NUM, CAT).fit(X_tr)
    Z_tr, Z_te = _dense(ct.transform(X_tr)), _dense(ct.transform(X_te))
    k = len(NUM)
    assert np.allclose(Z_tr[:, :k].mean(axis=0), 0, atol=1e-9), "cột số của train phải có mean 0"
    assert np.allclose(Z_tr[:, :k].std(axis=0), 1, atol=1e-9), "cột số của train phải có std 1"
    for j, c in enumerate(NUM):
        med = X_tr[c].median()
        filled = X_tr[c].fillna(med).to_numpy(dtype=float)
        expected = (X_te[c].fillna(med).to_numpy(dtype=float) - filled.mean()) / filled.std()
        assert np.allclose(Z_te[:, j], expected), f"cột {c}: test phải dùng median/mean/std của TRAIN"


def test_stratified_split_proportions(m):
    for counts in [(50, 30, 20), (7, 13, 5), (120, 15)]:
        y = np.repeat(np.arange(len(counts)), counts)
        X = np.column_stack([np.arange(len(y)), np.arange(len(y)) * 10])
        X_tr, X_te, y_tr, y_te = m.stratified_split(X, y, test_size=0.2, seed=0)
        assert len(X_tr) == len(y_tr) and len(X_te) == len(y_te)
        ids = np.concatenate([X_tr[:, 0], X_te[:, 0]])
        assert sorted(ids.tolist()) == list(range(len(y))), "mất hoặc trùng mẫu"
        assert np.array_equal(y[X_tr[:, 0]], y_tr) and np.array_equal(y[X_te[:, 0]], y_te), "X và y bị lệch nhau"
        test_counts = np.bincount(y_te, minlength=len(counts))
        assert np.all(np.abs(test_counts - 0.2 * np.array(counts)) < 1), \
            f"tỉ lệ lớp ở test {test_counts.tolist()} không giữ được {counts} × 0.2"


def test_stratified_split_pandas(m):
    X, y = _make_data(n=200, seed=3)
    X.index = np.arange(1000, 1200)  # index không bắt đầu từ 0: phải lấy theo vị trí
    y = pd.Series(y, index=X.index, name="target")
    X_tr, X_te, y_tr, y_te = m.stratified_split(X, y, test_size=0.25, seed=1)
    assert isinstance(X_tr, pd.DataFrame) and isinstance(X_te, pd.DataFrame), "X là DataFrame thì giữ DataFrame"
    assert isinstance(y_tr, pd.Series) and isinstance(y_te, pd.Series), "y là Series thì giữ Series"
    assert list(X_tr.columns) == list(X.columns)
    assert X_tr.index.equals(y_tr.index) and X_te.index.equals(y_te.index), "X và y bị lệch nhau"
    assert sorted(X_tr.index.tolist() + X_te.index.tolist()) == X.index.tolist(), "mất hoặc trùng mẫu"
    for c in [0, 1]:
        n_c = int((y == c).sum())
        assert abs(int((y_te == c).sum()) - 0.25 * n_c) < 1, f"lớp {c} không giữ tỉ lệ ở test"


def test_stratified_split_seed_and_shuffle(m):
    y = np.repeat([0, 1], [80, 20])
    X = np.arange(100).reshape(-1, 1)

    def test_ids(seed):
        return set(m.stratified_split(X, y, test_size=0.2, seed=seed)[1][:, 0].tolist())

    assert test_ids(0) == test_ids(0), "cùng seed phải cho cùng kết quả"
    assert test_ids(0) != test_ids(1), "seed khác phải cho cách chia khác"
    head_per_class = set(range(16)) | set(range(80, 84))
    assert test_ids(0) != head_per_class, "phải xáo trộn trong từng lớp, không lấy mẫu đầu"


def test_make_pipeline_and_score_matches_sklearn(m):
    X_tr, X_te, y_tr, y_te = _train_test()
    acc = m.make_pipeline_and_score(LogisticRegression(max_iter=1000), X_tr, y_tr, X_te, y_te, NUM, CAT)
    ref = Pipeline([("prep", _reference_preprocessor()), ("model", LogisticRegression(max_iter=1000))])
    ref.fit(X_tr, y_tr)
    expected = float(np.mean(ref.predict(X_te) == y_te))
    assert isinstance(acc, float), "phải trả về float"
    assert abs(acc - expected) < 1e-12, f"accuracy {acc}, mong đợi {expected}"
    train_acc = float(np.mean(ref.predict(X_tr) == y_tr))
    assert abs(expected - train_acc) > 1e-9, "dữ liệu kiểm thử chưa phân biệt được accuracy train và test"


def test_make_pipeline_score_is_on_test_not_train(m):
    # Cây không giới hạn độ sâu nhớ thuộc lòng train (acc train = 1.0), còn acc test thấp hơn nhiều (~0.32):
    # cài trả accuracy trên train (hoặc trộn train/test) sẽ lệch rõ rệt, khác với LogisticRegression (chênh ~0.003).
    X_tr, X_te, y_tr, y_te = _train_test()
    acc = m.make_pipeline_and_score(DecisionTreeClassifier(random_state=0), X_tr, y_tr, X_te, y_te, NUM, CAT)
    ref = Pipeline([("prep", _reference_preprocessor()), ("model", DecisionTreeClassifier(random_state=0))])
    ref.fit(X_tr, y_tr)
    expected = float(np.mean(ref.predict(X_te) == y_te))
    train_acc = float(np.mean(ref.predict(X_tr) == y_tr))
    assert train_acc - expected > 0.2, "dữ liệu kiểm thử chưa phân biệt được accuracy train và test"
    assert abs(acc - expected) < 1e-12, \
        f"accuracy {acc}, mong đợi {expected} (accuracy trên train của cây này là {train_acc}: tính nhầm trên train?)"


def test_make_pipeline_no_leakage(m):
    class Spy(BaseEstimator, ClassifierMixin):
        """Ghi lại đúng ma trận mà model nhận được; luôn đoán lớp 0."""
        log = []

        def fit(self, X, y):
            type(self).log.append(("fit", np.array(X, dtype=float), np.asarray(y).copy()))
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            type(self).log.append(("predict", np.array(X, dtype=float)))
            return np.zeros(len(X), dtype=int)

    X_tr, X_te, y_tr, y_te = _train_test()
    acc = m.make_pipeline_and_score(Spy(), X_tr, y_tr, X_te, y_te, NUM, CAT)
    fits = [e for e in Spy.log if e[0] == "fit"]
    preds = [e for e in Spy.log if e[0] == "predict"]
    assert len(fits) == 1, f"model phải fit đúng 1 lần, thấy {len(fits)}"
    _, Z_fit, y_fit = fits[0]
    assert len(Z_fit) == len(X_tr) and np.array_equal(y_fit, y_tr), "model chỉ được fit trên train"
    ref = _reference_preprocessor().fit(X_tr)
    R_tr, R_te = ref.transform(X_tr), ref.transform(X_te)
    k = len(NUM)
    assert np.allclose(Z_fit[:, :k], R_tr[:, :k]), \
        "cột số model nhận lúc fit khác bản fit trên train (leakage: preprocessor đã thấy X_te?)"
    assert Z_fit.shape == R_tr.shape and np.allclose(Z_fit, R_tr), \
        "model phải nhận X_tr đã qua preprocessor fit CHỈ trên train (giá trị chỉ có ở test không được thành cột)"
    assert any(Z.shape == R_te.shape and np.allclose(Z, R_te) for _, Z in preds), \
        "X_te phải được transform bằng thống kê của TRAIN (leakage: fit preprocessor trên test hoặc train + test)"
    assert abs(acc - float(np.mean(y_te == 0))) < 1e-12, "accuracy phải tính trên (X_te, y_te)"
