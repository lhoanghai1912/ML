import numpy as np


def _split(X, y, seed=0, frac=0.75):
    idx = np.random.default_rng(seed).permutation(len(X))
    k = int(frac * len(X))
    return X[idx[:k]], X[idx[k:]], y[idx[:k]], y[idx[k:]]


def test_bootstrap(m):
    rng = np.random.default_rng(0)
    idx, oob = m.bootstrap_sample(10000, rng)
    assert len(idx) == 10000
    assert np.array_equal(oob, ~np.isin(np.arange(10000), idx))
    assert abs(oob.mean() - 0.368) < 0.02, "OOB ≈ 36.8%"


def test_random_forest(m):
    from sklearn.datasets import load_breast_cancer
    from sklearn.tree import DecisionTreeClassifier
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = _split(X, y)
    rf = m.RandomForestClassifier(n_estimators=60, seed=0).fit(Xtr, ytr)
    rf_acc = np.mean(rf.predict(Xte) == yte)
    tree_acc = np.mean(DecisionTreeClassifier(random_state=0).fit(Xtr, ytr).predict(Xte) == yte)
    assert rf_acc > 0.93, f"RF acc {rf_acc:.3f}"
    assert rf_acc >= tree_acc, "RF phải tốt hơn (hoặc bằng) một cây đơn"
    assert 0.9 < rf.oob_score_ <= 1.0, f"oob_score_ {rf.oob_score_:.3f} bất thường"
    assert np.allclose(rf.predict_proba(Xte).sum(1), 1)


def test_random_forest_multiclass(m):
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = _split(X, y, seed=0)
    rf = m.RandomForestClassifier(n_estimators=30, seed=0).fit(Xtr, ytr)
    assert rf.predict_proba(Xte).shape == (len(Xte), 3)
    assert np.mean(rf.predict(Xte) == yte) > 0.9


def test_adaboost(m):
    from sklearn.datasets import make_classification
    X, y01 = make_classification(n_samples=600, n_features=10, n_informative=5, random_state=0)
    y = 2 * y01 - 1
    Xtr, Xte, ytr, yte = _split(X, y)
    ada = m.AdaBoostClassifier(n_estimators=1).fit(Xtr, ytr)
    acc1 = np.mean(ada.predict(Xte) == yte)
    ada = m.AdaBoostClassifier(n_estimators=100).fit(Xtr, ytr)
    acc100 = np.mean(ada.predict(Xte) == yte)
    assert set(np.unique(ada.predict(Xte))) <= {-1, 1}
    assert acc100 > acc1 + 0.03, f"boosting không cải thiện: {acc1:.3f} → {acc100:.3f}"
    assert acc100 > 0.85
    assert len(ada.alphas_) == 100 and all(a > 0 for a in ada.alphas_[:5])


def test_gradient_boosting(m):
    from sklearn.datasets import make_friedman1
    from sklearn.ensemble import GradientBoostingRegressor
    X, y = make_friedman1(n_samples=800, noise=0.5, random_state=0)
    Xtr, Xte, ytr, yte = _split(X, y)
    gb = m.GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, max_depth=3).fit(Xtr, ytr)
    assert np.isclose(gb.init_, ytr.mean())
    assert all(a >= b - 1e-12 for a, b in zip(gb.train_loss_, gb.train_loss_[1:])), "train loss phải giảm dần"
    mse = np.mean((gb.predict(Xte) - yte) ** 2)
    sk = GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, max_depth=3, random_state=0).fit(Xtr, ytr)
    sk_mse = np.mean((sk.predict(Xte) - yte) ** 2)
    assert mse < 1.15 * sk_mse, f"MSE {mse:.3f} vs sklearn {sk_mse:.3f}"


def test_random_forest_oob_noise(m):
    # nhãn ngẫu nhiên: OOB đúng ≈ 0.5; nếu cây học cả mẫu OOB (quên bootstrap) → OOB ≈ 1
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    y = rng.integers(0, 2, 200)
    rf = m.RandomForestClassifier(n_estimators=40, seed=0).fit(X, y)
    assert rf.oob_score_ < 0.7, f"oob_score_ {rf.oob_score_:.3f} trên nhãn nhiễu phải ≈ 0.5 (cây có fit trên bootstrap?)"


def test_random_forest_trees_differ(m):
    from sklearn.datasets import load_breast_cancer
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, _ = _split(X, y)
    # max_features=None, cây nông: không bootstrap thì mọi cây trùng nhau (gốc, dự đoán)
    rf = m.RandomForestClassifier(n_estimators=10, max_features=None, max_depth=2, seed=0).fit(Xtr, ytr)
    roots = {(t.tree_.feature[0], t.tree_.threshold[0]) for t in rf.trees_}
    preds = {tuple(t.predict(Xte)) for t in rf.trees_}
    assert len(roots) > 1 and len(preds) > 1, "max_features=None mà mọi cây y hệt nhau → thiếu bootstrap"
    # max_features='sqrt': đặc trưng ở gốc phải đa dạng (không phải lúc nào cũng là đặc trưng mạnh nhất)
    rng = np.random.default_rng(0)
    Xs = rng.normal(size=(300, 9))
    ys = (Xs[:, 0] + 0.1 * rng.normal(size=300) > 0).astype(int)  # đặc trưng 0 áp đảo
    rf = m.RandomForestClassifier(n_estimators=30, seed=0).fit(Xs, ys)
    roots = [t.tree_.feature[0] for t in rf.trees_]
    assert np.mean(np.array(roots) == 0) < 0.8, \
        "max_features='sqrt' mà gốc hầu như luôn là đặc trưng 0 → chưa truyền max_features cho cây"
    assert len(set(roots)) >= 3, f"đặc trưng gốc quá ít đa dạng: {sorted(set(roots))}"


def test_random_forest_missing_class(m):
    # 9 mẫu, 3 lớp × 3 mẫu: với 100 cây gần như chắc chắn có cây bootstrap thiếu một lớp
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0], [20.0], [21.0], [22.0]])
    y = np.repeat([0, 1, 2], 3)
    rf = m.RandomForestClassifier(n_estimators=100, seed=0).fit(X, y)
    P = rf.predict_proba(X)
    assert P.shape == (9, 3), f"predict_proba shape {P.shape}, cần (9, 3)"
    assert np.allclose(P.sum(1), 1)
    assert any(len(t.classes_) < 3 for t in rf.trees_), "test cần ít nhất một cây thiếu lớp"
    # cây mọc hết → lá thuần → xác suất rừng = tỉ lệ cây bỏ phiếu cho từng lớp (đúng nhãn lớp)
    votes = np.mean([t.predict(X)[:, None] == np.arange(3) for t in rf.trees_], axis=0)
    assert np.allclose(P, votes), "cột xác suất lệch lớp — quên ánh xạ theo tree.classes_?"
    assert np.array_equal(rf.predict(X), y)
    assert np.array_equal(rf.predict(np.array([[0.5], [11.5], [21.5]])), [0, 1, 2])


def test_gradient_boosting_init(m):
    from sklearn.datasets import make_friedman1
    X, y = make_friedman1(n_samples=300, noise=0.5, random_state=0)
    y = y + 1000.0  # dịch mạnh: khởi tạo F0 = 0 sẽ lệch hàng trăm đơn vị sau ít vòng
    gb = m.GradientBoostingRegressor(n_estimators=3, learning_rate=0.1, max_depth=2).fit(X, y)
    pred = gb.predict(X)
    assert abs(pred.mean() - y.mean()) < 1.0, \
        f"dự đoán TB {pred.mean():.1f} xa mean(y) {y.mean():.1f} — F0 phải là mean(y)"
    assert np.mean((pred - y) ** 2) < np.var(y), "3 vòng boosting từ F0 = mean(y) phải tốt hơn hằng số"
