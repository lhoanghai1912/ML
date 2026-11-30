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
