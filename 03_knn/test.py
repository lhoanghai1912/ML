import numpy as np


def test_euclidean(m):
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(6, 3)), rng.normal(size=(4, 3))
    expected = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1))
    assert np.allclose(m.euclidean_distances(A, B), expected)


def test_hand_example(m):
    X = np.array([[1, 1], [2, 1], [4, 3], [5, 4], [3, 2]], dtype=float)
    y = np.array([0, 0, 1, 1, 1])
    assert m.KNNClassifier(k=3).fit(X, y).predict(np.array([[2.0, 2.0]]))[0] == 0


def test_knn_classifier_vs_sklearn(m):
    from sklearn.datasets import load_iris
    from sklearn.neighbors import KNeighborsClassifier
    X, y = load_iris(return_X_y=True)
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(X))
    tr, te = idx[:100], idx[100:]
    for k in (1, 5, 11):
        mine = m.KNNClassifier(k=k).fit(X[tr], y[tr]).predict(X[te])
        sk = KNeighborsClassifier(n_neighbors=k).fit(X[tr], y[tr]).predict(X[te])
        assert np.mean(mine == sk) >= 0.98, f"k={k}: khác sklearn quá nhiều"
        assert np.mean(mine == y[te]) > 0.9


def test_knn_regressor(m):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 6, size=(300, 1))
    y = np.sin(X[:, 0])
    Xt = np.linspace(0.5, 5.5, 20)[:, None]
    pred = m.KNNRegressor(k=5).fit(X, y).predict(Xt)
    assert np.max(np.abs(pred - np.sin(Xt[:, 0]))) < 0.1


def test_k_fold_indices(m):
    folds = m.k_fold_indices(23, k=5, seed=0)
    assert len(folds) == 5
    vals = np.concatenate([v for _, v in folds])
    assert sorted(vals.tolist()) == list(range(23)), "mỗi chỉ số phải nằm trong đúng 1 fold val"
    for tr, va in folds:
        assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == 23


def test_cross_val_score(m):
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    scores = m.cross_val_score(lambda: m.KNNClassifier(k=5), X, y, k=5)
    assert scores.shape == (5,)
    assert scores.mean() > 0.93
