import numpy as np


def test_impurity(m):
    y = np.array([0] * 6 + [1] * 4)
    assert np.isclose(m.gini(y), 0.48)
    assert np.isclose(m.entropy(y), 0.970950594)
    assert m.gini(np.array([1, 1, 1])) == 0 and m.entropy(np.array([2, 2])) == 0
    assert m.gini(np.array([])) == 0


def test_information_gain_hand(m):
    y = np.array([0] * 6 + [1] * 4)
    left = np.array([0] * 5)
    right = np.array([0] + [1] * 4)
    assert np.isclose(m.information_gain(y, left, right, "gini"), 0.32)
    assert np.isclose(m.information_gain(y, left, right, "entropy"), 0.609986547)


def test_best_split(m):
    X = np.array([[1.0, 5.0], [2.0, 4.0], [3.0, 5.0], [10.0, 4.0], [11.0, 5.0], [12.0, 4.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    j, t, gain = m.best_split(X, y)
    assert j == 0 and np.isclose(t, 6.5) and np.isclose(gain, 0.5)
    assert m.best_split(np.ones((4, 2)), np.array([0, 1, 0, 1]))[0] is None


def test_tree_xor(m):
    # Gần XOR: không tách được bằng 1 phép chia nhưng cây sâu 2 làm được.
    # (Thêm 1 điểm để phép chia đầu có gain > 0 — với XOR hoàn hảo, cây tham lam sẽ dừng ngay.)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 5 + [[0, 0]], dtype=float)
    y = np.array([0, 1, 1, 0] * 5 + [0])
    tree = m.DecisionTreeClassifier().fit(X, y)
    assert np.array_equal(tree.predict(X), y)


def test_max_depth(m):
    from sklearn.datasets import load_breast_cancer
    X, y = load_breast_cancer(return_X_y=True)
    X = X[:, :8]
    t1 = m.DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert t1.depth() == 1
    t3 = m.DecisionTreeClassifier(max_depth=3).fit(X, y)
    assert t3.depth() <= 3


def test_tree_vs_sklearn(m):
    from sklearn.datasets import load_iris
    from sklearn.tree import DecisionTreeClassifier
    X, y = load_iris(return_X_y=True)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    tr, te = idx[:110], idx[110:]
    mine = m.DecisionTreeClassifier(max_depth=3).fit(X[tr], y[tr])
    acc = np.mean(mine.predict(X[te]) == y[te])
    sk = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[tr], y[tr])
    sk_acc = np.mean(sk.predict(X[te]) == y[te])
    assert acc >= sk_acc - 0.05, f"acc {acc:.3f} thấp hơn sklearn {sk_acc:.3f} nhiều"
    assert np.mean(mine.predict(X[tr]) == sk.predict(X[tr])) > 0.95
