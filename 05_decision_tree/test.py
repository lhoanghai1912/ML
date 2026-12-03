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


def test_min_samples_split(m):
    # 12 mẫu, 3 lớp × 4 mẫu: cần 2 phép chia (độ sâu 2) để tách hết.
    # Điều kiện dừng: số mẫu của node < min_samples_split.
    X = np.arange(12, dtype=float)[:, None]
    y = np.array([0] * 4 + [1] * 4 + [2] * 4)
    n = len(y)

    def depth(msp):
        return m.DecisionTreeClassifier(min_samples_split=msp).fit(X, y).depth()

    assert depth(n + 1) == 0, "min_samples_split = n+1 → gốc (n mẫu) < ngưỡng → chỉ có 1 lá, depth() = 0"
    assert depth(n) == 1, "min_samples_split = n → gốc (n mẫu) vẫn được tách; 2 con (4 và 8 mẫu) < n nên thành lá"
    assert depth(9) == 1, "con 8 mẫu < 9 → phải là lá"
    assert depth(8) == 2, "con 8 mẫu >= 8 → vẫn được tách tiếp"
    assert depth(2) == 2
    # cây 1 lá dự đoán lớp đa số (ở đây là lớp 1: 5 mẫu so với 4 và 3)
    y2 = np.array([1] * 5 + [0] * 4 + [2] * 3)
    leaf = m.DecisionTreeClassifier(min_samples_split=n + 1).fit(X, y2)
    assert np.all(leaf.predict(X) == 1), "cây 1 lá phải dự đoán lớp đa số"


def test_entropy_criterion(m):
    # Dữ liệu mà gini và entropy chọn ngưỡng gốc KHÁC nhau (không hoà):
    #   gini → x <= 1.5, entropy → x <= 6.5.  (đối chiếu với sklearn)
    from sklearn.tree import DecisionTreeClassifier as SkTree
    X = np.arange(12, dtype=float)[:, None]
    y = np.array([1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0])

    j_g, t_g, _ = m.best_split(X, y, "gini")
    j_e, t_e, gain_e = m.best_split(X, y, "entropy")
    assert j_g == 0 and np.isclose(t_g, 1.5), f"gini: kỳ vọng ngưỡng 1.5, đang có {t_g}"
    assert j_e == 0 and np.isclose(t_e, 6.5), f"entropy: kỳ vọng ngưỡng 6.5, đang có {t_e}"
    assert np.isclose(gain_e, 0.3435794213678428), "gain entropy của phép chia tốt nhất"

    for criterion in ("gini", "entropy"):
        sk = SkTree(criterion=criterion, max_depth=1, random_state=0).fit(X, y)
        mine = m.DecisionTreeClassifier(criterion=criterion, max_depth=1).fit(X, y)
        assert np.array_equal(mine.predict(X), sk.predict(X)), \
            f"criterion='{criterion}': cây độ sâu 1 phải chia giống sklearn (có truyền criterion vào best_split?)"

    # cây sâu hơn trên iris, criterion='entropy', so với sklearn
    from sklearn.datasets import load_iris
    Xi, yi = load_iris(return_X_y=True)
    idx = np.random.default_rng(0).permutation(len(Xi))
    tr, te = idx[:110], idx[110:]
    mine = m.DecisionTreeClassifier(max_depth=3, criterion="entropy").fit(Xi[tr], yi[tr])
    sk = SkTree(max_depth=3, criterion="entropy", random_state=0).fit(Xi[tr], yi[tr])
    acc, sk_acc = np.mean(mine.predict(Xi[te]) == yi[te]), sk.score(Xi[te], yi[te])
    assert acc >= sk_acc - 0.05, f"entropy: acc {acc:.3f} thấp hơn sklearn {sk_acc:.3f} nhiều"
    assert np.mean(mine.predict(Xi[tr]) == sk.predict(Xi[tr])) > 0.95
