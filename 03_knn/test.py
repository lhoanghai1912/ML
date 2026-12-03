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


def test_euclid_not_manhattan(m):
    # Truy vấn (0, 0). A = (3, 0): Euclid 3,    Manhattan 3.
    #                 B = (2, 2): Euclid 2.83, Manhattan 4.
    # → láng giềng gần nhất theo Euclid là B, theo Manhattan là A.
    X = np.array([[3.0, 0.0], [2.0, 2.0], [-6.0, 6.0], [7.0, -7.0]])
    q = np.array([[0.0, 0.0]])
    clf = m.KNNClassifier(k=1).fit(X, np.array([0, 1, 0, 0]))
    assert clf.predict(q)[0] == 1, "láng giềng gần nhất phải theo khoảng cách Euclid (B), không phải Manhattan (A)"
    reg = m.KNNRegressor(k=1).fit(X, np.array([10.0, 20.0, 0.0, 0.0]))
    assert np.isclose(reg.predict(q)[0], 20.0), "KNNRegressor cũng phải dùng khoảng cách Euclid"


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
    n, k = 23, 5
    folds = m.k_fold_indices(n, k=k, seed=0)
    assert len(folds) == k
    vals = np.concatenate([v for _, v in folds])
    assert sorted(vals.tolist()) == list(range(n)), "mỗi chỉ số phải nằm trong đúng 1 fold val"
    for tr, va in folds:
        assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == n
        assert sorted(np.concatenate([tr, va]).tolist()) == list(range(n)), "train ∪ val phải đủ 0..n-1"
        assert len(va) in (4, 5), f"23 mẫu / 5 fold → mỗi fold val 4 hoặc 5 mẫu, đang có {len(va)}"

    # có xáo trộn: không phải mọi fold val đều là một khối chỉ số liên tiếp
    contiguous = [np.ptp(np.asarray(va)) == len(va) - 1 for _, va in folds]
    assert not all(contiguous), "các fold val toàn khối liên tiếp → chưa xáo trộn"

    # cùng seed → giống hệt; khác seed → khác cách chia
    again = m.k_fold_indices(n, k=k, seed=0)
    for (tr1, va1), (tr2, va2) in zip(folds, again):
        assert np.array_equal(tr1, tr2) and np.array_equal(va1, va2), "cùng seed phải cho cùng kết quả"
    other = m.k_fold_indices(n, k=k, seed=1)
    part = lambda fs: {frozenset(np.asarray(va).tolist()) for _, va in fs}
    assert part(folds) != part(other), "đổi seed mà cách chia không đổi → seed bị bỏ qua?"


def test_cross_val_score(m):
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    scores = m.cross_val_score(lambda: m.KNNClassifier(k=5), X, y, k=5)
    assert scores.shape == (5,)
    assert scores.mean() > 0.93


def test_cross_val_score_new_model_per_fold(m):
    # Mô hình "gián điệp": ghi lại dữ liệu fit/predict, luôn dự đoán lớp 0.
    class Spy:
        def __init__(self):
            self.n_fit = 0
            self.train_ids, self.pred_ids = set(), set()

        def fit(self, X, y):
            self.n_fit += 1
            self.train_ids = set(X[:, 0].astype(int).tolist())
            return self

        def predict(self, X):
            self.pred_ids |= set(X[:, 0].astype(int).tolist())
            return np.zeros(len(X), dtype=int)

    n, k = 20, 5
    X = np.arange(n, dtype=float)[:, None]  # cột 0 = "mã" mẫu
    y = np.array([0, 1] * 5 + [0, 0, 0, 1, 0, 1, 1, 0, 0, 0])
    made = []

    def factory():
        made.append(Spy())
        return made[-1]

    scores = m.cross_val_score(factory, X, y, k=k, seed=0)
    assert len(made) == k, f"factory phải được gọi đúng {k} lần (model mới cho mỗi fold), đang gọi {len(made)} lần"
    assert scores.shape == (k,)
    assert all(s.n_fit == 1 for s in made), "mỗi model chỉ được fit đúng 1 lần"
    for s in made:
        assert not (s.train_ids & s.pred_ids), "dự đoán trên mẫu đã dùng để train → rò rỉ dữ liệu"
        assert len(s.train_ids) + len(s.pred_ids) == n, "train + val của mỗi fold phải đủ n mẫu"
    all_pred = [i for s in made for i in s.pred_ids]
    assert sorted(all_pred) == list(range(n)), "mỗi mẫu phải được dự đoán (làm val) đúng 1 lần"
    # fold đều nhau (20/5) và model luôn đoán 0 → trung bình accuracy = tỉ lệ nhãn 0
    assert np.isclose(scores.mean(), np.mean(y == 0)), "accuracy mỗi fold phải so với nhãn của fold đó"
