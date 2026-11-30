import numpy as np


def test_standardize(m):
    rng = np.random.default_rng(1)
    Xtr = rng.normal(5, 3, size=(100, 3))
    Xtr[:, 2] = 7.0  # cột hằng số
    Xte = rng.normal(5, 3, size=(20, 3))
    a, b = m.standardize(Xtr, Xte)
    assert np.allclose(a[:, :2].mean(axis=0), 0, atol=1e-9), "mean train phải = 0"
    assert np.allclose(a[:, :2].std(axis=0), 1, atol=1e-9), "std train phải = 1"
    assert np.all(np.isfinite(a)), "cột hằng số gây chia 0"
    expected = (Xte[:, 0] - Xtr[:, 0].mean()) / Xtr[:, 0].std()
    assert np.allclose(b[:, 0], expected), "test phải dùng mean/std của train"


def test_train_test_split(m):
    X = np.arange(50).reshape(25, 2)
    y = np.arange(25)
    Xtr, Xte, ytr, yte = m.train_test_split(X, y, test_size=0.2, seed=0)
    assert len(Xte) == 5 and len(Xtr) == 20
    assert np.all(Xtr[:, 0] // 2 == ytr), "X và y bị lệch nhau"
    assert sorted(np.concatenate([ytr, yte]).tolist()) == list(range(25)), "mất/trùng mẫu"


def test_one_hot(m):
    out = m.one_hot(np.array([0, 2, 1, 2]), 3)
    assert out.shape == (4, 3)
    assert np.array_equal(out, np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]]))


def test_softmax(m):
    Z = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]])
    P = m.softmax(Z)
    assert np.all(np.isfinite(P)), "tràn số — nhớ trừ max"
    assert np.allclose(P.sum(axis=1), 1)
    assert np.allclose(P[0], [0.09003057, 0.24472847, 0.66524096])
    assert np.allclose(P[1], 1 / 3)


def test_numerical_gradient(m):
    f = lambda x: x[0] ** 2 + 3 * x[0] * x[1] + x[1] ** 2
    g = m.numerical_gradient(f, np.array([1.0, 2.0]))
    assert np.allclose(g, [8.0, 7.0], atol=1e-6)


def test_gradient_descent(m):
    # f(x) = ‖x − c‖², cực tiểu tại c
    c = np.array([3.0, -2.0])
    x, hist = m.gradient_descent(lambda x: 2 * (x - c), np.zeros(2), lr=0.1, n_iters=200)
    assert np.allclose(x, c, atol=1e-6)
    assert len(hist) == 201, "history phải gồm x0 và mỗi bước"


def test_pairwise_sq_distances(m):
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(7, 4)), rng.normal(size=(5, 4))
    D = m.pairwise_sq_distances(A, B)
    expected = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    assert D.shape == (7, 5)
    assert np.allclose(D, expected)
