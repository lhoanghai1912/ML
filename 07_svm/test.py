import numpy as np


def _blobs(seed=0, n=200, sep=2.5):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(-sep / 2, 1, (n // 2, 2)), rng.normal(sep / 2, 1, (n // 2, 2))])
    y = np.array([-1] * (n // 2) + [1] * (n // 2))
    return X, y


def test_hinge_hand(m):
    X = np.array([[2.0, 0.0], [0.5, 0.0], [1.0, 2.0], [0.0, 3.0]])
    y = np.array([1, 1, 1, -1])
    w = np.array([1.0, -1.0])
    assert np.isclose(m.hinge_loss(w, 0.0, X, y, 0.0), (0 + 0.5 + 2 + 0) / 4)
    assert np.isclose(m.hinge_loss(w, 0.0, X, y, 2.0), 0.625 + 2.0)


def test_perceptron_separable(m):
    X, y = _blobs(sep=6)
    p = m.Perceptron().fit(X, y)
    assert np.all(p.predict(X) == y), "dữ liệu tách được → perceptron phải đạt 100%"


def test_linear_svm(m):
    from sklearn.svm import LinearSVC
    X, y = _blobs(seed=1)
    svm = m.LinearSVM(lam=0.01, lr=0.1, n_iters=2000).fit(X, y)
    acc = np.mean(svm.predict(X) == y)
    sk_acc = LinearSVC(C=1.0).fit(X, y).score(X, y)
    assert acc >= sk_acc - 0.02, f"acc {acc:.3f} vs sklearn {sk_acc:.3f}"
    assert svm.loss_history[-1] < svm.loss_history[0]


def test_svm_regularization(m):
    X, y = _blobs(seed=2)
    w_small = m.LinearSVM(lam=1.0, n_iters=2000).fit(X, y).w
    w_big = m.LinearSVM(lam=0.001, n_iters=2000).fit(X, y).w
    assert np.linalg.norm(w_small) < np.linalg.norm(w_big), "lam lớn → ‖w‖ nhỏ → lề rộng"


def test_rbf_kernel(m):
    from sklearn.metrics.pairwise import rbf_kernel
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(5, 3)), rng.normal(size=(4, 3))
    assert np.allclose(m.rbf_kernel(A, B, 0.7), rbf_kernel(A, B, gamma=0.7))
    assert np.isclose(m.rbf_kernel(np.array([[1.0, 0]]), np.array([[0.0, 1]]), 0.5)[0, 0], np.exp(-1))


def test_kernel_perceptron_circles(m):
    from sklearn.datasets import make_circles
    X, y01 = make_circles(n_samples=300, factor=0.4, noise=0.05, random_state=0)
    y = 2 * y01 - 1
    lin = np.mean(m.Perceptron(n_epochs=20).fit(X, y).predict(X) == y)
    kp = m.KernelPerceptron(gamma=2.0, n_epochs=20).fit(X, y)
    acc = np.mean(kp.predict(X) == y)
    assert acc > 0.95 and acc > lin + 0.2, f"kernel {acc:.3f} vs tuyến tính {lin:.3f}"
