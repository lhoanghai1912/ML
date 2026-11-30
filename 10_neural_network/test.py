import numpy as np


def test_relu(m):
    z = np.array([-2.0, 0.0, 3.0])
    assert np.array_equal(m.relu(z), [0, 0, 3])
    assert np.array_equal(m.relu_grad(z), [0, 0, 1])


def test_cross_entropy(m):
    P = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    assert np.isclose(m.cross_entropy(P, np.array([0, 2])), -np.mean(np.log([0.7, 0.8])))


def test_forward_shapes(m):
    net = m.MLP(4, 8, 3)
    P, cache = net.forward(np.random.default_rng(0).normal(size=(5, 4)))
    assert P.shape == (5, 3) and np.allclose(P.sum(1), 1)
    assert cache["A1"].shape == (5, 8)


def test_gradient_check(m):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(6, 4))
    y = rng.integers(0, 3, 6)
    net = m.MLP(4, 5, 3, l2=0.1, seed=2)
    _, cache = net.forward(X)
    grads = net.backward(cache, y)
    eps = 1e-6
    for name, param in net.params.items():
        assert grads[name].shape == param.shape, f"shape grad {name} sai"
        num = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = param[i]
            param[i] = old + eps
            lp = net.loss(X, y)
            param[i] = old - eps
            lm = net.loss(X, y)
            param[i] = old
            num[i] = (lp - lm) / (2 * eps)
        rel = np.linalg.norm(num - grads[name]) / (np.linalg.norm(num) + np.linalg.norm(grads[name]) + 1e-12)
        assert rel < 1e-5, f"gradient {name} sai (sai số tương đối {rel:.2e})"


def test_overfit_small_batch(m):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(10, 5))
    y = rng.integers(0, 3, 10)
    net = m.MLP(5, 32, 3, seed=0).fit(X, y, lr=0.5, epochs=300, batch_size=10)
    assert np.all(net.predict(X) == y), "mạng phải overfit được 10 mẫu — nếu không, có bug"


def test_moons(m):
    from sklearn.datasets import make_moons
    X, y = make_moons(n_samples=600, noise=0.2, random_state=0)
    Xtr, Xte, ytr, yte = X[:450], X[450:], y[:450], y[450:]
    net = m.MLP(2, 32, 2, l2=1e-4, seed=0).fit(Xtr, ytr, lr=0.2, epochs=200, batch_size=32)
    assert net.loss_history[-1] < net.loss_history[0]
    acc = np.mean(net.predict(Xte) == yte)
    assert acc > 0.94, f"accuracy {acc:.3f} — logistic chỉ đạt ~0.86 trên dữ liệu này"


def test_digits(m):
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    idx = np.random.default_rng(0).permutation(len(X))
    tr, te = idx[:1400], idx[1400:]
    net = m.MLP(64, 64, 10, l2=1e-4, seed=0).fit(X[tr], y[tr], lr=0.1, epochs=40, batch_size=32)
    acc = np.mean(net.predict(X[te]) == y[te])
    assert acc > 0.95, f"accuracy {acc:.3f}"
