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
    assert acc > 0.94, f"accuracy {acc:.3f} — LogisticRegression (sklearn) đạt 0.900 trên đúng split này"


def test_digits(m):
    from sklearn.datasets import load_digits
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    idx = np.random.default_rng(0).permutation(len(X))
    tr, te = idx[:1400], idx[1400:]
    net = m.MLP(64, 64, 10, l2=1e-4, seed=0).fit(X[tr], y[tr], lr=0.1, epochs=40, batch_size=32)
    acc = np.mean(net.predict(X[te]) == y[te])
    assert acc > 0.95, f"accuracy {acc:.3f}"


def _quad(w):
    """f(w) = ½ Σ a·(w − c)²: hàm bậc hai lệch tâm, cong rất khác nhau theo 2 trục."""
    a, c = np.array([1.0, 20.0]), np.array([3.0, -2.0])
    return 0.5 * np.sum(a * (w - c) ** 2), a * (w - c), c


def test_sgd_momentum_step(m):
    w, v = np.array([1.0, 2.0]), np.zeros(2)
    w_in, v_in = w.copy(), v.copy()
    w1, v1 = m.sgd_momentum_step(w, np.array([0.5, -1.0]), v, lr=0.1, beta=0.9)
    assert np.array_equal(w, w_in) and np.array_equal(v, v_in), "không được sửa w, v tại chỗ"
    assert np.allclose(v1, [0.5, -1.0]) and np.allclose(w1, [0.95, 2.1]), "bước 1 sai"
    w1_in, v1_in = w1.copy(), v1.copy()
    w2, v2 = m.sgd_momentum_step(w1, np.array([1.0, 1.0]), v1, lr=0.1, beta=0.9)
    assert np.array_equal(w1, w1_in) and np.array_equal(v1, v1_in), "không được sửa w, v tại chỗ"
    assert np.allclose(v2, [1.45, 0.1]) and np.allclose(w2, [0.805, 2.09]), "bước 2 sai: v = beta·v + grad"
    # Hội tụ trên hàm lệch tâm; nhanh hơn GD thường (beta = 0) với cùng lr
    def run(beta, steps):
        w, v = np.zeros(2), np.zeros(2)
        for _ in range(steps):
            w, v = m.sgd_momentum_step(w, _quad(w)[1], v, lr=0.02, beta=beta)
        return w
    c = _quad(np.zeros(2))[2]
    assert np.allclose(run(0.9, 400), c, atol=1e-4), "momentum phải hội tụ về tâm (3, −2)"
    err_mom, err_gd = np.linalg.norm(run(0.9, 60) - c), np.linalg.norm(run(0.0, 60) - c)
    assert err_mom < 0.5 * err_gd, f"sau 60 bước momentum (sai số {err_mom:.3f}) phải nhanh hơn GD ({err_gd:.3f})"


def test_adam_step(m):
    lr = 0.01
    w, mo, v = np.array([1.0, -1.0, 0.5]), np.zeros(3), np.zeros(3)
    g1 = np.array([1e-2, 5.0, -20.0])
    ins = [a.copy() for a in (w, g1, mo, v)]
    w1, m1, v1 = m.adam_step(w, g1, mo, v, t=1, lr=lr)
    assert all(np.array_equal(a, b) for a, b in zip((w, g1, mo, v), ins)), "không được sửa w, grad, m, v tại chỗ"
    assert np.allclose(m1, 0.1 * g1) and np.allclose(v1, 0.001 * g1 ** 2), "m, v trả về là trung bình động CHƯA hiệu chỉnh"
    assert np.allclose(w1, w - lr * np.sign(g1), atol=1e-5), (
        "bước đầu Adam ≈ w − lr·sign(grad) — kiểm tra bias correction và √v̂")
    g2 = np.array([2e-2, -5.0, 10.0])
    m2_exp = 0.9 * m1 + 0.1 * g2
    v2_exp = 0.999 * v1 + 0.001 * g2 ** 2
    w2_exp = w1 - lr * (m2_exp / 0.19) / (np.sqrt(v2_exp / 0.001999) + 1e-8)  # 1 − 0.9², 1 − 0.999²
    w2, m2, v2 = m.adam_step(w1, g2, m1, v1, t=2, lr=lr)
    assert np.allclose(m2, m2_exp) and np.allclose(v2, v2_exp), "bước 2: m, v sai"
    assert np.allclose(w2, w2_exp, atol=1e-6), "bước 2: w sai (bias correction dùng beta^t với t = 2)"
    # beta1, beta2, eps khác mặc định: phải dùng đúng tham số truyền vào (không hard-code 0.9 / 0.999 / 1e-8)
    b1, b2, eps3, lr3, t3 = 0.8, 0.99, 0.1, 0.05, 3  # eps lớn → √v̂ + eps khác hẳn √v̂ + 1e-8
    w3, g3 = np.array([1.0, -1.0, 0.5]), np.array([0.5, -2.0, 0.1])
    m3, v3 = np.array([0.1, -0.2, 0.3]), np.array([0.04, 0.5, 0.01])
    m3_exp = b1 * m3 + (1 - b1) * g3
    v3_exp = b2 * v3 + (1 - b2) * g3 ** 2
    w3_exp = w3 - lr3 * (m3_exp / (1 - b1 ** t3)) / (np.sqrt(v3_exp / (1 - b2 ** t3)) + eps3)
    w3n, m3n, v3n = m.adam_step(w3, g3, m3, v3, t=t3, lr=lr3, beta1=b1, beta2=b2, eps=eps3)
    assert np.allclose(m3n, m3_exp) and np.allclose(v3n, v3_exp), (
        "beta1 = 0.8, beta2 = 0.99: m, v phải dùng beta truyền vào, đừng hard-code 0.9 / 0.999")
    assert np.allclose(w3n, w3_exp, atol=1e-6), (
        "beta1 = 0.8, beta2 = 0.99, eps = 0.1, t = 3: w sai — bias correction dùng beta^t của tham số, "
        "eps cộng NGOÀI căn (√v̂ + eps)")
    # Hội tụ trên hàm bậc hai lệch tâm
    w, mo, v = np.zeros(2), np.zeros(2), np.zeros(2)
    for t in range(1, 1501):
        w, mo, v = m.adam_step(w, _quad(w)[1], mo, v, t, lr=0.05)
    _, _, c = _quad(w)
    assert np.allclose(w, c, atol=1e-2), f"Adam phải hội tụ về tâm (3, −2), đang ở {np.round(w, 3)}"
