import numpy as np


def _data(seed=0, n=200, d=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w_true = np.array([2.0, -1.0, 0.5])[:d]
    y = 4.0 + X @ w_true + rng.normal(scale=0.1, size=n)
    return X, y


def test_add_bias(m):
    out = m.add_bias(np.array([[2.0, 3.0], [4.0, 5.0]]))
    assert np.array_equal(out, [[1, 2, 3], [1, 4, 5]])


def test_normal_equation(m):
    X, y = _data()
    w = m.fit_normal_equation(X, y)
    assert w.shape == (4,)
    assert np.allclose(w, [4.0, 2.0, -1.0, 0.5], atol=0.05)


def test_hand_example(m):
    w = m.fit_normal_equation(np.array([[1.0], [2.0], [3.0]]), np.array([2.0, 4.0, 5.0]))
    assert np.allclose(w, [2 / 3, 1.5]), "xem lại bài tính tay B1"


def test_gd_matches_closed_form(m):
    X, y = _data()
    model = m.LinearRegressionGD(lr=0.1, n_iters=2000).fit(X, y)
    assert np.allclose(model.w, m.fit_normal_equation(X, y), atol=1e-3)
    assert len(model.loss_history) == 2000
    assert model.loss_history[-1] < model.loss_history[0], "loss phải giảm"
    assert model.predict(X).shape == (200,)


def test_polynomial_features(m):
    out = m.polynomial_features(np.array([1.0, 2.0, 3.0]), 3)
    assert np.array_equal(out, [[1, 1, 1], [2, 4, 8], [3, 9, 27]])


def test_ridge(m):
    X, y = _data()
    w0 = m.ridge_closed_form(X, y, 0.0)
    assert np.allclose(w0, m.fit_normal_equation(X, y), atol=1e-8), "alpha=0 phải bằng OLS"
    w_big = m.ridge_closed_form(X, y, 1e8)
    assert np.allclose(w_big[1:], 0, atol=1e-4), "alpha lớn → trọng số về 0"
    assert abs(w_big[0] - y.mean()) < 0.05, "bias không bị phạt → ≈ mean(y)"
    from sklearn.linear_model import Ridge
    sk = Ridge(alpha=5.0).fit(X, y)
    w = m.ridge_closed_form(X, y, 5.0)
    assert np.allclose(w[1:], sk.coef_) and np.isclose(w[0], sk.intercept_)


def test_r2(m):
    y = np.array([2.0, 4.0, 5.0])
    assert np.isclose(m.r2_score(y, y), 1.0)
    assert np.isclose(m.r2_score(y, np.full(3, y.mean())), 0.0)
    assert np.isclose(m.r2_score(y, np.array([2 + 1 / 6, 3 + 2 / 3, 5 + 1 / 6])), 1 - (1 / 6) / (14 / 3))


def test_ridge_singular(m):
    X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])  # cột 2 = 2 × cột 1 → X̃ᵀX̃ suy biến
    y = np.array([1.0, 2.0, 3.0])
    try:
        w = m.ridge_closed_form(X, y, 0.0)
    except np.linalg.LinAlgError:
        raise AssertionError("alpha=0 với X suy biến: giải bằng np.linalg.lstsq thay vì solve")
    assert w.shape == (3,) and np.all(np.isfinite(w)), "w phải hữu hạn, shape (3,)"
    assert np.allclose(m.add_bias(X) @ w, y, atol=1e-8), "dữ liệu khớp hoàn hảo được → dự đoán phải bằng y"


def _poly_data():
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, 32)
    y = 2 * x - 4 * x ** 3 + rng.normal(scale=0.2, size=32)  # đa thức bậc 3 + nhiễu
    return x, y


def _validation_reference(x, y, degrees, val_ratio, seed):
    """MSE tham chiếu (alpha = 0) trên đúng cách chia của đề, fit bằng np.polyfit."""
    idx = np.random.default_rng(seed).permutation(len(x))
    n_val = int(round(val_ratio * len(x)))
    val, train = idx[:n_val], idx[n_val:]
    train_mse, val_mse = [], []
    for p in degrees:
        coef = np.polyfit(x[train], y[train], p)
        train_mse.append(np.mean((y[train] - np.polyval(coef, x[train])) ** 2))
        val_mse.append(np.mean((y[val] - np.polyval(coef, x[val])) ** 2))
    return train_mse, val_mse


def test_validation_curve(m):
    x, y = _poly_data()
    degrees = list(range(1, 13))
    tr, va = m.validation_curve(x, y, degrees)
    tr, va = np.asarray(tr, dtype=float), np.asarray(va, dtype=float)
    assert tr.shape == (12,) and va.shape == (12,), "hai mảng shape (len(degrees),)"
    assert np.all(tr >= 0) and np.all(va >= 0)
    assert np.all(np.diff(tr) <= 1e-3 * tr[0]), "alpha=0: thêm bậc thì train MSE không được tăng"
    best = int(np.argmin(va))
    assert 0 < best < len(degrees) - 1, (
        f"val MSE nhỏ nhất ở bậc {degrees[best]} — phải ở bậc vừa (bậc 1 underfit, bậc cao overfit)")
    assert va[0] > 2 * va[best], "bậc 1 phải underfit rõ (val MSE lớn hơn nhiều so với bậc tốt nhất)"
    assert va[-1] > 2 * va[best], "bậc cao nhất phải overfit rõ"
    tr_big, va_big = m.validation_curve(x, y, degrees, alpha=1e8)
    tr_big = np.asarray(tr_big, dtype=float)
    assert np.ptp(tr_big) < 1e-3 * tr_big.mean(), "alpha rất lớn → mọi bậc đều gần dự đoán hằng số"
    assert np.all(tr_big >= tr - 1e-12), "alpha lớn không thể cho train MSE nhỏ hơn alpha=0"

    # Đúng cách chia của đề: các tính chất ở trên không bắt được bài quên xáo trộn
    hint = ("phải chia đúng như đề: idx = np.random.default_rng(seed).permutation(n); "
            "n_val = int(round(val_ratio * n)); val = idx[:n_val]; train = idx[n_val:]")
    got_tr, got_va = m.validation_curve(x, y, [1, 2, 3])  # mặc định alpha = 0, val_ratio = 0.25, seed = 0
    ref_tr, ref_va = _validation_reference(x, y, [1, 2, 3], val_ratio=0.25, seed=0)
    assert np.allclose(got_tr, ref_tr) and np.allclose(got_va, ref_va), (
        f"với tham số mặc định, MSE khác giá trị tham chiếu: {hint}")
    # val_ratio * n = 0.3 * 32 = 9.6 → round cho n_val = 10, chỉ dùng int() thì còn 9
    got_tr, got_va = m.validation_curve(x, y, [1, 2, 3], val_ratio=0.3, seed=7)
    ref_tr, ref_va = _validation_reference(x, y, [1, 2, 3], val_ratio=0.3, seed=7)
    assert np.allclose(got_tr, ref_tr) and np.allclose(got_va, ref_va), (
        f"với val_ratio = 0.3, seed = 7, MSE khác giá trị tham chiếu (có dùng đủ val_ratio, seed?); {hint}")
