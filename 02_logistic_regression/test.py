import warnings

import numpy as np


def test_sigmoid(m):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = m.sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert np.allclose(s, [0.0, 0.5, 1.0])
    assert np.isclose(m.sigmoid(np.array([-0.5]))[0], 0.37754066)


def test_bce(m):
    y = np.array([1, 0, 1])
    assert np.isclose(m.binary_cross_entropy(y, np.array([0.9, 0.1, 0.8])),
                      -np.mean(np.log([0.9, 0.9, 0.8])))
    assert np.isfinite(m.binary_cross_entropy(y, np.array([0.0, 1.0, 1.0]))), "nhớ clip"


def test_logistic_breast_cancer(m):
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xtr)
    model = m.LogisticRegressionGD(lr=0.1, n_iters=2000, l2=0.01).fit(sc.transform(Xtr), ytr)
    acc = np.mean(model.predict(sc.transform(Xte)) == yte)
    assert acc > 0.95, f"accuracy {acc:.3f} quá thấp"
    p = model.predict_proba(sc.transform(Xte))
    assert p.min() >= 0 and p.max() <= 1


def test_l2_shrinks_weights(m):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    w0 = m.LogisticRegressionGD(n_iters=1000, l2=0.0).fit(X, y).w
    w1 = m.LogisticRegressionGD(n_iters=1000, l2=1.0).fit(X, y).w
    assert np.linalg.norm(w1) < np.linalg.norm(w0)


def _ref_loss(X, y, w, b, l2):
    """Loss tham chiếu: BCE trung bình + (l2/2)‖w‖², không phạt bias."""
    p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * l2 * w @ w


def _num_grad(X, y, w, b, l2, h=1e-6):
    """Gradient số (sai phân trung tâm) của _ref_loss theo (w, b)."""
    theta = np.r_[w, b]
    g = np.zeros_like(theta)
    for j in range(len(theta)):
        e = np.zeros_like(theta)
        e[j] = h
        tp, tm = theta + e, theta - e
        g[j] = (_ref_loss(X, y, tp[:-1], tp[-1], l2) - _ref_loss(X, y, tm[:-1], tm[-1], l2)) / (2 * h)
    return g[:-1], g[-1]


def test_l2_gradient_check(m):
    # Chạy n_iters = 1, 2, 3 bước GD và so với GD dùng gradient số của loss tham chiếu.
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3)) + 0.5
    y = (X[:, 0] - X[:, 1] + rng.normal(scale=0.5, size=40) > 0.8).astype(int)  # lệch lớp → b ≠ 0
    lr, l2 = 0.5, 0.8
    w, b = np.zeros(3), 0.0
    for k in range(1, 4):
        gw, gb = _num_grad(X, y, w, b, l2)
        w, b = w - lr * gw, b - lr * gb
        model = m.LogisticRegressionGD(lr=lr, n_iters=k, l2=l2).fit(X, y)
        assert np.allclose(model.w, w, atol=1e-6), (
            f"sau {k} bước GD, w lệch gradient của BCE trung bình + (l2/2)‖w‖²: {model.w} vs {w}")
        assert np.isclose(model.b, b, atol=1e-6), (
            f"sau {k} bước GD, b = {model.b:.6f} ≠ {b:.6f} (bias không bị phạt L2)")


def test_l2_does_not_penalize_bias(m):
    # Đặc trưng trực giao với 1 và y → w giữ nguyên 0 ở mọi bước, chỉ b thay đổi.
    rng = np.random.default_rng(2)
    n = 40
    y = (np.arange(n) < 30).astype(int)               # 75% dương
    A = np.c_[np.ones(n), y]
    X = rng.normal(size=(n, 3))
    X -= A @ np.linalg.lstsq(A, X, rcond=None)[0]     # X.sum(0) = 0 và Xᵀy = 0
    lr, l2 = 0.15, 10.0                                # lr·l2 < 2 để GD ổn định
    # bước 1 từ (w=0, b=0): b1 = lr·(ȳ − 0.5); bước 2 từ (w=0, b=b1 ≠ 0) không được có l2·b
    b1 = lr * (y.mean() - 0.5)
    b2 = b1 - lr * (1 / (1 + np.exp(-b1)) - y.mean())
    model = m.LogisticRegressionGD(lr=lr, n_iters=2, l2=l2).fit(X, y)
    assert np.allclose(model.w, 0.0, atol=1e-9), "w phải giữ bằng 0 trên dữ liệu này"
    assert np.isclose(model.b, b2, atol=1e-9), (
        f"bước cập nhật b chứa L2? b = {model.b:.6f}, mong đợi {b2:.6f}")
    # hội tụ: b → logit(ȳ) dù l2 lớn
    model = m.LogisticRegressionGD(lr=lr, n_iters=1000, l2=l2).fit(X, y)
    assert np.isclose(model.b, np.log(3.0), atol=1e-4), (
        f"b hội tụ về {model.b:.4f}, mong đợi log(0.75/0.25) = {np.log(3):.4f}: đừng phạt bias")


def test_l2_matches_sklearn(m):
    # sklearn tối thiểu C·Σ loss + ½‖w‖² ⇔ mean loss + (l2/2)‖w‖² khi C = 1/(n·l2)
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(4)
    n, l2 = 200, 0.1
    X = rng.normal(size=(n, 3))
    y = (X @ np.array([1.5, -1.0, 0.5]) + 0.7 + rng.logistic(size=n) > 0).astype(int)
    model = m.LogisticRegressionGD(lr=1.0, n_iters=1500, l2=l2).fit(X, y)
    ref = LogisticRegression(C=1 / (n * l2), tol=1e-12, max_iter=10000).fit(X, y)
    assert np.allclose(model.w, ref.coef_[0], atol=1e-4), f"w {model.w} ≠ sklearn {ref.coef_[0]}"
    assert np.isclose(model.b, ref.intercept_[0], atol=1e-4), (
        f"b {model.b:.5f} ≠ sklearn {ref.intercept_[0]:.5f}")


def test_confusion_and_prf(m):
    yt = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    yp = np.array([1, 0, 0, 1, 1, 0, 1, 0])
    assert np.array_equal(m.confusion_matrix(yt, yp), [[3, 1], [1, 3]])
    assert np.allclose(m.precision_recall_f1(yt, yp), (0.75, 0.75, 0.75))
    assert m.precision_recall_f1(np.array([1, 1]), np.array([0, 0])) == (0.0, 0.0, 0.0)


def test_roc_auc(m):
    from sklearn.metrics import roc_auc_score
    assert np.isclose(m.roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])), 0.75)
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.random(300) + 0.3 * y, 1)  # có điểm bằng nhau
    assert np.isclose(m.roc_auc(y, s), roc_auc_score(y, s))


def test_pr_auc(m):
    from sklearn.metrics import average_precision_score
    # tính tay: thứ tự giảm dần 0.8(+), 0.4(−), 0.35(+), 0.1(−) → AP = ½·1 + ½·(2/3)
    assert np.isclose(m.pr_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])), 5 / 6), \
        "AP bậc thang ≠ 5/6: không nội suy hình thang, dùng Σ (R_n − R_{n−1})·P_n"
    rng = np.random.default_rng(5)
    for trial in range(5):
        y = (rng.random(200) < 0.2).astype(int)
        s = rng.random(200) + 0.4 * y
        if trial % 2:
            s = np.round(s, 1)                          # nhiều điểm bằng nhau
        assert np.isclose(m.pr_auc(y, s), average_precision_score(y, s)), (
            f"lần {trial}: {m.pr_auc(y, s):.6f} ≠ sklearn {average_precision_score(y, s):.6f}")
    # điểm trùng giữa positive và negative: phải gộp chung một ngưỡng
    # (ba điểm 0.5 có nhãn 1, 1, 0 — cài không gộp, xếp positive trước negative, cho 0.5833 ≠ 0.5)
    y, s = np.array([1, 1, 0, 0, 0]), np.array([0.5, 0.5, 0.5, 0.2, 0.9])
    assert np.isclose(m.pr_auc(y, s), average_precision_score(y, s)), "xử lý điểm bằng nhau sai"


def _cost(y, pred, cost_fn, cost_fp):
    return cost_fn * np.sum((y == 1) & ~pred) + cost_fp * np.sum((y == 0) & pred)


def _check_threshold(m, y, s, cost_fn, cost_fp):
    thr, total = m.best_threshold_by_cost(y, s, cost_fn, cost_fp)
    # brute force: mọi tập dự đoán dương có thể có ứng với một ngưỡng trong unique(s) ∪ {+∞}
    best = min(_cost(y, s >= t, cost_fn, cost_fp) for t in np.r_[np.unique(s), np.inf])
    assert np.isclose(total, best), f"total_cost {total} ≠ chi phí nhỏ nhất {best}"
    assert np.isclose(_cost(y, s >= thr, cost_fn, cost_fp), total), (
        f"(scores >= {thr}) cho chi phí {_cost(y, s >= thr, cost_fn, cost_fp)} ≠ total_cost {total}")
    return thr, total


def test_best_threshold_by_cost(m):
    rng = np.random.default_rng(6)
    y = (rng.random(300) < 0.3).astype(int)
    s = np.round(rng.random(300) + 0.5 * y, 2)
    for cost_fn, cost_fp in [(1, 1), (10, 1), (1, 10), (3, 2)]:
        _check_threshold(m, y, s, cost_fn, cost_fp)
    # FN đắt hơn → ngưỡng tối ưu thấp hơn (bắt nhiều positive hơn)
    thr_fn, _ = _check_threshold(m, y, s, 20, 1)
    thr_fp, _ = _check_threshold(m, y, s, 1, 20)
    assert np.sum(s >= thr_fn) > np.sum(s >= thr_fp), "FN đắt phải dự đoán dương nhiều hơn"
    # tối ưu là dự đoán toàn âm: positive duy nhất kẹp giữa hai negative, FP rất đắt
    y, s = np.array([0, 1, 0]), np.array([0.9, 0.8, 0.1])
    thr, total = _check_threshold(m, y, s, 1, 10)
    assert total == 1 and not np.any(s >= thr), "phải chọn ngưỡng > max(scores) (toàn âm)"

