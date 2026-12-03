import numpy as np


def _blobs(seed=0, n=200, sep=2.5, shift=0.0):
    """Hai đám mây; shift != 0 dịch cả hai khỏi gốc toạ độ → siêu phẳng tối ưu cần b != 0 rõ."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(-sep / 2, 1, (n // 2, 2)), rng.normal(sep / 2, 1, (n // 2, 2))]) + shift
    y = np.array([-1] * (n // 2) + [1] * (n // 2))
    return X, y


def _split(X, y, n_train, seed=0):
    idx = np.random.default_rng(seed).permutation(len(X))
    tr, te = idx[:n_train], idx[n_train:]
    return X[tr], X[te], y[tr], y[te]


def _objective(w, b, X, y, lam):
    """(lam/2)‖w‖² + mean hinge — tự tính, không phụ thuộc hinge_loss của bài làm."""
    return 0.5 * lam * float(w @ w) + float(np.mean(np.maximum(0.0, 1.0 - y * (X @ w + b))))


def _check_svm_vs_reference(m, shift, n_iters, seed):
    """Huấn luyện LinearSVM (lr mặc định) trên tập train, so với nghiệm tối ưu của SVM tuyến tính
    (sklearn SVC, C = 1/(lam·n) ↔ cùng hàm mục tiêu): loss train xấp xỉ tối ưu, acc test không kém."""
    from sklearn.svm import SVC
    lam = 0.01
    X, y = _blobs(seed=seed, shift=shift)
    Xtr, Xte, ytr, yte = _split(X, y, n_train=140, seed=100 + seed)
    svm = m.LinearSVM(lam=lam, n_iters=n_iters).fit(Xtr, ytr)  # lr mặc định
    ref = SVC(kernel="linear", C=1.0 / (lam * len(Xtr))).fit(Xtr, ytr)
    w_ref, b_ref = ref.coef_[0], ref.intercept_[0]

    loss = _objective(svm.w, svm.b, Xtr, ytr, lam)
    loss_ref = _objective(w_ref, b_ref, Xtr, ytr, lam)
    assert loss <= loss_ref + 0.01, f"loss train {loss:.4f} cao hơn nghiệm tham chiếu {loss_ref:.4f}"
    acc, ref_acc = np.mean(svm.predict(Xte) == yte), ref.score(Xte, yte)
    assert acc >= ref_acc - 0.03, f"acc test {acc:.3f} vs sklearn {ref_acc:.3f}"
    assert svm.loss_history[-1] < svm.loss_history[0]
    return svm, b_ref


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
    # dịch khỏi gốc: không có b (hay quên cập nhật b) thì không tách được
    Xs, ys = _blobs(sep=6, shift=5)
    p = m.Perceptron().fit(Xs, ys)
    assert np.all(p.predict(Xs) == ys), "dữ liệu dịch khỏi gốc → cần cập nhật cả b"


def test_linear_svm(m):
    # blobs quanh gốc toạ độ, tách train/test
    _check_svm_vs_reference(m, shift=0.0, n_iters=2000, seed=1)


def test_linear_svm_bias(m):
    # blobs dịch +5 khỏi gốc: siêu phẳng tối ưu có b ≈ −10 → không cập nhật b thì không học được.
    # lr mặc định (0.1) vẫn phải hội tụ; chạy 8000 vòng vì dữ liệu xa gốc làm w và b tương quan mạnh → hội tụ chậm hơn.
    svm, b_ref = _check_svm_vs_reference(m, shift=5.0, n_iters=8000, seed=1)
    assert svm.b < 0 and abs(svm.b) > 0.5 * abs(b_ref), f"b = {svm.b:.2f}, tham chiếu {b_ref:.2f} → b chưa được học"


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
    # train và test sinh từ hai random_state khác nhau
    Xtr, y01 = make_circles(n_samples=200, factor=0.4, noise=0.05, random_state=0)
    ytr = 2 * y01 - 1
    Xte, y01 = make_circles(n_samples=100, factor=0.4, noise=0.05, random_state=1)
    yte = 2 * y01 - 1
    lin = np.mean(m.Perceptron(n_epochs=20).fit(Xtr, ytr).predict(Xte) == yte)
    kp = m.KernelPerceptron(gamma=2.0, n_epochs=20).fit(Xtr, ytr)
    pred = kp.predict(Xte)
    assert pred.shape == (len(Xte),), "predict phải trả một nhãn cho mỗi điểm test"
    acc = np.mean(pred == yte)
    assert acc > 0.95 and acc > lin + 0.2, f"kernel {acc:.3f} vs tuyến tính {lin:.3f} (đo trên tập test)"
