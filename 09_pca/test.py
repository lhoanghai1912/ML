import numpy as np


def _fix_sign(V):
    return V * np.sign(V[np.arange(len(V)), np.abs(V).argmax(1)])[:, None]


def test_covariance(m):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))
    assert np.allclose(m.covariance_matrix(X), np.cov(X.T))


def test_hand_example(m):
    X = np.array([[-2, -2], [-1, -1], [0, 0], [1, 1], [2, 2], [1, -1], [-1, 1]], dtype=float)
    assert np.allclose(m.covariance_matrix(X), [[2, 4 / 3], [4 / 3, 2]])
    pca = m.PCA(2).fit(X)
    assert np.allclose(pca.explained_variance_, [10 / 3, 2 / 3])
    assert np.allclose(pca.explained_variance_ratio_, [5 / 6, 1 / 6])
    assert np.allclose(np.abs(pca.components_[0]), [1 / np.sqrt(2)] * 2)


def test_pca_vs_sklearn(m):
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA
    X, _ = load_digits(return_X_y=True)
    mine = m.PCA(10).fit(X)
    sk = PCA(10).fit(X)
    assert np.allclose(mine.explained_variance_, sk.explained_variance_)
    assert np.allclose(mine.explained_variance_ratio_, sk.explained_variance_ratio_)
    assert np.allclose(mine.components_, _fix_sign(sk.components_), atol=1e-6)
    Z = mine.transform(X)
    assert Z.shape == (len(X), 10)
    assert np.allclose(np.cov(Z.T), np.diag(mine.explained_variance_), atol=1e-6), "thành phần phải không tương quan"


def test_reconstruction(m):
    from sklearn.datasets import load_digits
    X, _ = load_digits(return_X_y=True)
    errs = []
    for k in (2, 10, 30, 64):
        pca = m.PCA(k)
        errs.append(m.reconstruction_error(X, pca.inverse_transform(pca.fit_transform(X))))
    assert all(a > b for a, b in zip(errs, errs[1:])), "nhiều thành phần hơn → lỗi tái tạo nhỏ hơn"
    assert errs[-1] < 1e-10, "đủ mọi thành phần → tái tạo hoàn hảo"


def test_n_components_for_variance(m):
    r = np.array([0.5, 0.3, 0.15, 0.05])
    assert m.n_components_for_variance(r, 0.8) == 2
    assert m.n_components_for_variance(r, 0.81) == 3
    assert m.n_components_for_variance(r, 0.95) == 3
    assert m.n_components_for_variance(r, 1.0) == 4
