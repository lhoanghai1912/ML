import numpy as np


def _blobs():
    from sklearn.datasets import make_blobs
    return make_blobs(n_samples=400, centers=4, cluster_std=0.8, random_state=0)


def test_kmeanspp_spread(m):
    X, _ = _blobs()
    C = m.kmeans_plus_plus_init(X, 4, np.random.default_rng(0))
    assert C.shape == (4, 2)
    assert all(any(np.allclose(c, x) for x in X) for c in C), "tâm phải là điểm dữ liệu"
    d = np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1))
    assert d[np.triu_indices(4, 1)].min() > 1.0, "tâm K-Means++ nên cách xa nhau"


def test_kmeans_hand(m):
    X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    km = m.KMeans(n_clusters=2, n_init=3).fit(X)
    assert np.allclose(sorted(km.cluster_centers_.ravel()), [2, 11])
    assert np.isclose(km.inertia_, 4.0)


def test_kmeans_vs_sklearn(m):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    X, y = _blobs()
    km = m.KMeans(n_clusters=4).fit(X)
    sk = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X)
    assert km.inertia_ <= sk.inertia_ * 1.01
    assert adjusted_rand_score(y, km.labels_) > 0.9
    assert np.array_equal(km.predict(X), km.labels_)


def test_silhouette(m):
    from sklearn.metrics import silhouette_score
    X, y = _blobs()
    assert np.isclose(m.silhouette_score(X, y), silhouette_score(X, y))
    rng = np.random.default_rng(0)
    bad = rng.integers(0, 4, len(X))
    assert np.isclose(m.silhouette_score(X, bad), silhouette_score(X, bad))


def test_dbscan_hand(m):
    X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0], [20.0]])
    labels = m.DBSCAN(eps=1.5, min_samples=2).fit(X).labels_
    assert list(labels) == [0, 0, 0, 1, 1, 1, -1]


def test_dbscan_moons(m):
    from sklearn.cluster import DBSCAN
    from sklearn.datasets import make_moons
    X, _ = make_moons(n_samples=300, noise=0.05, random_state=0)
    mine = m.DBSCAN(eps=0.2, min_samples=5).fit(X).labels_
    sk = DBSCAN(eps=0.2, min_samples=5).fit(X).labels_
    assert np.array_equal(mine, sk)


def test_gmm(m):
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(0)
    A = rng.multivariate_normal([0, 0], [[4, 3.5], [3.5, 4]], 300)  # cụm elip dài
    B = rng.multivariate_normal([4, -3], [[0.3, 0], [0, 0.3]], 150)
    X = np.vstack([A, B])
    y = np.array([0] * 300 + [1] * 150)
    gmm = m.GaussianMixture(n_components=2, seed=1).fit(X)
    h = gmm.log_likelihood_history
    assert all(b >= a - 1e-8 for a, b in zip(h, h[1:])), "log-likelihood EM không được giảm"
    assert np.allclose(gmm.predict_proba(X).sum(1), 1)
    assert adjusted_rand_score(y, gmm.predict(X)) > 0.9
    assert np.allclose(sorted(gmm.weights_), [1 / 3, 2 / 3], atol=0.05)


def test_kmeanspp_d2(m):
    # X = {0, 1, 10}, k = 2. Xác suất hai tâm là {0, 1}: ∝ D² → ≈ 0.007; ∝ D → ≈ 0.064
    X = np.array([[0.0], [1.0], [10.0]])
    near = 0
    trials = 3000
    for s in range(trials):
        C = m.kmeans_plus_plus_init(X, 2, np.random.default_rng(s))
        near += set(C.ravel().tolist()) == {0.0, 1.0}
    frac = near / trials
    assert frac < 0.025, f"tần suất chọn hai điểm gần nhau {frac:.3f} — xác suất phải ∝ D², không phải D"


def test_kmeans_n_init(m):
    from sklearn.datasets import make_blobs
    # 8 cụm tách rời: một lần K-Means++ khá hay kẹt cực tiểu địa phương (inertia gấp 2–3 lần)
    X, _ = make_blobs(n_samples=300, centers=8, cluster_std=0.5, random_state=0, center_box=(-10, 10))
    best = min(m.KMeans(n_clusters=8, n_init=1, seed=s).fit(X).inertia_ for s in range(30))
    for seed in range(4):
        km = m.KMeans(n_clusters=8, n_init=20, seed=seed).fit(X)
        assert km.inertia_ <= best * 1.001, \
            f"seed={seed}: n_init=20 cho inertia {km.inertia_:.1f} > tốt nhất {best:.1f} — có chạy đủ n_init lần?"


def test_silhouette_singleton(m):
    from sklearn.metrics import silhouette_score
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [20.0]])
    labels = np.array([0, 0, 0, 1, 1, 2])  # cụm 2 chỉ có 1 phần tử → s = 0
    got = m.silhouette_score(X, labels)
    assert np.isclose(got, silhouette_score(X, labels)), f"{got:.4f} vs sklearn {silhouette_score(X, labels):.4f}"


def test_gmm_full_covariance(m):
    rng = np.random.default_rng(0)
    A = rng.multivariate_normal([0, 0], [[4, 3.5], [3.5, 4]], 300)
    B = rng.multivariate_normal([4, -3], [[0.3, 0], [0, 0.3]], 150)
    gmm = m.GaussianMixture(n_components=2, seed=1).fit(np.vstack([A, B]))
    j = int(np.argmax(gmm.weights_))  # thành phần lớn ↔ cụm elip A
    cov = gmm.covariances_[j]
    assert cov.shape == (2, 2)
    assert abs(cov[0, 1] - 3.5) < 0.5 and abs(cov[1, 0] - 3.5) < 0.5, \
        f"hiệp phương sai ngoài đường chéo {cov[0, 1]:.2f}, cần ≈ 3.5 (ma trận đầy đủ, không chỉ đường chéo)"
    assert np.allclose(cov, np.cov(A.T, bias=True), atol=0.5)
