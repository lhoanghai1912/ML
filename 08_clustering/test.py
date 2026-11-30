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
