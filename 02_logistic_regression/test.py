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
