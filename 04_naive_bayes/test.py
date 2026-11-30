import numpy as np


def test_gaussian_nb_vs_sklearn(m):
    from sklearn.datasets import load_wine
    from sklearn.naive_bayes import GaussianNB
    X, y = load_wine(return_X_y=True)
    mine = m.GaussianNB().fit(X, y)
    sk = GaussianNB().fit(X, y)
    assert np.allclose(mine.theta_, sk.theta_)
    assert np.allclose(mine.var_, sk.var_)
    assert np.allclose(mine.log_prior_, np.log(sk.class_prior_))
    assert np.array_equal(mine.predict(X), sk.predict(X))


def test_gaussian_nb_string_labels(m):
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (50, 2)), rng.normal(4, 1, (50, 2))])
    y = np.array(["a"] * 50 + ["b"] * 50)
    pred = m.GaussianNB().fit(X, y).predict(np.array([[0.0, 0.0], [4.0, 4.0]]))
    assert list(pred) == ["a", "b"]


def test_multinomial_hand_example(m):
    X = np.array([[2, 1, 0], [1, 2, 0], [0, 0, 2], [0, 1, 1]])
    y = np.array([1, 1, 0, 0])  # 1 = spam, 0 = ham
    nb = m.MultinomialNB(alpha=1.0).fit(X, y)
    assert np.allclose(np.exp(nb.feature_log_prob_[1]), [4 / 9, 4 / 9, 1 / 9])
    assert np.allclose(np.exp(nb.feature_log_prob_[0]), [1 / 7, 2 / 7, 4 / 7])
    assert nb.predict(np.array([[1, 0, 1]]))[0] == 0, "xem bài tính tay B2"


def test_multinomial_vs_sklearn_text(m):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB
    docs = ["free money now", "win free prize money", "cheap money offer free",
            "meeting at noon", "project meeting notes", "lunch at noon tomorrow",
            "free lunch meeting", "money for project"]
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    X = CountVectorizer().fit_transform(docs).toarray()
    mine = m.MultinomialNB(alpha=0.5).fit(X, y)
    sk = MultinomialNB(alpha=0.5).fit(X, y)
    assert np.allclose(mine.feature_log_prob_, sk.feature_log_prob_)
    assert np.allclose(mine.joint_log_likelihood(X), sk.predict_joint_log_proba(X)
                       if hasattr(sk, "predict_joint_log_proba") else sk._joint_log_likelihood(X))
