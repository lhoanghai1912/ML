"""Module 10 — Bài giải mẫu."""
import numpy as np


def relu(z):
    return np.maximum(0.0, z)


def relu_grad(z):
    return (z > 0).astype(float)


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def cross_entropy(P, y, eps=1e-12):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], eps, 1.0))))


class MLP:
    def __init__(self, n_in, n_hidden, n_out, l2=0.0, seed=0):
        rng = np.random.default_rng(seed)
        self.l2 = l2
        self.params = {
            "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),
            "b1": np.zeros(n_hidden),
            "W2": rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_out)),
            "b2": np.zeros(n_out),
        }
        self.rng = rng

    def forward(self, X):
        p = self.params
        A1 = X @ p["W1"] + p["b1"]          # (n, h)
        H = relu(A1)                         # (n, h)
        P = softmax(H @ p["W2"] + p["b2"])  # (n, K)
        return P, {"X": X, "A1": A1, "H": H, "P": P}

    def loss(self, X, y):
        P, _ = self.forward(X)
        W1, W2 = self.params["W1"], self.params["W2"]
        return cross_entropy(P, y) + 0.5 * self.l2 * (np.sum(W1 ** 2) + np.sum(W2 ** 2))

    def backward(self, cache, y):
        p = self.params
        X, A1, H, P = cache["X"], cache["A1"], cache["H"], cache["P"]
        n = len(y)
        dZ = P.copy()
        dZ[np.arange(n), y] -= 1.0            # P − Y_onehot
        dZ /= n
        grads = {
            "W2": H.T @ dZ + self.l2 * p["W2"],
            "b2": dZ.sum(axis=0),
        }
        dA1 = (dZ @ p["W2"].T) * relu_grad(A1)
        grads["W1"] = X.T @ dA1 + self.l2 * p["W1"]
        grads["b1"] = dA1.sum(axis=0)
        return grads

    def fit(self, X, y, lr=0.1, epochs=100, batch_size=32):
        self.loss_history = []
        n = len(X)
        for _ in range(epochs):
            idx = self.rng.permutation(n)
            for start in range(0, n, batch_size):
                b = idx[start:start + batch_size]
                _, cache = self.forward(X[b])
                grads = self.backward(cache, y[b])
                for k in self.params:
                    self.params[k] -= lr * grads[k]
            self.loss_history.append(self.loss(X, y))
        return self

    def predict(self, X):
        return self.forward(X)[0].argmax(axis=1)


def sgd_momentum_step(w, grad, v, lr, beta=0.9):
    v = beta * v + grad
    w = w - lr * v
    return w, v


def adam_step(w, grad, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * grad ** 2
    m_hat = m / (1 - beta1 ** t)  # bias correction: m, v khởi tạo 0 nên bị kéo về 0 ở các bước đầu
    v_hat = v / (1 - beta2 ** t)
    w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
    return w, m, v
