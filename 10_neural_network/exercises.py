"""Module 10 — MLP & Backprop. Chấm bài: python run.py 10

Mạng: X → Linear(W1, b1) → ReLU → Linear(W2, b2) → softmax → cross-entropy (+ L2 trên W1, W2).
"""
import numpy as np


def relu(z):
    """Bài 1a."""
    raise NotImplementedError


def relu_grad(z):
    """Bài 1b. Đạo hàm ReLU theo z: 1 nếu z > 0, ngược lại 0 (kiểu float)."""
    raise NotImplementedError


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def cross_entropy(P, y, eps=1e-12):
    """Bài 2. −mean(log P[i, y_i]). P: (n, K) xác suất, y: (n,) nhãn nguyên."""
    raise NotImplementedError


class MLP:
    """Bài 3–5.

    params: dict {"W1": (d, h), "b1": (h,), "W2": (h, K), "b2": (K,)}
    Khởi tạo He: W ~ N(0, 2/fan_in) dùng rng = default_rng(seed); b = 0.
    """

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
        """Bài 3. Trả về (P, cache). cache chứa những gì backward cần: X, A1 (trước ReLU), H (sau ReLU), P.
        cache là dict (test đọc cache["A1"]).
        """
        raise NotImplementedError

    def loss(self, X, y):
        """Cross-entropy + (l2/2)·(‖W1‖² + ‖W2‖²). Dùng cho gradient checking."""
        P, _ = self.forward(X)
        W1, W2 = self.params["W1"], self.params["W2"]
        return cross_entropy(P, y) + 0.5 * self.l2 * (np.sum(W1 ** 2) + np.sum(W2 ** 2))

    def backward(self, cache, y):
        """Bài 4. Trả về dict grads cùng key và shape với self.params (gồm cả gradient L2)."""
        raise NotImplementedError

    def fit(self, X, y, lr=0.1, epochs=100, batch_size=32):
        """Bài 5. Mini-batch SGD. Mỗi epoch: xáo trộn bằng self.rng.permutation, duyệt batch,
        forward → backward → params[k] -= lr * grads[k].
        Lưu self.loss_history: loss trên toàn bộ X sau mỗi epoch.
        fit phải trả về self (test gọi nối chuỗi, ví dụ MLP(...).fit(X, y).predict(X)).
        """
        raise NotImplementedError

    def predict(self, X):
        """Bài 5b. argmax xác suất."""
        raise NotImplementedError


def sgd_momentum_step(w, grad, v, lr, beta=0.9):
    """Bài 7. Một bước SGD + momentum:
        v ← beta·v + grad
        w ← w − lr·v
    Trả về (w_mới, v_mới). Tạo mảng mới, KHÔNG sửa w, v tại chỗ (không dùng -=, +=).
    """
    raise NotImplementedError


def adam_step(w, grad, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    """Bài 8. Một bước Adam, t là số thứ tự bước (bước đầu t = 1):
        m ← beta1·m + (1 − beta1)·grad
        v ← beta2·v + (1 − beta2)·grad²
        m̂ = m / (1 − beta1^t),  v̂ = v / (1 − beta2^t)      (bias correction)
        w ← w − lr·m̂ / (√v̂ + eps)
    Trả về (w_mới, m_mới, v_mới) — m, v trả về là bản CHƯA hiệu chỉnh.
    Tạo mảng mới, KHÔNG sửa w, m, v tại chỗ.
    """
    raise NotImplementedError
