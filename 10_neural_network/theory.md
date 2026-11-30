# 10 — Mạng nơ-ron (MLP) & Backpropagation

## 1. Từ logistic regression tới MLP

Logistic regression = 1 nơ-ron: `σ(wᵀx + b)`. Xếp nhiều nơ-ron thành lớp, xếp nhiều lớp chồng lên nhau, chèn hàm kích hoạt phi tuyến giữa các lớp → **Multi-Layer Perceptron**:

```
H = relu(X W1 + b1)        X: (n, d), W1: (d, h)
Z = H W2 + b2              W2: (h, K)
P = softmax(Z)             (n, K)
L = −(1/n) Σ log P[i, yᵢ]  (cross-entropy)
```

Không có phi tuyến, nhiều lớp tuyến tính gộp lại vẫn chỉ là một lớp tuyến tính (`XW1W2 = XW`). **Định lý xấp xỉ phổ quát**: MLP 1 lớp ẩn đủ rộng xấp xỉ được mọi hàm liên tục — nhưng mạng sâu thường hiệu quả hơn nhiều về số tham số.

## 2. Hàm kích hoạt

| Hàm | Công thức | Đạo hàm | Ghi chú |
|---|---|---|---|
| Sigmoid | `1/(1+e^{−z})` | `σ(1−σ)` | Bão hoà → vanishing gradient; dùng ở đầu ra nhị phân |
| Tanh | `tanh z` | `1 − tanh²` | Tâm 0, vẫn bão hoà |
| ReLU | `max(0, z)` | `1[z > 0]` | Mặc định cho lớp ẩn; có thể "chết" (luôn âm) |
| Leaky ReLU / GELU | | | Biến thể khắc phục ReLU chết; GELU dùng trong Transformer |
| Softmax | `e^{z_k}/Σe^{z_j}` | | Đầu ra nhiều lớp |

## 3. Backpropagation = quy tắc chuỗi + tái sử dụng

Đi ngược đồ thị tính toán, mỗi bước nhân gradient đến từ phía sau với đạo hàm cục bộ:

```
dZ  = (P − Y_onehot) / n                 # gradient softmax + cross-entropy (gộp lại rất gọn)
dW2 = Hᵀ dZ              db2 = Σ_rows dZ
dH  = dZ W2ᵀ
dA1 = dH ⊙ 1[A1 > 0]     # A1 = X W1 + b1 (trước ReLU)
dW1 = Xᵀ dA1             db1 = Σ_rows dA1
```

Quy tắc kiểm tra: **gradient của một tham số luôn có cùng shape với tham số đó**.

**Gradient checking**: so gradient backprop với gradient số (sai phân trung tâm) trên mạng nhỏ. Sai số tương đối `‖g_bp − g_num‖ / (‖g_bp‖ + ‖g_num‖)` < 1e-6 là đúng. Luôn làm bước này khi tự cài backprop.

## 4. Khởi tạo trọng số

- Khởi tạo toàn 0 → mọi nơ-ron trong một lớp giống hệt nhau mãi mãi (đối xứng không bị phá) → không học được.
- **He init** (cho ReLU): `W ~ N(0, 2/fan_in)`. **Xavier/Glorot** (cho tanh/sigmoid): `N(0, 1/fan_in)` hoặc `2/(fan_in + fan_out)`. Giữ phương sai kích hoạt ổn định qua các lớp.

## 5. Tối ưu

- Mini-batch SGD: xáo trộn mỗi epoch, chia batch 32–256.
- Momentum, RMSProp, **Adam** (`lr = 1e-3` mặc định tốt).
- Learning rate schedule: giảm dần (step, cosine), warmup.

## 6. Regularization

- L2 / weight decay: cộng `λ‖W‖²` vào loss.
- **Dropout**: khi train, ngẫu nhiên tắt p% nơ-ron; khi test dùng toàn bộ (inverted dropout: chia 1−p lúc train).
- **Early stopping**: dừng khi validation loss ngừng giảm.
- Batch normalization: chuẩn hoá kích hoạt theo batch — huấn luyện nhanh, ổn định hơn.
- Data augmentation (ảnh: lật, cắt, xoay).

## 7. Chẩn đoán huấn luyện

| Triệu chứng | Nguyên nhân khả dĩ |
|---|---|
| Loss = NaN | lr quá lớn, log(0), exp tràn số |
| Loss không giảm | lr quá nhỏ/quá lớn, bug gradient, khởi tạo 0, quên xáo trộn dữ liệu |
| Train tốt, val tệ | Overfit → regularization, thêm dữ liệu |
| Cả hai tệ | Underfit → mạng lớn hơn, train lâu hơn |

Mẹo debug: cho mạng **overfit một batch nhỏ** (10 mẫu) trước. Không làm được → có bug.

## 8. Học tiếp

PyTorch: tự động tính gradient (autograd) thay cho backprop thủ công:

```python
import torch, torch.nn as nn
model = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, K))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss = nn.functional.cross_entropy(model(X), y); opt.zero_grad(); loss.backward(); opt.step()
```

Kiến trúc tiếp theo: CNN (ảnh), RNN/LSTM (chuỗi), Transformer (văn bản, mọi thứ).

---

## Câu hỏi ôn tập

1. Vì sao không khởi tạo trọng số toàn 0?
2. Mạng 10 lớp tuyến tính (không kích hoạt) mạnh hơn 1 lớp tuyến tính không?
3. Vì sao sigmoid ở lớp ẩn gây vanishing gradient?
4. Gradient của softmax + cross-entropy theo logits là gì?
5. Loss train giảm đều nhưng loss val tăng từ epoch 15. Làm gì?

<details><summary>Đáp án</summary>

1. Mọi nơ-ron cùng lớp nhận cùng gradient → luôn giống nhau → mạng tương đương 1 nơ-ron mỗi lớp.
2. Không — tích các ma trận vẫn là một ma trận tuyến tính.
3. σ'(z) ≤ 0.25 và ≈ 0 khi |z| lớn; nhân nhiều lớp → gradient ở lớp đầu tiến về 0.
4. `P − Y_onehot` (chia n nếu loss lấy trung bình).
5. Overfit: early stopping ở ~epoch 15, thêm dropout/weight decay, augmentation, hoặc thêm dữ liệu.
</details>

## Bài tính tay

Một nơ-ron: `z = w·x + b`, `a = σ(z)`, loss `L = −[y log a + (1−y) log(1−a)]`. Cho x = 2, w = 0.5, b = −1, y = 1.

**B1.** Tính z, a, L.

**B2.** Tính ∂L/∂w và ∂L/∂b bằng quy tắc chuỗi. Cập nhật một bước với η = 0.1.

<details><summary>Đáp án</summary>

**B1.** z = 0, a = 0.5, L = −log 0.5 ≈ 0.693.

**B2.** ∂L/∂z = a − y = −0.5. ∂L/∂w = (a − y)·x = −1. ∂L/∂b = −0.5. w ← 0.5 + 0.1 = 0.6, b ← −1 + 0.05 = −0.95.
</details>

## Bài tập lập trình

| Bài | Hàm/Lớp |
|---|---|
| 1 | `relu`, `relu_grad` |
| 2 | `cross_entropy(P, y)` |
| 3 | `MLP.forward` — lưu cache |
| 4 | `MLP.backward` — trả về dict gradient |
| 5 | `MLP.fit` — mini-batch SGD; `predict` |
| 6 | Gradient checking (test tự làm sẵn — code đúng backward là pass) |
