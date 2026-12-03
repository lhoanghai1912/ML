# 10 — Mạng nơ-ron (MLP) & Backpropagation

## Học xong module này bạn làm được gì

- Viết lan truyền xuôi của một mạng hai lớp (một lớp ẩn ReLU, lớp ra softmax) và ghi được shape của mọi ma trận.
- Dẫn backpropagation từng bước bằng quy tắc chuỗi, kể cả thành phần L2, và tự kiểm bằng gradient số.
- Hiểu vì sao khởi tạo He, vì sao xáo trộn dữ liệu mỗi epoch, cách đọc `loss_history`.
- Cài một bước Momentum và một bước Adam đúng công thức, không sửa mảng tại chỗ; làm hết 8 bài trong `exercises.py`.

## Cần biết trước

- Module 02: sigmoid, binary cross-entropy, softmax regression và gradient `(P − Y)/n` của nó (module 02, mục 2, 3, 4, 6).
- Module 00: quy tắc chuỗi, đạo hàm theo ma trận (module 00, mục 3); gradient descent, mini-batch (module 00, mục 4); softmax (module 00, mục 5); broadcasting, fancy indexing, sửa tại chỗ (module 00, mục 6).
- Các ô **Nhắc lại** trong bài tóm tắt đúng phần cần dùng.

## Bảng ký hiệu

Chỉ số đếm từ 0 như NumPy: mẫu `i = 0, …, n−1`, lớp `k = 0, …, K−1`. `Pᵢₖ` và `P[i, k]` cùng là ô hàng i, cột k.

| Ký hiệu | Nghĩa | Shape | Trong code |
|---|---|---|---|
| `n` | số mẫu trong một lượt tính: cả tập, hoặc một batch khi `fit` gọi forward, backward theo mini-batch (mục 8) | số | `len(y)` |
| `d`, `h`, `K` | số đặc trưng vào, số nơ-ron ẩn, số lớp | số | `n_in`, `n_hidden`, `n_out` |
| `i`, `j`, `u`, `k` | chỉ số mẫu, đặc trưng, nơ-ron ẩn, lớp | | |
| `X` | ma trận đặc trưng, hàng i là mẫu i | `(n, d)` | `X` |
| `y` | nhãn nguyên, `yᵢ ∈ {0, …, K−1}` | `(n,)` | `y` |
| `Y` | one-hot của y: `Yᵢₖ = 1[yᵢ = k]` | `(n, K)` | |
| `W1`, `b1` | trọng số và bias của lớp ẩn | `(d, h)`, `(h,)` | `params["W1"]`, `params["b1"]` |
| `A1` | giá trị **trước** ReLU: `A1 = XW1 + b1` | `(n, h)` | `cache["A1"]` |
| `H` | giá trị **sau** ReLU, relu áp lên từng ô của A1 | `(n, h)` | `cache["H"]` |
| `W2`, `b2` | trọng số và bias của lớp ra | `(h, K)`, `(K,)` | `params["W2"]`, `params["b2"]` |
| `Z` | điểm của lớp ra (logit): `Z = HW2 + b2` | `(n, K)` | |
| `P` | xác suất: `P = softmax(Z)` theo từng hàng | `(n, K)` | `cache["P"]` |
| `ŷ` | nhãn dự đoán, `ŷᵢ = argmaxₖ Pᵢₖ` | `(n,)` | `predict(X)` |
| `L` | cross-entropy trung bình | số | `cross_entropy(P, y)` |
| `λ`, `J` | hệ số L2; hàm mục tiêu `J = L + (λ/2)(‖W1‖² + ‖W2‖²)` | số | `l2`, `loss(X, y)` |
| `‖W‖²` | tổng bình phương **mọi** phần tử của ma trận W | số | `np.sum(W ** 2)` |
| `dW1`, `db1`, … | gradient `∂J/∂W1`, `∂J/∂b1`, …; luôn cùng shape với biến | như biến | `grads["W1"]`, … |
| `⊙` | nhân từng phần tử của hai mảng cùng shape (tích Hadamard) | | `*` |
| `1[A]` | hàm chỉ thị: 1 nếu A đúng, 0 nếu sai; với mảng thì tính từng phần tử | | |
| `relu(z)` | `max(0, z)` tính từng phần tử | như z | `relu(z)` |
| `σ(z)` | sigmoid `1/(1 + e^{−z})`, chỉ dùng với nghĩa này | như z | |
| `η` | learning rate | số | `lr` |
| `B` | số mẫu tối đa của một batch | số | `batch_size` |
| `fan_in` | số đầu vào của mỗi nơ-ron trong một lớp (số hàng của ma trận trọng số) | số | `n_in`, `n_hidden` |
| `w`, `g` | (mục 9–10) một mảng tham số bất kỳ và gradient của nó | cùng shape | `w`, `grad` |
| `β`, `v` | (mục 9) hệ số nhớ và "vận tốc" của Momentum | số, như w | `beta`, `v` |
| `β₁`, `β₂`, `m`, `v`, `t`, `ε` | (mục 10) tham số của Adam, `t` là số thứ tự bước | | `beta1`, `beta2`, `m`, `v`, `t`, `eps` |
| `ε_clip` | ngưỡng kẹp xác suất trong cross-entropy, `10⁻¹²` | số | `eps` của `cross_entropy` |
| `δ` | bước nhích khi tính gradient số | số | |

Chữ `v` ở mục 9 và mục 10 mang hai nghĩa khác nhau để giữ đúng tên tham số của bài 7 và bài 8; hai mục tách riêng. `eps` trong code có ba vai trò, nên bài viết riêng thành `ε_clip`, `ε`, `δ`.

## Mục lục

1. Từ logistic regression tới MLP
2. Hàm kích hoạt
3. Lan truyền xuôi
4. Hàm mất mát cross-entropy
5. Backpropagation = quy tắc chuỗi + tái sử dụng
6. Kiểm gradient bằng sai phân
7. Khởi tạo trọng số
8. Huấn luyện bằng mini-batch SGD
9. Momentum
10. Adam
11. Regularization
12. Chẩn đoán huấn luyện
13. Khi nào dùng MLP
14. Lỗi hay gặp
15. scikit-learn
16. Học tiếp: PyTorch

Cuối file: câu hỏi ôn tập, bài tính tay, bảng bài tập lập trình.

---

## 1. Từ logistic regression tới MLP

### 1.1. Một nơ-ron

Logistic regression = 1 nơ-ron: `σ(wᵀx + b)`, với x là một mẫu, w và b là trọng số và bias như ở module 02. Một **nơ-ron** nhận vector đầu vào x, tính tổng có trọng số `wᵀx + b`, rồi cho qua một **hàm kích hoạt** (activation) như sigmoid. Softmax regression (module 02, mục 6) là K nơ-ron đặt cạnh nhau, cùng đọc x, mỗi nơ-ron cho điểm của một lớp, rồi softmax biến K điểm thành K xác suất. Cả hai chỉ vẽ được ranh giới quyết định tuyến tính.

### 1.2. Lớp và mạng hai lớp

Xếp nhiều nơ-ron thành lớp, xếp nhiều lớp chồng lên nhau, chèn hàm kích hoạt phi tuyến giữa các lớp → **Multi-Layer Perceptron**:

```
H = relu(X W1 + b1)        X: (n, d), W1: (d, h)
Z = H W2 + b2              W2: (h, K)
P = softmax(Z)             (n, K)
L = −(1/n) Σ log P[i, yᵢ]  (cross-entropy)
```

Đọc từ trên xuống: lớp thứ nhất (**lớp ẩn**, hidden layer) có h nơ-ron, mỗi nơ-ron u đọc cả d đặc trưng qua cột u của W1; ReLU (mục 2) giữ phần dương. Lớp thứ hai (**lớp ra**) là softmax regression nhưng đọc H thay vì X. Như vậy lớp ẩn tự học ra h đặc trưng mới từ dữ liệu, còn lớp ra phân loại trên các đặc trưng đó. Mục 3 viết lại khối trên với tên `A1` cho giá trị trước ReLU, vì backprop cần nó.

```
   X (n, d)  ──@W1, +b1──►  A1 (n, h)  ──relu──►  H (n, h)  ──@W2, +b2──►  Z (n, K)  ──softmax──►  P (n, K)
                lớp ẩn                                          lớp ra
```

Số tham số là `d·h + h + h·K + K`. Với bài `load_digits` trong `test.py` (d = 64, h = 64, K = 10): `4096 + 64 + 640 + 10 = 4810` tham số.

### 1.3. Vì sao cần hàm kích hoạt phi tuyến

Không có phi tuyến, nhiều lớp tuyến tính gộp lại vẫn chỉ là một lớp tuyến tính (`XW1W2 = XW`). Kể cả bias: `(XW1 + b1)W2 + b2 = X(W1W2) + (b1W2 + b2)`, vẫn có dạng `XW + b` với `W = W1W2` shape `(d, K)`. Mười lớp tuyến tính chồng lên nhau không vẽ được gì hơn một lớp.

**Ví dụ XOR.** Bốn điểm `(0, 0), (1, 1)` thuộc lớp 0 và `(0, 1), (1, 0)` thuộc lớp 1 không tách được bằng một đường thẳng. Hai nơ-ron ReLU chọn tay làm được:

```
h₀ = relu(x₀ + x₁)          h₁ = relu(x₀ + x₁ − 1)          đầu ra = h₀ − 2·h₁

x = (0, 0):  h = (0, 0)  →  0
x = (0, 1):  h = (1, 0)  →  1
x = (1, 0):  h = (1, 0)  →  1
x = (1, 1):  h = (2, 1)  →  2 − 2 = 0
```

ReLU "bẻ gãy" đường thẳng tại `x₀ + x₁ = 1`, nên đầu ra tăng rồi giảm theo `x₀ + x₁`, điều mà hàm tuyến tính không làm được. Huấn luyện là để mạng tự tìm các trọng số như vậy.

**Định lý xấp xỉ phổ quát**: MLP 1 lớp ẩn đủ rộng xấp xỉ được mọi hàm liên tục — nhưng mạng sâu thường hiệu quả hơn nhiều về số tham số.

Điều kiện của định lý: hàm cần xấp xỉ liên tục trên một miền **đóng và bị chặn**, hàm kích hoạt không phải đa thức (ReLU, sigmoid, tanh đều thoả), sai số cho phép là số dương bất kỳ. Định lý chỉ nói **tồn tại** bộ trọng số tốt; nó không nói h cần bao nhiêu, cũng không hứa gradient descent tìm ra nó.

## 2. Hàm kích hoạt

### 2.1. Các hàm hay gặp

| Hàm | Công thức | Đạo hàm | Ghi chú |
|---|---|---|---|
| Sigmoid | `1/(1+e^{−z})` | `σ(1−σ)` | Bão hoà → vanishing gradient; dùng ở đầu ra nhị phân |
| Tanh | `tanh z` | `1 − tanh²` | Tâm 0, vẫn bão hoà |
| ReLU | `max(0, z)` | `1[z > 0]` | Mặc định cho lớp ẩn; có thể "chết" (luôn âm) |
| Leaky ReLU / GELU | | | Biến thể khắc phục ReLU chết; GELU dùng trong Transformer |
| Softmax | `e^{z_k}/Σe^{z_j}` | | Đầu ra nhiều lớp |

Trong bảng, `σ(1−σ)` viết tắt `σ(z)(1 − σ(z))` (dẫn ở module 00, mục 3), `1 − tanh²` viết tắt `1 − tanh²(z)`. Ở dòng softmax, `z_k`, `z_j` là các thành phần của vector điểm một mẫu, j chạy qua K lớp (chữ j ở đây không phải chỉ số đặc trưng). Hai dòng để trống công thức: **Leaky ReLU** là `z` khi `z > 0` và `0.01·z` khi `z ≤ 0`, nên đạo hàm phía âm bằng 0.01 thay vì 0; **GELU** là `z·Φ(z)` với Φ là hàm phân phối tích luỹ của phân phối chuẩn, một phiên bản "mềm" của ReLU.

**Bão hoà** nghĩa là khi |z| lớn, hàm gần như phẳng nên đạo hàm gần 0: `σ′(5) ≈ 0.0066`, `1 − tanh²(5) ≈ 0.00018`. Backprop nhân các đạo hàm này qua từng lớp (mục 5), nên vài lớp bão hoà liên tiếp làm gradient ở các lớp đầu gần bằng 0: hiện tượng **vanishing gradient**. ReLU có đạo hàm đúng bằng 1 ở mọi z > 0, nên không bão hoà phía dương.

**ReLU chết.** Nếu một nơ-ron ẩn có `A1` âm với **mọi** mẫu (ví dụ bias bị đẩy rất âm sau một bước quá lớn), đầu ra và đạo hàm của nó luôn bằng 0, nên nó không bao giờ được cập nhật nữa. Leaky ReLU tránh được điều này.

### 2.2. ReLU và đạo hàm của nó (bài 1)

```
relu(z) = max(0, z)                    relu′(z) = 1 nếu z > 0,  0 nếu z < 0
```

Tại `z = 0` đồ thị gãy góc, đạo hàm không tồn tại; mọi số trong `[0, 1]` đều là một **sub-gradient** hợp lệ. Bài 1 chốt quy ước theo docstring: `relu_grad(0) = 0`, tức **chỉ** `z > 0` cho 1. Với dữ liệu thực, `A1` đúng bằng 0 hầu như không xảy ra nên quy ước này không ảnh hưởng huấn luyện; nó chỉ cần nhất quán để chấm bài.

Quy ước của bài 1: cả hai hàm tính **từng phần tử**, trả mảng cùng shape với z. `relu_grad` trả kiểu **float** (docstring) chứ không phải mảng bool: kết quả sẽ được nhân với ma trận số thực ở backprop (mục 5.4), và mảng bool dễ gây bẫy, ví dụ phép trừ hai mảng bool báo `TypeError`. `test.py` thử `z = [−2, 0, 3]` và đòi `relu = [0, 0, 3]`, `relu_grad = [0, 0, 1]`. Ví dụ khác: `z = [−0.5, 2, 0]` cho `relu = [0, 2, 0]`, `relu_grad = [0, 1, 0]`.

### 2.3. Softmax ở lớp ra

> **Nhắc lại — softmax** (chi tiết: module 00, mục 5; module 02, mục 6). Với vector điểm z của một mẫu, `softmax(z)ₖ = exp(zₖ)/Σₘ exp(zₘ)`, m chạy qua K lớp. Kết quả dương, tổng bằng 1, giữ thứ tự. Trừ đi `max(z)` trước khi lấy `exp` không đổi kết quả nhưng tránh tràn số.

Hàm `softmax(Z)` trong `exercises.py` đã viết sẵn: nó áp softmax cho **từng hàng** của Z `(n, K)`, trừ max của từng hàng với `keepdims=True` để broadcasting đúng trục. Bạn chỉ gọi lại, không cần sửa.

## 3. Lan truyền xuôi (bài 3)

### 3.1. Công thức và shape từng bước

**Lan truyền xuôi** (forward pass) là tính từ X tới P theo đúng thứ tự trong hình ở mục 1.2. Viết đủ, kèm shape:

```
A1 = X W1 + b1        (n, d) @ (d, h) = (n, h);   + b1 (h,) cộng vào từng hàng
H  = relu(A1)         (n, h)                      từng phần tử
Z  = H W2 + b2        (n, h) @ (h, K) = (n, K);   + b2 (K,) cộng vào từng hàng
P  = softmax(Z)       (n, K)                      từng hàng, mỗi hàng tổng bằng 1
```

Cộng `(n, h)` với `(h,)` dùng **broadcasting** (module 00, mục 6): NumPy coi b1 như hàng `(1, h)` rồi chép xuống n hàng, nên mọi mẫu được cộng cùng một bias. Bẫy: nếu lỡ lưu bias thành cột `(h, 1)`, phép cộng `(n, h) + (h, 1)` báo lỗi khi `n ≠ h`, nhưng khi `n = h` thì **chạy mà không báo lỗi** và cho ma trận sai. Giữ bias là mảng một chiều như `__init__` đã tạo.

### 3.2. Ví dụ số

Mạng nhỏ d = 2, h = 2, K = 2, hai mẫu (mục 5.6 và mục 6 dùng lại ví dụ này):

```
X = [[1,  2],      y = [1, 0]       W1 = [[1.0, −1.0],     b1 = [0, −0.5]
     [3, −1]]                             [0.5,  1.0]]
                                    W2 = [[ 1, −1],        b2 = [0, 0]
                                          [−1,  1]]
```

```
A1 = X W1 + b1 = [[2.0,  0.5],          mẫu 0: [1·1 + 2·0.5,  1·(−1) + 2·1] + [0, −0.5]
                  [2.5, −4.5]]          mẫu 1: [3·1 − 1·0.5,  3·(−1) − 1·1] + [0, −0.5]
H  = relu(A1)  = [[2.0,  0.5],
                  [2.5,  0.0]]          nơ-ron ẩn 1 tắt ở mẫu 1
Z  = H W2 + b2 = [[1.5, −1.5],
                  [2.5, −2.5]]
P  = softmax(Z) ≈ [[0.9526, 0.0474],
                   [0.9933, 0.0067]]
```

Với K = 2, `softmax([a, c])₀ = σ(a − c)` (module 02, mục 6), nên `P₀₀ = σ(3) ≈ 0.9526` và `P₁₀ = σ(5) ≈ 0.9933`. Mẫu 0 (nhãn 1) bị đoán sai và rất chắc, nên phần lớn loss đến từ nó (mục 4).

### 3.3. Quy ước bài 3: `forward` và `cache`

`forward(X)` trả về một cặp `(P, cache)`. **Cache** là bộ nhớ tạm giữ các giá trị trung gian mà backward sẽ cần, để khỏi tính lại. Theo docstring, `cache` là một **dict** chứa `X`, `A1` (trước ReLU), `H` (sau ReLU) và `P`; `test.py` đọc `cache["A1"]` và đòi shape `(n, n_hidden)`, nên các khoá phải đúng tên chuỗi `"A1"` (chữ A hoa). Test cũng đòi `P` shape `(n, K)` và mỗi hàng có tổng bằng 1.

Một quy ước ngầm do bài kiểm gradient (mục 6) đặt ra: `forward` phải đọc trọng số từ `self.params` **mỗi lần gọi**. Test nhích từng phần tử của các mảng trong `net.params` rồi gọi `net.loss`, hàm này gọi lại `forward`; nếu bạn chép W1 ra một thuộc tính khác lúc khởi tạo và `forward` đọc bản chép đó, gradient số sẽ bằng 0 và test báo sai.

## 4. Hàm mất mát cross-entropy (bài 2)

### 4.1. Nhắc lại và trực giác

> **Nhắc lại — cross-entropy** (chi tiết: module 02, mục 3 và 6). Loss của mẫu i là `−log` của xác suất mô hình gán cho **nhãn đúng**: `ℓᵢ = −log P_{i, yᵢ}`. Đoán đúng và chắc gần như không mất gì (`−log 0.99 ≈ 0.01`), đoán 50/50 mất `log 2 ≈ 0.69`, đoán sai mà chắc bị phạt rất nặng. Viết bằng one-hot: `ℓᵢ = −Σₖ Yᵢₖ log Pᵢₖ`, vì chỉ số hạng của lớp đúng khác 0.

```
L = −(1/n) Σᵢ log P_{i, yᵢ}
```

Ví dụ mục 3.2: mẫu 0 có nhãn 1 nên lấy `P₀₁ ≈ 0.0474`, mẫu 1 có nhãn 0 nên lấy `P₁₀ ≈ 0.9933`:

```
L = (−log 0.0474 − log 0.9933) / 2 ≈ (3.0486 + 0.0067) / 2 ≈ 1.5277
```

(các số tính từ P chưa làm tròn). Mốc so sánh: mạng luôn đoán đều `1/K` cho mọi lớp có `L = log K` (K = 2: 0.6931; K = 10: 2.3026).

### 4.2. Quy ước bài 2: chọn xác suất của lớp đúng, kẹp, lấy trung bình

`cross_entropy(P, y, eps)` nhận P `(n, K)` và nhãn nguyên y `(n,)`, trả về **một số**: trung bình (chia n, không phải tổng) của `−log`.

- **Chọn đúng một ô mỗi hàng.** Với mỗi i cần đúng ô `(i, yᵢ)`, tức một vector n phần tử. Đây là **fancy indexing** với hai mảng chỉ số đi cặp với nhau, một cho hàng và một cho cột (module 00, mục 6). Bẫy: `P[:, y]` lấy **cả cột** `yᵢ` cho mọi hàng, ra ma trận `(n, n)`; lấy trung bình của nó vẫn ra một số nên **không báo lỗi** nhưng sai.
- **Kẹp trước khi lấy log.** Nếu `P_{i, yᵢ} = 0` (softmax làm tròn về 0 khi mô hình rất chắc vào lớp khác), `log 0 = −inf` và loss thành `inf`. Kẹp xác suất đã chọn vào `[ε_clip, 1]` với `ε_clip = 10⁻¹²` (tham số `eps`): mẫu sai hoàn toàn bị tính `−log(10⁻¹²) ≈ 27.63`, lớn nhưng hữu hạn. Với xác suất bình thường, kẹp không đổi kết quả.

Ví dụ: `P = [[0.2, 0.5, 0.3], [0.6, 0.3, 0.1]]`, `y = [1, 0]` chọn ra `[0.5, 0.6]`, nên `L = (0.6931 + 0.5108)/2 ≈ 0.6020`. `test.py` kiểm một ví dụ tương tự với `y = [0, 2]`.

### 4.3. Hàm mục tiêu có L2

Bài này phạt bình phương trọng số (không phạt bias), giống Ridge (module 01, mục 8):

```
J = L + (λ/2)·(‖W1‖² + ‖W2‖²)          ‖W‖² = Σ (mọi phần tử của W)²
```

Phương thức `loss(X, y)` trong `exercises.py` đã viết sẵn đúng công thức này (tham số `l2` là λ). Hệ số ½ để đạo hàm gọn: `∂/∂W [(λ/2)‖W‖²] = λW` (mục 5.5). Bias không bị phạt vì nó chỉ dịch điểm của cả lớp, không làm mô hình "uốn" theo nhiễu. Bài kiểm gradient so backward với gradient số **của J**, nên backward phải có thành phần L2.

## 5. Backpropagation = quy tắc chuỗi + tái sử dụng (bài 4)

### 5.1. Ý tưởng

Gradient descent cần đạo hàm của J theo **mọi** tham số: `dW1, db1, dW2, db2`. **Backpropagation** (lan truyền ngược) tính chúng bằng quy tắc chuỗi, đi ngược sơ đồ mục 1.2 từ J về X. "Tái sử dụng" nghĩa là mỗi gradient trung gian (như `dZ`, `dA1`) chỉ tính một lần rồi dùng cho mọi tham số đứng trước nó.

> **Nhắc lại — quy tắc chuỗi và đạo hàm theo ma trận** (chi tiết: module 00, mục 3). Gradient luôn cùng shape với biến. Nếu `Z = XW` và đã biết `G = ∂L/∂Z` thì `∂L/∂W = XᵀG` và `∂L/∂X = GWᵀ`: chỉ một cách ghép shape cho ra đúng shape của W (hoặc của X).

Tóm tắt cả quá trình (bản gốc của module):

Đi ngược đồ thị tính toán, mỗi bước nhân gradient đến từ phía sau với đạo hàm cục bộ:

```
dZ  = (P − Y_onehot) / n                 # gradient softmax + cross-entropy (gộp lại rất gọn)
dW2 = Hᵀ dZ              db2 = Σ_rows dZ
dH  = dZ W2ᵀ
dA1 = dH ⊙ 1[A1 > 0]     # A1 = X W1 + b1 (trước ReLU)
dW1 = Xᵀ dA1             db1 = Σ_rows dA1
```

`Y_onehot` là ma trận Y trong bảng ký hiệu, `Σ_rows` là cộng theo các hàng (cộng dồn n mẫu, `axis=0`). Khối trên chưa có thành phần L2; mục 5.5 bổ sung. Các mục 5.2–5.5 dẫn từng dòng.

### 5.2. Lớp ra: `dZ = (P − Y)/n`

Module 02 đã dẫn (module 02, mục 6) cho **một** mẫu với vector điểm z và nhãn đúng y: `∂(−log softmax(z)_y)/∂zₖ = softmax(z)ₖ − 1[k = y]`. Gói gọn: xác suất dự đoán trừ one-hot. Với n mẫu, `L = (1/n) Σᵢ ℓᵢ` và hàng `Zᵢ` chỉ ảnh hưởng tới ℓᵢ, nên:

```
∂J/∂Zᵢₖ = (1/n)·(Pᵢₖ − Yᵢₖ)          ⇒   dZ = (P − Y)/n          shape (n, K)
```

Thành phần L2 không chứa Z nên không góp gì ở đây. Hệ số `1/n` đến từ việc L lấy **trung bình**; quên nó thì mọi gradient lớn gấp n lần. Mỗi hàng của `P − Y` có tổng bằng 0 vì P và Y đều có tổng hàng bằng 1.

Ví dụ mục 3.2 (n = 2, `Y = [[0, 1], [1, 0]]`):

```
P − Y ≈ [[0.9526, −0.9526],          dZ = (P − Y)/2 ≈ [[ 0.4763, −0.4763],
         [−0.0067, 0.0067]]                              [−0.0033,  0.0033]]
```

### 5.3. Lớp tuyến tính thứ hai: `dW2`, `db2`, `dH`

`Z = HW2 + b2`, viết từng ô (u chạy qua h nơ-ron ẩn):

```
Zᵢₖ = Σᵤ Hᵢᵤ W2ᵤₖ + b2ₖ
```

- **dW2.** Ô `W2ᵤₖ` có mặt trong `Zᵢₖ` của **mọi** mẫu i, với hệ số `Hᵢᵤ`. Cộng các đóng góp: `∂J/∂W2ᵤₖ = Σᵢ dZᵢₖ·Hᵢᵤ = (HᵀdZ)ᵤₖ`. Vậy `dW2 = HᵀdZ`, shape `(h, n) @ (n, K) = (h, K)` ✓ cùng shape với W2.
- **db2.** `b2ₖ` được cộng (qua broadcasting) vào `Zᵢₖ` của mọi i với hệ số 1, nên `db2ₖ = Σᵢ dZᵢₖ`: cộng dZ theo các hàng, shape `(K,)` ✓. Quy tắc chung: tham số nào được broadcast ra n hàng ở chiều xuôi thì gradient của nó được **cộng lại** theo n hàng ở chiều ngược.
- **dH.** Ô `Hᵢᵤ` có mặt trong mọi `Zᵢₖ` của cùng mẫu i (k chạy qua K lớp), với hệ số `W2ᵤₖ`: `∂J/∂Hᵢᵤ = Σₖ dZᵢₖ·W2ᵤₖ = (dZ W2ᵀ)ᵢᵤ`. Vậy `dH = dZ W2ᵀ`, shape `(n, K) @ (K, h) = (n, h)` ✓.

**Quy tắc chuyển vị.** Muốn gradient theo trọng số: nhân **chuyển vị của đầu vào** vào **bên trái** dZ. Muốn gradient theo đầu vào: nhân dZ với **chuyển vị của trọng số** ở **bên phải**. Viết shape ra giấy là thấy chỉ một cách ghép hợp lệ; nếu lỡ ghép `dZ Hᵀ` thì shape `(n, K) @ (h, n)` báo lỗi ngay (trừ khi K = h, khi đó ra sai shape).

### 5.4. Qua ReLU: `dA1`

ReLU tính **từng phần tử**: `Hᵢᵤ = max(0, A1ᵢᵤ)` chỉ phụ thuộc `A1ᵢᵤ`. Quy tắc chuỗi cho một ô:

```
∂J/∂A1ᵢᵤ = ∂J/∂Hᵢᵤ · relu′(A1ᵢᵤ)          ⇒   dA1 = dH ⊙ 1[A1 > 0]          shape (n, h)
```

Đây là phép nhân **từng phần tử** (⊙, toán tử `*` của NumPy), không phải nhân ma trận: hai mảng cùng shape `(n, h)`. Gradient chỉ đi qua những ô mà nơ-ron đang bật (`A1 > 0`); ô bị ReLU tắt chặn gradient hoàn toàn. Dùng `1[H > 0]` cũng ra cùng mặt nạ (vì `H > 0` đúng khi và chỉ khi `A1 > 0`), nhưng docstring đã cho `cache` giữ `A1` và bài 1 tính đạo hàm theo nó.

Nếu thay ReLU bằng sigmoid, dòng này thành `dH ⊙ σ(A1)(1 − σ(A1))`, mà mỗi thừa số không quá 0.25: qua nhiều lớp, gradient bị nhân với các số ≤ 0.25 liên tiếp, đó là vanishing gradient của mục 2.1.

### 5.5. Lớp tuyến tính thứ nhất và thành phần L2

`A1 = XW1 + b1` có cùng dạng với mục 5.3 (X thay H, dA1 thay dZ):

```
dW1 = Xᵀ dA1        (d, n) @ (n, h) = (d, h)   ✓
db1 = Σᵢ dA1ᵢ       cộng theo hàng,  (h,)       ✓
```

Không cần `dX` vì X là dữ liệu, không phải tham số.

**Thành phần L2.** Ở mục 4.3, J có thêm `(λ/2)(‖W1‖² + ‖W2‖²)`. Đạo hàm của `(λ/2)Σ W²` theo một ô W là `λ·W` của ô đó, nên:

```
dW1 (đầy đủ) = Xᵀ dA1 + λ·W1          dW2 (đầy đủ) = Hᵀ dZ + λ·W2          db1, db2: không đổi
```

Nếu loss viết `λ‖W‖²` (không có ½) thì thành phần thêm là `2λW`; bài này dùng `(l2/2)‖W‖²` nên là `λW`. Quên thành phần này thì gradient chỉ đúng khi `l2 = 0`, và bài kiểm gradient (dùng `l2 = 0.1`) sẽ báo sai.

**Bảng shape tổng hợp** (gradient nào cũng cùng shape với biến của nó):

| Gradient | Công thức | Shape |
|---|---|---|
| `dZ` | `(P − Y)/n` | `(n, K)` |
| `dW2` | `HᵀdZ + λW2` | `(h, K)` |
| `db2` | tổng theo hàng của dZ | `(K,)` |
| `dH` | `dZ W2ᵀ` | `(n, h)` |
| `dA1` | `dH ⊙ 1[A1 > 0]` | `(n, h)` |
| `dW1` | `XᵀdA1 + λW1` | `(d, h)` |
| `db1` | tổng theo hàng của dA1 | `(h,)` |

### 5.6. Ví dụ số trọn một vòng

Tiếp ví dụ mục 3.2, trước hết với λ = 0. `dZ` đã có ở mục 5.2.

```
dW2 = HᵀdZ:   Hᵀ = [[2.0, 2.5],      dW2 ≈ [[0.9442, −0.9442],      hàng 0 = 2·dZ₀ + 2.5·dZ₁
                    [0.5, 0.0]]              [0.2381, −0.2381]]      hàng 1 = 0.5·dZ₀
db2 ≈ [0.4729, −0.4729]                                              (dZ₀ + dZ₁)
dH = dZ W2ᵀ ≈ [[ 0.9526, −0.9526],
               [−0.0067,  0.0067]]
1[A1 > 0] = [[1, 1],                 dA1 ≈ [[ 0.9526, −0.9526],
             [1, 0]]                         [−0.0067,  0.0000]]     ô (1, 1) bị ReLU chặn
dW1 = XᵀdA1:  Xᵀ = [[1,  3],         dW1 ≈ [[0.9325, −0.9526],
                    [2, −1]]                 [1.9118, −1.9051]]
db1 ≈ [0.9459, −0.9526]
```

(dZ₀, dZ₁ là hai hàng của dZ; các số được tính từ giá trị chưa làm tròn.) Với λ = 0.1, cộng thêm `0.1·W1` và `0.1·W2`:

```
dW1 ≈ [[1.0325, −1.0526],            dW2 ≈ [[1.0442, −1.0442],
       [1.9618, −1.8051]]                   [0.1381, −0.1381]]
```

Đọc kết quả: cột 0 của dW1 dương nên GD giảm trọng số vào nơ-ron ẩn 0, nơ-ron đang đẩy về lớp 0 (hàng 0 của W2 là `[1, −1]`) trong khi mẫu 0 có nhãn 1. Gradient chủ yếu đến từ mẫu bị đoán sai.

### 5.7. Quy ước bài 4 và chi phí tính toán

`backward(cache, y)` trả về một **dict** có **cùng khoá** (`"W1"`, `"b1"`, `"W2"`, `"b2"`) và **cùng shape** với `self.params`, gồm cả thành phần L2 (docstring). Số n trong `dZ = (P − Y)/n` là số mẫu có trong `cache`, tức `len(y)`; khi gọi từ `fit` đó là cỡ batch chứ không phải cỡ cả tập (mục 8.1). Đừng sửa tại chỗ các mảng nằm trong `cache` (như P): nếu muốn biến đổi P thành dZ bằng phép gán từng ô, làm trên bản sao (module 00, mục 6).

Chi phí: backward tốn khoảng gấp đôi forward, **bất kể** số tham số. Gradient số (mục 6) cần 2 lần forward cho **mỗi** tham số: 9620 lần cho mạng 4810 tham số của bài `load_digits`. Vì vậy backprop dùng để huấn luyện, gradient số chỉ để kiểm.

## 6. Kiểm gradient bằng sai phân (bài 6)

Quy tắc kiểm tra: **gradient của một tham số luôn có cùng shape với tham số đó**.

**Gradient checking**: so gradient backprop với gradient số (sai phân trung tâm) trên mạng nhỏ. Sai số tương đối `‖g_bp − g_num‖ / (‖g_bp‖ + ‖g_num‖)` < 1e-6 là đúng. Luôn làm bước này khi tự cài backprop.

> **Nhắc lại — gradient số** (chi tiết: module 00, mục 3). Để xấp xỉ đạo hàm theo một ô θ của một tham số: nhích ô đó lên δ, tính J; nhích xuống δ, tính J; lấy `(J(θ + δ) − J(θ − δ)) / (2δ)`, sai số cỡ δ². Làm lần lượt cho từng ô, nhớ trả ô về giá trị cũ sau mỗi lần nhích.

Ở đây `g_bp` là gradient từ backprop, `g_num` là gradient số, `‖·‖` là căn của tổng bình phương mọi phần tử. Chia cho `‖g_bp‖ + ‖g_num‖` để sai số không phụ thuộc thang đo của gradient. Ngưỡng `1e-6` ở câu trên là mốc kinh nghiệm cho phép tính float64 trên mạng nhỏ; `test.py` dùng ngưỡng nới hơn là `1e-5`.

**Bài 6 không có hàm để viết**: `test_gradient_check` tự làm toàn bộ việc này trên một mạng `MLP(4, 5, 3, l2=0.1, seed=2)` với 6 mẫu, `δ = 1e-6`, cho từng khoá của `params`: kiểm shape của gradient trước, rồi so từng ô với gradient số của `net.loss` (hàm J có L2). Backward đúng thì test qua. Test sửa trực tiếp các ô trong `net.params` rồi trả lại, vì vậy cần quy ước của mục 3.3.

Trên ví dụ mục 3.2 với λ = 0.1 và δ = 10⁻⁶, sai số tương đối của dW1 với một số lỗi hay gặp:

| Cài đặt backward | Sai số tương đối của dW1 |
|---|---|
| đúng | dưới 1e-9 |
| quên thành phần `λW1` | ≈ 0.030 |
| quên chia n (n = 2) | ≈ 0.33 |
| quên nhân mặt nạ `1[A1 > 0]` | ≈ 0.0035 |

Lỗi có thể rất nhỏ (như mặt nạ ReLU, ở đây chỉ một ô bị tắt) nhưng vẫn lớn hơn ngưỡng `1e-5` của test hàng trăm lần, nên phép kiểm phân biệt rõ đúng và sai.

**Điểm gãy của ReLU.** Nếu một ô `A1` cách 0 chưa tới δ, phép nhích làm nó đổi dấu và gradient số lệch khỏi backprop dù backprop đúng. Với dữ liệu ngẫu nhiên điều này rất hiếm; nếu gặp, đổi seed hoặc giảm δ.

## 7. Khởi tạo trọng số

### 7.1. Vì sao không khởi tạo bằng 0

- Khởi tạo toàn 0 → mọi nơ-ron trong một lớp giống hệt nhau mãi mãi (đối xứng không bị phá) → không học được.

Nếu mọi cột của W1 bằng nhau thì mọi nơ-ron ẩn tính cùng giá trị và nhận cùng gradient (mục 5.3–5.5), nên mãi bằng nhau. Riêng trường hợp W1 = 0, b1 = 0 với ReLU còn tệ hơn: `A1 = 0` nên `H = 0` và mặt nạ `1[A1 > 0] = 0`, khiến `dW1`, `db1`, `dW2` đều bằng 0, chỉ b2 học được. Khởi tạo **ngẫu nhiên** phá thế đối xứng; bias thì để 0 được vì trọng số đã khác nhau.

### 7.2. Khởi tạo He

- **He init** (cho ReLU): `W ~ N(0, 2/fan_in)`. **Xavier/Glorot** (cho tanh/sigmoid): `N(0, 1/fan_in)` hoặc `2/(fan_in + fan_out)`. Giữ phương sai kích hoạt ổn định qua các lớp.

Ký hiệu `N(0, s²)` là phân phối chuẩn trung bình 0, **phương sai** s². Chú thích dòng trên: `N(0, 1/fan_in)` đúng ra mang tên khởi tạo **LeCun**; Glorot đề xuất phương sai `2/(fan_in + fan_out)`, với `fan_out` là số nơ-ron của lớp. Cả hai cùng ý tưởng.

**Vì sao là 2/fan_in.** Xét một nơ-ron ẩn: `z = Σ wᵣ·xᵣ` với fan_in số hạng, các wᵣ độc lập, trung bình 0, phương sai `Var(w)`, độc lập với đầu vào xᵣ. Khi đó `Var(z) = fan_in · Var(w) · E[x²]` (chấp nhận, không chứng minh). Nếu z đối xứng quanh 0 thì ReLU giữ đúng một nửa: `E[relu(z)²] = Var(z)/2`. Muốn `E[relu(z)²]` của lớp sau bằng `E[x²]` của lớp trước thì `fan_in · Var(w) / 2 = 1`, tức `Var(w) = 2/fan_in`. Lớn hơn thì giá trị phóng to theo cấp số nhân qua các lớp, nhỏ hơn thì teo về 0.

**Bẫy NumPy.** `rng.normal(loc, scale, size)` nhận **độ lệch chuẩn** `scale`, không phải phương sai, nên phương sai `2/fan_in` ứng với `scale = √(2/fan_in)`. `__init__` của bài đã viết sẵn đúng như vậy, với `fan_in = n_in` cho W1 và `fan_in = n_hidden` cho W2.

Khối dưới cho dữ liệu đi qua 10 lớp ReLU 256 nơ-ron với ba mức độ lệch chuẩn:

```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(size=(1000, 256))                 # 1000 mẫu, 256 đặc trưng, E[x²] ≈ 1
scales = {"std 0.01": 0.01, "std √(1/256)": np.sqrt(1 / 256), "He: std √(2/256)": np.sqrt(2 / 256)}
for name, std in scales.items():
    a = x
    for layer in range(10):                      # 10 lớp ẩn ReLU, mỗi lớp 256 nơ-ron
        W = rng.normal(0, std, size=(256, 256))  # đối số thứ hai của rng.normal là độ lệch chuẩn
        a = np.maximum(0, a @ W)
    print(f"{name:18s} E[H²] sau 10 lớp ≈ {np.mean(a ** 2):.3g}")
```

Kết quả: std 0.01 cho `1.37e-19` (tín hiệu gần như biến mất), `√(1/256)` cho `0.000872` (giảm một nửa mỗi lớp, cỡ `2⁻¹⁰ ≈ 0.001`), He cho `1.43` (giữ được cỡ 1).

**Quy ước về seed.** `__init__` tạo `rng = default_rng(seed)`, rút W1 rồi W2 từ nó, và giữ lại trong `self.rng`. Bài 5 dùng **chính** `self.rng` để xáo dữ liệu, nên cùng seed cho cùng trọng số ban đầu và cùng thứ tự batch; đừng tạo một bộ sinh số mới trong `fit`.

## 8. Huấn luyện bằng mini-batch SGD (bài 5)

### 8.1. Vòng huấn luyện và quy ước bài 5

> **Nhắc lại — batch, SGD, mini-batch** (chi tiết: module 00, mục 4). Batch GD tính gradient trên cả tập, SGD trên 1 mẫu, mini-batch trên một nhóm nhỏ mẫu. Một lượt đi qua toàn bộ n mẫu là một **epoch**.

- Mini-batch SGD: xáo trộn mỗi epoch, chia batch 32–256.

Gradient trên một batch là trung bình của B gradient từng mẫu, nên nó là ước lượng "nhiễu" của gradient trên cả tập: rẻ hơn nhiều, và nhiễu đó còn giúp thoát vùng phẳng. **Xáo trộn** mỗi epoch để các batch khác nhau giữa các epoch và không batch nào gồm toàn một lớp (nhiều bộ dữ liệu được lưu theo thứ tự nhãn; học lần lượt từng khối một lớp làm mạng "quên" lớp trước).

Quy ước của `fit(X, y, lr, epochs, batch_size)` theo docstring:

- Mỗi epoch lấy một hoán vị của các chỉ số `0, …, n−1` bằng `self.rng.permutation`, rồi đi qua các batch liên tiếp trong hoán vị đó, mỗi batch tối đa B mẫu. Khi n không chia hết cho B, batch cuối ít mẫu hơn và vẫn được dùng; ví dụ n = 450, B = 32 cho 14 batch 32 mẫu và một batch 2 mẫu.
- Với mỗi batch: forward → backward → trừ `lr` nhân gradient khỏi từng tham số trong `params`. Ở đây được phép sửa `params` tại chỗ (docstring viết `-=`), khác với bài 7 và 8. Vì backward chia cho số mẫu của batch (mục 5.7), batch cuối 2 mẫu cũng cho gradient đúng thang đo.
- Sau mỗi epoch, ghi `self.loss(X, y)` tính trên **toàn bộ** X (đã gồm L2) vào `self.loss_history`, nên danh sách có đúng `epochs` phần tử; phần tử đầu là loss **sau** epoch 1.
- `fit` phải **`return self`**: `test.py` viết `net = MLP(...).fit(X, y, ...)` rồi gọi `net.predict` và đọc `net.loss_history`; thiếu `return self` thì `net` là `None`.
- `predict(X)` trả nhãn có xác suất lớn nhất theo từng hàng, shape `(n,)`. Nhãn y phải là số nguyên `0, …, K−1` vì chúng được dùng làm chỉ số cột.

`test.py` có ba bài huấn luyện: học thuộc 10 mẫu (mục 12); `make_moons` (đòi `loss_history[-1] < loss_history[0]` và accuracy test > 0.94, logistic regression chỉ đạt 0.900); `load_digits` (accuracy test > 0.95).

### 8.2. Ví dụ: learning rate trên `make_moons`

Cùng dữ liệu và cấu hình như bài kiểm `make_moons` (450 mẫu train, 150 mẫu test, h = 32, λ = 10⁻⁴, B = 32, 200 epoch, seed 0), chỉ đổi η. Các cột là `loss_history` sau epoch 1, 10, 50, 200:

| η | sau 1 | sau 10 | sau 50 | sau 200 | accuracy test |
|---|---|---|---|---|---|
| 0.002 | 0.9646 | 0.6164 | 0.4069 | 0.3090 | 0.887 |
| 0.02 | 0.5994 | 0.3539 | 0.2722 | 0.1943 | 0.940 |
| 0.2 | 0.3523 | 0.2486 | 0.0946 | 0.0674 | 0.953 |
| 2.0 | 0.2362 | 0.1163 | 0.3148 | 0.3181 | 0.907 |
| 5.0 | 1.0253 | 0.3724 | 0.4391 | 0.8854 | 0.547 |

η quá nhỏ (0.002) giảm đều nhưng sau 200 epoch vẫn chưa tới đâu. η = 0.2 tốt nhất. η = 2.0 giảm nhanh lúc đầu rồi loss **tăng lại**, η = 5.0 nhảy lung tung: bước quá dài vượt qua đáy. Cài đúng quy ước sẽ ra gần như các số trên (sai khác ở chữ số cuối do thứ tự cộng số thực là bình thường). Bảng này chỉ minh hoạ; trong thực tế η được chọn bằng tập validation, không phải tập test.

### 8.3. Lịch giảm learning rate

- Learning rate schedule: giảm dần (step, cosine), warmup.

**Step** chia η theo bậc (ví dụ chia 10 sau mỗi 30 epoch), **cosine** giảm η mượt về gần 0, **warmup** tăng η từ nhỏ trong vài trăm bước đầu. Bài tập dùng η cố định.

## 9. Momentum (bài 7)

Mục 9 và 10 viết cho một mảng tham số bất kỳ w và gradient g của nó (cùng shape); trong mạng, mỗi khoá của `params` có trạng thái riêng.

SGD thường `w ← w − η·g` (g = gradient) có hai điểm yếu: trong "thung lũng hẹp" (loss cong mạnh theo một hướng, thoải theo hướng khác) nó dao động qua lại ở hướng dốc và bò chậm ở hướng thoải; và một η chung cho mọi tham số dù gradient của chúng chênh nhau hàng trăm lần.

**Momentum** — nhớ hướng đi cũ:

```
v ← β·v + g          (β ≈ 0.9)
w ← w − η·v
```

- v là tổng gradient có trọng số giảm dần theo thời gian (như hòn bi lăn có quán tính).
- Hướng gradient ổn định (hướng thoải) → các số hạng cộng dồn, bước hiệu dụng tới ≈ η/(1 − β) = 10η. Hướng gradient đổi dấu liên tục (hướng dốc) → các số hạng triệt tiêu, bớt dao động.
- Một số thư viện viết `v ← β·v + (1 − β)·g`; hai cách chỉ khác nhau hệ số của η.

**Dẫn ý "tổng có trọng số".** Với `0 ≤ β < 1`, v khởi tạo 0 và gₛ là gradient ở bước s, triển khai công thức t lần:

```
v_t = g_t + β·g_{t−1} + β²·g_{t−2} + … + β^{t−1}·g₁
```

Gradient cũ bị nhân β mỗi bước nên mờ dần. Nếu gradient không đổi, `gₛ = g` với mọi s, thì `v_t = g·(1 − βᵗ)/(1 − β)`, tiến về `g/(1 − β)` khi t lớn: bước dài gấp `1/(1 − β)` lần GD thường (gấp 10 với β = 0.9). Câu "bước hiệu dụng ≈ η/(1 − β)" ở trên đúng theo nghĩa này. β = 0 cho lại GD thường.

**Ví dụ hai bước** (η = 0.1, β = 0.9, w = [2, −1], v = [0, 0]):

```
bước 1:  g = [1, −2]   v = 0.9·[0, 0] + [1, −2]    = [1.0, −2.0]   w = [2, −1] − 0.1·[1.0, −2.0]  = [1.90, −0.80]
bước 2:  g = [1,  2]   v = 0.9·[1, −2] + [1, 2]    = [1.9,  0.2]   w = [1.9, −0.8] − 0.1·[1.9, 0.2] = [1.71, −0.82]
```

Thành phần 0 có gradient cùng dấu hai lần nên v tăng lên 1.9; thành phần 1 đổi dấu nên v gần như triệt tiêu (0.2).

**Thung lũng hẹp.** Hàm `f(w) = ½·[1·(w₀ − 3)² + 20·(w₁ + 2)²]` cong gấp 20 lần theo trục 1, đáy ở `(3, −2)`; gradient là `[1·(w₀ − 3), 20·(w₁ + 2)]`. Với hàm bậc hai, GD hội tụ khi `0 < η < 2/a` với a là độ cong lớn nhất (ở đây 20), tức η < 0.1. `test.py` dùng hàm này với η = 0.02: trục 1 hội tụ nhanh, còn trục 0 mỗi bước chỉ co sai số theo hệ số `1 − 0.02·1 = 0.98`. Khoảng cách tới đáy, xuất phát từ `(0, 0)`:

| Số bước | GD thường (β = 0) | Momentum (β = 0.9) |
|---|---|---|
| 20 | 2.0028 | 0.9361 |
| 60 | 0.8927 | 0.0442 |
| 200 | 0.0528 | 5.5e-05 |
| 400 | 0.00093 | 2.5e-09 |

Sau 60 bước GD còn cách `3·0.98⁶⁰ ≈ 0.893`, momentum đã gần hơn 20 lần. Momentum cũng có điều kiện: với hàm bậc hai, nó hội tụ khi `0 ≤ β < 1` và `0 < η·a < 2(1 + β)` với mọi độ cong a (chấp nhận, không chứng minh); η quá lớn vẫn phân kỳ.

**Quy ước bài 7.** `sgd_momentum_step(w, grad, v, lr, beta)` làm **một** bước theo đúng công thức trong docstring (dạng `β·v + g`, không có `1 − β`) và trả về cặp `(w_mới, v_mới)`. **Không sửa w, v tại chỗ**: test giữ bản sao của đầu vào và kiểm chúng không đổi sau khi gọi. Toán tử `-=`, `+=` sửa đúng mảng người gọi truyền vào; phép gán `tên = biểu thức` tạo mảng mới rồi gắn tên cho nó:

```python
import numpy as np

a = np.array([1.0, 2.0])
alias = a            # alias và a là cùng một mảng
alias += 1           # sửa tại chỗ: a cũng đổi
print(a)             # [2. 3.]
other = a
other = other * 10   # tạo mảng mới rồi gắn tên other: a giữ nguyên
print(a, other)      # [2. 3.] [20. 30.]
```

## 10. Adam (bài 8)

**Adam** — momentum + tự chỉnh bước theo từng tham số:

```
m ← β₁·m + (1 − β₁)·g          trung bình động của g     (β₁ = 0.9)
v ← β₂·v + (1 − β₂)·g²         trung bình động của g²    (β₂ = 0.999)
m̂ = m / (1 − β₁ᵗ)              bias correction, t = 1, 2, 3, …
v̂ = v / (1 − β₂ᵗ)
w ← w − η·m̂ / (√v̂ + ε)         (ε = 1e-8 tránh chia 0)
```

Mọi phép trên tính **từng phần tử**: `g²` là bình phương từng phần tử, `√v̂` là căn từng phần tử, phép chia cũng từng phần tử. `β₁ᵗ` là β₁ mũ t.

- m giống momentum (hướng đi); √v̂ là "độ lớn điển hình" của gradient từng tham số. Chia cho nó → mỗi tham số đi bước cỡ η bất kể gradient lớn hay nhỏ. Hệ quả: η của Adam gần như là độ dài bước, `η = 1e-3` là mặc định tốt.
- **Bias correction**: m, v khởi tạo 0 nên các bước đầu bị kéo về 0. Ví dụ t = 1: m = 0.1·g, v = 0.001·g², không hiệu chỉnh thì bước = η·0.1|g|/(√0.001·|g|) ≈ 3.16η — sai lệch. Sau hiệu chỉnh m̂ = g, v̂ = g² → bước đầu = η·g/|g| = η·sign(g). Khi t lớn, βᵗ → 0 nên hiệu chỉnh tự tắt.
- RMSProp = Adam bỏ phần momentum (chỉ có v). AdamW = Adam + weight decay tách riêng khỏi gradient, phổ biến khi huấn luyện Transformer.
- Adam hội tụ nhanh, ít phải chỉnh η; SGD + momentum đôi khi tổng quát hoá tốt hơn trên ảnh nếu chỉnh kỹ η và lịch giảm η.

`sign(g)` là dấu từng phần tử: +1 nếu dương, −1 nếu âm, 0 nếu bằng 0. Bước đầu bằng `η·sign(g)` cần thêm điều kiện: thành phần đó có `g ≠ 0` và `|g|` lớn hơn hẳn ε (nếu `g = 0` thì m̂ = 0 và tham số đứng yên; nếu |g| cỡ ε thì mẫu số `|g| + ε` làm bước ngắn đi rõ rệt).

**Vì sao chia cho `1 − β₁ᵗ`.** Triển khai như mục 9: `m_t = (1 − β₁)·(g_t + β₁·g_{t−1} + … + β₁^{t−1}·g₁)`. Tổng các hệ số là `(1 − β₁)(1 + β₁ + … + β₁^{t−1}) = 1 − β₁ᵗ`, nhỏ hơn 1, nên m_t là trung bình có trọng số bị "hụt". Chia cho `1 − β₁ᵗ` làm tổng hệ số về đúng 1: nếu gradient không đổi thì `m̂ = g` chính xác ở mọi bước. Lập luận cho v và `1 − β₂ᵗ` giống hệt. Vì vậy t phải bắt đầu từ **1**: với t = 0, `1 − β⁰ = 0` và phép chia ra `inf` hoặc `nan`.

**Ví dụ: hai tham số có gradient chênh nhau 100 lần** (η = 0.01, w = [1, 1], m = v = [0, 0], gradient không đổi `g = [0.1, −10]`):

```
t = 1:  m = [0.01, −1.0]        v = [1e−5, 0.1]          m̂ = [0.1, −10]   v̂ = [0.01, 100]   w ≈ [0.99, 1.01]
t = 2:  m = [0.019, −1.9]       v = [1.999e−5, 0.1999]   m̂ = [0.1, −10]   v̂ = [0.01, 100]   w ≈ [0.98, 1.02]
```

(`1 − 0.9² = 0.19`, `1 − 0.999² = 0.001999`.) Cả hai tham số cùng đi 0.01 mỗi bước, theo hướng ngược dấu gradient, dù gradient của chúng chênh 100 lần. Với SGD thường, cùng η thì tham số thứ hai đi 0.1, tham số thứ nhất chỉ đi 0.001.

Trên thung lũng hẹp của mục 9 với η = 0.05, khoảng cách tới đáy sau 20, 60, 200, 400 bước là `2.2757`, `0.5813`, `0.00022`, `8.7e-09`. Adam không cần η < 2/a vì độ dài bước đã được chuẩn hoá; `test.py` chạy 1500 bước và đòi sai số dưới `1e-2`.

**Quy ước bài 8.** `adam_step(w, grad, m, v, t, lr, beta1, beta2, eps)` làm một bước và trả `(w_mới, m_mới, v_mới)`:

- m, v trả về là bản **chưa hiệu chỉnh**: bước sau tiếp tục trung bình động từ chúng, còn m̂, v̂ chỉ dùng để tính bước hiện tại.
- Dùng đúng `beta1`, `beta2`, `eps`, `t` được truyền vào; test gọi với `beta1 = 0.8, beta2 = 0.99, eps = 0.1, t = 3` để bắt lỗi viết cứng 0.9, 0.999.
- ε cộng **ngoài** căn: `√v̂ + ε`, không phải `√(v̂ + ε)`; test chọn eps = 0.1 để hai cách cho kết quả khác nhau.
- Không sửa w, grad, m, v tại chỗ (như bài 7).

## 11. Regularization

- L2 / weight decay: cộng `λ‖W‖²` vào loss.
- **Dropout**: khi train, ngẫu nhiên tắt p% nơ-ron; khi test dùng toàn bộ (inverted dropout: chia 1−p lúc train).
- **Early stopping**: dừng khi validation loss ngừng giảm.
- Batch normalization: chuẩn hoá kích hoạt theo batch — huấn luyện nhanh, ổn định hơn.
- Data augmentation (ảnh: lật, cắt, xoay).

Chú thích dòng L2: bài tập dùng `(λ/2)‖W‖²` (mục 4.3) nên gradient thêm `λW`; viết `λ‖W‖²` thì thêm `2λW`, hai cách chỉ khác thang đo của λ. Với SGD, một bước là `W ← W − η(g + λW) = (1 − ηλ)W − ηg`: trọng số bị nhân với `1 − ηλ` mỗi bước, nên gọi là **weight decay**. Với Adam, `λW` bị chia cho √v̂ như mọi gradient khác nên hai cách không còn tương đương; AdamW (mục 10) trừ thẳng `ηλW`.

Ở dòng dropout, p là tỉ lệ nơ-ron bị tắt viết dạng thập phân (p = 0.2 nghĩa là 20%), không liên quan ma trận P. Chia giá trị các nơ-ron còn lại cho `1 − p` để kỳ vọng đầu ra lúc train bằng lúc test.

## 12. Chẩn đoán huấn luyện

| Triệu chứng | Nguyên nhân khả dĩ |
|---|---|
| Loss = NaN | lr quá lớn, log(0), exp tràn số |
| Loss không giảm | lr quá nhỏ/quá lớn, bug gradient, khởi tạo 0, quên xáo trộn dữ liệu |
| Train tốt, val tệ | Overfit → regularization, thêm dữ liệu |
| Cả hai tệ | Underfit → mạng lớn hơn, train lâu hơn |

Mẹo debug: cho mạng **overfit một batch nhỏ** (10 mẫu) trước. Không làm được → có bug.

`test_overfit_small_batch` làm đúng mẹo này: 10 mẫu nhãn ngẫu nhiên, 32 nơ-ron ẩn, 300 epoch, phải đoán đúng cả 10. Với `loss_history`: giảm rồi đi ngang là bình thường; tăng dần hoặc nhảy lớn là dấu hiệu η quá lớn (mục 8.2).

## 13. Khi nào dùng MLP

- **Hợp**: quan hệ phi tuyến, nhiều dữ liệu; là khối cơ bản của mạng sâu (ảnh, văn bản, âm thanh).
- **Kém hơn**: dữ liệu bảng cỡ vừa, nơi mô hình cây (module 06) thường tốt hơn và ít phải chỉnh; cần diễn giải hệ số thì dùng logistic regression.
- **Lưu ý**: phải chuẩn hoá đặc trưng (module 01, mục 5); nhiều siêu tham số (h, η, λ, B, số epoch); loss không lồi nên kết quả phụ thuộc khởi tạo.

## 14. Lỗi hay gặp

| Lỗi | Vì sao sai | Cách tránh |
|---|---|---|
| `P[:, y]` khi tính cross-entropy | ra ma trận `(n, n)`, trung bình vẫn ra một số, sai không báo lỗi | chọn đúng một ô `(i, yᵢ)` mỗi hàng (mục 4.2) |
| Quên chia n trong dZ, hoặc chia cho cỡ cả tập khi đang ở một batch | gradient lệch thang đo, η "hiệu dụng" đổi theo B | chia cho số mẫu trong cache (mục 5.7) |
| Backward thiếu `λW` | gradient sai khi `l2 > 0`, bài kiểm gradient báo sai | mục 5.5 |
| `rng.normal(0, 2 / fan_in)` | đối số thứ hai là độ lệch chuẩn, không phải phương sai | dùng căn (mục 7.2) |
| `forward` đọc bản chép của trọng số | gradient số bằng 0 | đọc `self.params` mỗi lần (mục 3.3) |
| `w -= …` trong bài 7, 8 | sửa mảng của người gọi | tạo mảng mới (mục 9) |
| Adam với `t = 0` hoặc ε trong căn | chia cho 0; sai công thức | t từ 1, `√v̂ + ε` (mục 10) |
| Quên `return self` | `MLP(...).fit(...)` trả `None` | mục 8.1 |

## 15. scikit-learn

`MLPClassifier` của scikit-learn là cùng loại mạng (ReLU, softmax, cross-entropy, mặc định Adam). Tham số `alpha` là hệ số L2 nhưng được chia thêm cho số mẫu của batch, tức tương đương `λ = alpha / B` trong ký hiệu của bài. Đoạn dưới chạy được nguyên văn; chuẩn hoá đặt trong pipeline để mean/std chỉ học từ dữ liệu được `fit`, cấu hình chọn trên validation, test dùng một lần.

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
# train để fit, validation để chọn cấu hình, test chỉ dùng một lần ở cuối
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=0)

def make_model(hidden, alpha):
    # StandardScaler học mean/std trên dữ liệu được fit; Adam, batch 32, dừng khi loss train ngừng giảm
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(hidden,), alpha=alpha,
                                                         batch_size=32, max_iter=300, random_state=0))

val_acc = {}
for hidden in (16, 64):
    for alpha in (1e-4, 1e-1):
        val_acc[hidden, alpha] = make_model(hidden, alpha).fit(X_train, y_train).score(X_val, y_val)
        print("h =", hidden, "alpha =", alpha, "val acc", round(val_acc[hidden, alpha], 3))

best = max(val_acc, key=val_acc.get)
final = make_model(*best).fit(X_rest, y_rest)       # học lại trên train + validation
print("chọn", best, "| test acc", round(final.score(X_test, y_test), 3))
```

Kết quả: accuracy validation từ 0.956 (h = 16, alpha = 1e-4) tới 0.972 (h = 64, alpha = 0.1); cấu hình `(64, 0.1)` được chọn và đạt 0.981 trên test.

## 16. Học tiếp: PyTorch

PyTorch: tự động tính gradient (autograd) thay cho backprop thủ công:

```python
import torch, torch.nn as nn
model = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, K))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss = nn.functional.cross_entropy(model(X), y); opt.zero_grad(); loss.backward(); opt.step()
```

Khối này cần PyTorch và các tensor `X`, `y` cùng số `d`, `K` có sẵn. Đối chiếu với bài: `nn.Linear(d, 64)` lưu trọng số shape `(64, d)`, tức `W1ᵀ`; `cross_entropy` nhận **logit** Z (nó tự làm softmax và log ổn định), không nhận P; `loss.backward()` làm việc của bài 4 cho mọi tham số; `torch.optim.SGD(..., momentum=0.9)` dùng đúng dạng `v ← β·v + g` của bài 7, `weight_decay=λ` cộng `λW` vào gradient như mục 5.5; `Adam` theo công thức mục 10 với ε ngoài căn.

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

Chú thích đáp án 1: đúng cho trường hợp mọi trọng số cùng một hằng số khác 0. Với đúng giá trị 0 và ReLU còn tệ hơn: W1, b1, W2 không nhận gradient nào, chỉ b2 học (mục 7.1).
</details>

**Câu hỏi thêm**

6. Gọi `fit` với n = 100, `batch_size = 32`. Mỗi epoch có mấy bước cập nhật, batch cuối mấy mẫu, dZ của batch cuối chia cho số nào?
7. Đổi `l2` từ 0 thành 0.1. Những gradient nào trong dict của `backward` đổi, và đổi thêm bao nhiêu?

<details><summary>Đáp án câu hỏi thêm</summary>

6. Bốn bước: ba batch 32 mẫu và một batch 4 mẫu; dZ của batch cuối chia cho 4 (mục 5.7, 8.1).
7. Chỉ `dW1` và `dW2`, thêm đúng `0.1·W1` và `0.1·W2`; `db1`, `db2` không đổi vì bias không bị phạt (mục 5.5).
</details>

## Bài tính tay

Một nơ-ron: `z = w·x + b`, `a = σ(z)`, loss `L = −[y log a + (1−y) log(1−a)]`. Cho x = 2, w = 0.5, b = −1, y = 1.

**B1.** Tính z, a, L.

**B2.** Tính ∂L/∂w và ∂L/∂b bằng quy tắc chuỗi. Cập nhật một bước với η = 0.1.

<details><summary>Đáp án</summary>

**B1.** z = 0, a = 0.5, L = −log 0.5 ≈ 0.693.

**B2.** ∂L/∂z = a − y = −0.5. ∂L/∂w = (a − y)·x = −1. ∂L/∂b = −0.5. w ← 0.5 + 0.1 = 0.6, b ← −1 + 0.05 = −0.95.
</details>

**B3.** Mạng một mẫu, d = 1, h = 1, K = 2: x = 1, W1 = [[2]], b1 = [−1], W2 = [[1, −1]], b2 = [0, 0], nhãn y = 0, λ = 0. Tính A1, H, Z, P, L rồi toàn bộ gradient (mục 5). Làm lại với b1 = [−3] và nhận xét.

**B4.** Một tham số, w = 0, m = v = 0, η = 0.1, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸. Làm hai bước Adam với g = 4 ở bước t = 1 và g = −4 ở bước t = 2.

<details><summary>Đáp án B3–B4</summary>

**B3.** A1 = 1, H = 1, Z = [1, −1], P = [σ(2), σ(−2)] ≈ [0.8808, 0.1192], L = −log 0.8808 ≈ 0.1269. n = 1 nên dZ = P − Y ≈ [−0.1192, 0.1192]; dW2 = HᵀdZ ≈ [[−0.1192, 0.1192]], db2 ≈ [−0.1192, 0.1192]; dH = dZ W2ᵀ ≈ −0.1192·1 + 0.1192·(−1) = −0.2384; A1 > 0 nên dA1 ≈ −0.2384; dW1 = x·dA1 ≈ [[−0.2384]], db1 ≈ [−0.2384]. Với b1 = [−3]: A1 = −1, H = 0, Z = [0, 0], P = [0.5, 0.5], L ≈ 0.6931; dW2 = 0 (vì H = 0), mặt nạ ReLU bằng 0 nên dA1 = 0, dW1 = db1 = 0; chỉ db2 = [−0.5, 0.5] khác 0. Nơ-ron ẩn đã "chết" với mẫu này (mục 2.1).

**B4.** t = 1: m = 0.4, v = 0.016, m̂ = 0.4/0.1 = 4, v̂ = 0.016/0.001 = 16, w = 0 − 0.1·4/(4 + 10⁻⁸) ≈ −0.1. t = 2: m = 0.9·0.4 + 0.1·(−4) = −0.04, v = 0.999·0.016 + 0.001·16 = 0.031984, m̂ = −0.04/0.19 ≈ −0.2105, v̂ = 0.031984/0.001999 = 16, w ≈ −0.1 − 0.1·(−0.2105)/4 ≈ −0.0947. Gradient đổi dấu nên m gần triệt tiêu và bước thứ hai chỉ dài khoảng 0.0053.
</details>

## Bài tập lập trình (`exercises.py`)

| Bài | Hàm/Lớp | Ý chính | Đọc mục |
|---|---|---|---|
| 1 | `relu`, `relu_grad` | từng phần tử; đạo hàm tại 0 bằng 0, kiểu float | 2.1, 2.2 |
| 2 | `cross_entropy(P, y)` | chọn ô `(i, yᵢ)` mỗi hàng, kẹp vào `[eps, 1]`, lấy trung bình | 4.1, 4.2 |
| 3 | `MLP.forward` — lưu cache | trả `(P, cache)`; cache là dict có `"X"`, `"A1"`, `"H"`, `"P"`; đọc `self.params` mỗi lần | 2.3, 3.1, 3.2, 3.3 |
| 4 | `MLP.backward` — trả về dict gradient | cùng khoá, cùng shape với `params`; có `λW`; chia cho số mẫu trong cache | 4.3, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7 |
| 5 | `MLP.fit` — mini-batch SGD; `predict` | xáo bằng `self.rng.permutation`, batch cuối có thể nhỏ hơn, `loss_history` sau mỗi epoch, `fit` trả về `self`; `predict` lấy argmax | 7.2, 8.1, 8.2 |
| 6 | Gradient checking (test tự làm sẵn — code đúng backward là pass) | ngưỡng sai số tương đối `1e-5`, có L2 | 3.3, 6 |
| 7 | `sgd_momentum_step(w, grad, v, lr, beta)` — trả mảng mới, không sửa tại chỗ | dạng `β·v + g` | 9 |
| 8 | `adam_step(w, grad, m, v, t, lr, beta1, beta2, eps)` — có bias correction, t bắt đầu từ 1 | trả m, v chưa hiệu chỉnh; ε ngoài căn; dùng đúng tham số truyền vào | 10 |

Chấm bài: `python run.py 10`. Làm theo thứ tự 1 → 5 (bài 3 dùng bài 1, bài 4 dùng bài 1 và 3, bài 5 dùng bài 2–4); bài 7 và 8 độc lập với phần còn lại.
