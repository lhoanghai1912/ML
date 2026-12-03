# 02 — Logistic Regression & Metrics phân loại

## Học xong module này bạn làm được gì

- Giải thích vì sao phân loại nhị phân cần sigmoid, đọc hệ số theo log-odds, tính sigmoid không bị tràn số.
- Dẫn binary cross-entropy từ MLE, dẫn gradient `(1/n)Xᵀ(p − y)`, cài gradient descent có L2 không phạt bias.
- Mở rộng sang nhiều lớp bằng One-vs-Rest và softmax, biết gradient `(1/n)X̃ᵀ(P − Y)` mà module 10 dùng lại.
- Tính confusion matrix, precision, recall, F1, ROC-AUC, PR-AUC; chọn ngưỡng theo chi phí; chọn metric khi dữ liệu mất cân bằng.
- Làm hết 8 bài trong `exercises.py`.

## Cần biết trước

- Module 01: gradient descent, learning rate, chuẩn hoá đặc trưng, Ridge và lý do không phạt bias. Module này trỏ về đó thay vì viết lại.
- Module 00: đạo hàm sigmoid, quy tắc chuỗi (mục 3); MLE, Bernoulli, softmax, log-sum-exp (mục 5); broadcasting, mặt nạ boolean (mục 6). Các ô **Nhắc lại** tóm tắt đúng phần cần dùng.
- Toán phổ thông: hàm mũ `eˣ`, logarit tự nhiên `log` (tức ln), `log(ab) = log a + log b`, `log(eᵃ) = a`.

## Bảng ký hiệu

| Ký hiệu | Nghĩa | Shape | Trong code |
|---|---|---|---|
| `n`, `d` | số mẫu, số đặc trưng | số | `X.shape` |
| `i`, `j` | chỉ số mẫu (hàng), chỉ số đặc trưng (cột) | | |
| `X` | ma trận đặc trưng, hàng i là mẫu thứ i | `(n, d)` | `X` |
| `xᵢ` | mẫu thứ i, viết thành vector cột; `xᵢᵀ` là hàng i của X | `(d,)` | `X[i]` |
| `y` | nhãn, `yᵢ ∈ {0, 1}`; lớp 1 gọi là **positive** (dương), lớp 0 là **negative** (âm) | `(n,)` | `y` |
| `ȳ` | trung bình của y, tức tỉ lệ positive | số | `y.mean()` |
| `w`, `b` | trọng số và bias; **không** gộp bias vào w như module 01 | `(d,)`, số | `self.w`, `self.b` |
| `zᵢ`, `z` | điểm tuyến tính (logit) `zᵢ = wᵀxᵢ + b`; `z = Xw + b` | số, `(n,)` | `X @ w + b` |
| `σ(z)` | hàm sigmoid, luôn viết **có đối số** | như z | `sigmoid(z)` |
| `pᵢ`, `p` | xác suất mô hình gán cho lớp 1: `pᵢ = σ(zᵢ)` | số, `(n,)` | `predict_proba(X)` |
| `ŷ` | nhãn dự đoán 0/1 | `(n,)` | `predict(X)` |
| `t` | ngưỡng: đoán lớp 1 khi xác suất (hoặc điểm số) ≥ t | số | `threshold` |
| `ℓᵢ`, `L` | loss của mẫu i; binary cross-entropy trung bình | số | |
| `λ`, `J` | hệ số L2; hàm mục tiêu `J = L + (λ/2)‖w‖²` | số | `l2` |
| `η` | learning rate | số | `lr` |
| `ε` | số dương rất nhỏ để kẹp xác suất | số | `eps` |
| `‖w‖²` | tổng bình phương các phần tử `Σⱼ wⱼ²` | số | `w @ w` |
| `K`, `k` | số lớp, chỉ số lớp (`k = 0, …, K−1`) | số | |
| `1[A]` | hàm chỉ thị: 1 nếu mệnh đề A đúng, 0 nếu sai | số | |
| `n₊`, `n₋` | số mẫu positive, số mẫu negative thật | số | |

Ký hiệu σ trong module này chỉ là sigmoid, không dùng cho độ lệch chuẩn. Các ký hiệu của phần đánh giá (TP, FP, điểm số `sᵢ`, chi phí `c_FN`, `c_FP`) được định nghĩa ở mục 7 và 10.

## Mục lục

1. Bài toán phân loại nhị phân
2. Sigmoid và log-odds
3. Binary cross-entropy
4. Gradient và tính lồi
5. Gradient descent có L2
6. Nhiều lớp: One-vs-Rest và softmax regression
7. Confusion matrix, precision, recall, F1
8. ROC và ROC-AUC
9. Đường Precision–Recall và PR-AUC
10. Chọn ngưỡng theo chi phí
11. Dữ liệu mất cân bằng và chọn metric
12. Ưu, nhược, khi nào dùng
13. Lỗi hay gặp
14. scikit-learn

Cuối file: câu hỏi ôn tập, bài tính tay, bảng bài tập lập trình.

---

## 1. Bài toán phân loại nhị phân

**Phân loại nhị phân** là dự đoán một trong hai lớp: email spam hay không, khối u ác tính hay lành tính. Ta mã hoá nhãn thành `y ∈ {0, 1}`, lớp 1 là lớp cần phát hiện. Mô hình tốt không chỉ nói "lớp nào" mà còn nói **chắc bao nhiêu**: một số `p = P(y = 1 | x)` trong (0, 1), đọc là "xác suất nhãn bằng 1 khi biết đặc trưng x".

**Ví dụ chạy suốt mục 1–5.** Sáu học sinh, x là số giờ ôn thi **lệch khỏi trung bình lớp** (âm là ôn ít hơn trung bình), y = 1 nếu đỗ:

```
x = [−3, −2, −1, 1, 2, 3]
y = [ 0,  1,  0, 1, 1, 1]          (4 đỗ, 2 trượt; ȳ = 4/6)
```

Dữ liệu cố ý **không tách được** bằng một ngưỡng: học sinh x = −2 đỗ còn x = −1 trượt. Thực tế luôn có nhiễu như vậy, nên ta cần xác suất chứ không chỉ một vạch chia.

**Vì sao không dùng thẳng linear regression?** Fit OLS (module 01, mục 3) lên dữ liệu trên được `ŷ = 2/3 + 0.1429·x`. Tại x = 6 mô hình đoán 1.524, tại x = −6 đoán −0.190: không phải xác suất. Thêm một học sinh ôn rất nhiều (x = 20, đỗ) còn kéo nghiêng cả đường thẳng, dù điểm đó chẳng gây tranh cãi.

## 2. Sigmoid và log-odds

### 2.1. Mô hình logistic regression

Linear regression cho ra số bất kỳ; ta cần xác suất ∈ (0, 1). Ép đầu ra qua **sigmoid**:

```
z = wᵀx + b
p = σ(z) = 1 / (1 + e^{−z})     # P(y = 1 | x)
dự đoán: ŷ = 1 nếu p ≥ 0.5
```

> **Nhắc lại — sigmoid** (chi tiết: module 00, mục 3). `σ(z) = 1/(1 + e^{−z})` biến số thực bất kỳ thành số trong (0, 1), `σ(0) = 0.5`, và `σ′(z) = σ(z)·(1 − σ(z))`, lớn nhất bằng 0.25 tại z = 0.

Hình dưới vẽ σ(z) với z từ −6 đến 6; `o` là điểm (0, 0.5):

```
1.0 |                                    .............
    |                               .....
    |                             ..
    |                           ..
    |                         ..
0.5 |                        o
    |                      ..
    |                    ..
    |                  ..
    |             .....
0.0 |.............
    +--------+-------+-------+-------+-------+-------+--> z
    -6      -4      -2       0       2       4       6
```

- σ tăng ngặt, tiến về 1 khi z → +∞ và về 0 khi z → −∞, nhưng (trên giấy) không bao giờ chạm 0 hay 1.
- **Đối xứng**: `σ(−z) = 1 − σ(z)`, vì `1 − 1/(1 + e^{−z}) = e^{−z}/(1 + e^{−z}) = 1/(eᶻ + 1) = σ(−z)`. Ví dụ `σ(2) ≈ 0.881`, `σ(−2) ≈ 0.119`.
- `p ≥ 0.5 ⇔ z ≥ 0`: dự đoán với ngưỡng 0.5 chỉ cần xem dấu của z.

Logistic regression là một mô hình phân loại tuyến tính (tên "regression" là do lịch sử): nó hồi quy ra một xác suất, rồi ta mới đặt ngưỡng để ra lớp.

### 2.2. Log-odds và cách đọc hệ số

**Odds** của một sự kiện có xác suất p là `p/(1 − p)`: p = 0.8 cho odds 4, "đỗ gấp 4 lần trượt". Giải `p = σ(z)` ngược theo z: `1/p = 1 + e^{−z}`, nên `e^{−z} = (1 − p)/p`, tức:

`z` chính là log-odds: `log(p / (1−p)) = wᵀx + b`. Tăng `xⱼ` thêm 1 đơn vị nhân odds lên `e^{wⱼ}` — đây là cách diễn giải hệ số.

Lý do: giữ các đặc trưng khác cố định, tăng xⱼ thêm 1 làm z tăng đúng wⱼ, nên odds `= eᶻ` nhân thêm `e^{wⱼ}`. Hàm `log(p/(1 − p))` gọi là **logit**, hàm ngược của sigmoid; vì thế z còn gọi là logit.

Hệ số nói về **odds**, không phải xác suất: cùng một bước tăng z, xác suất đổi nhiều khi p gần 0.5 và rất ít khi p gần 0 hay 1. So độ lớn wⱼ giữa các đặc trưng chỉ có nghĩa khi chúng cùng thang đo (đã chuẩn hoá).

**Ví dụ.** Mục 5.3 sẽ tìm được trên dữ liệu học sinh `w ≈ 1.0027`, `b ≈ 1.4125`. Ôn thêm 1 giờ nhân odds đỗ lên `e^{1.0027} ≈ 2.73` lần. Học sinh ôn đúng mức trung bình (x = 0) có `p = σ(1.4125) ≈ 0.804`.

### 2.3. Ranh giới quyết định

Ranh giới quyết định `wᵀx + b = 0` là **tuyến tính**.

Với ngưỡng 0.5, mô hình đoán lớp 1 khi `z ≥ 0`. Với d = 1 ranh giới là một điểm: ví dụ học sinh có `x = −b/w ≈ −1.409`. Với d = 2 là đường thẳng, tổng quát là siêu phẳng. Đổi ngưỡng t chỉ tịnh tiến siêu phẳng thành `wᵀx + b = log(t/(1 − t))`, không làm nó cong. Muốn ranh giới cong, phải tự tạo đặc trưng phi tuyến như `x₁²`, `x₁x₂` (giống module 01, mục 6) hoặc dùng mô hình khác (module 05–07, 10).

### 2.4. Tính sigmoid ổn định số (bài 1)

**Vấn đề.** `exp(u)` tràn thành `inf` (**overflow**) khi u lớn hơn khoảng 709 (module 00, mục 5). Công thức thẳng `1/(1 + exp(−z))` với `z = −1000` phải tính `exp(1000)`: NumPy cho `inf` kèm `RuntimeWarning: overflow`. Kết quả `1/inf = 0` vẫn đúng, nhưng `test_sigmoid` biến mọi cảnh báo thành lỗi (`warnings.simplefilter("error")`) rồi gọi sigmoid trên `[−1000, 0, 1000]`, nên công thức thẳng **bị chấm FAIL**.

**Ý tưởng.** Mỗi công thức chỉ an toàn trên một nửa trục:

```
z ≥ 0:  σ(z) = 1 / (1 + e^{−z})        e^{−z} ∈ (0, 1], không tràn
z < 0:  σ(z) = eᶻ / (1 + eᶻ)           (nhân tử và mẫu với eᶻ);  eᶻ ∈ (0, 1), không tràn
```

Docstring bài 1 đưa hai cách đúng. Cách một dùng **mặt nạ boolean** (mảng True/False cùng shape với z, module 00, mục 6): tính mỗi công thức **chỉ trên** phần tử thuộc nửa của nó rồi ghi vào mảng kết quả. Cách hai dùng `np.logaddexp(a, c) = log(eᵃ + eᶜ)`, tính không tràn bằng mẹo trừ max (module 00, mục 5), qua hằng đẳng thức:

```
σ(z) = 1/(1 + e^{−z}) = exp( −log(1 + e^{−z}) ) = exp( −log(e⁰ + e^{−z}) )
```

Tại z = −1000, `log(e⁰ + e^{1000})` được tính ra 1000 mà không dựng `e^{1000}`; sau đó `exp(−1000)` **underflow** (nhỏ hơn số dương nhỏ nhất biểu diễn được) về 0 lặng lẽ, vì NumPy mặc định không cảnh báo underflow.

**Bẫy `np.where`.** `np.where(z >= 0, công_thức_1, công_thức_2)` **vẫn** tràn: Python tính xong cả hai mảng đối số trên **toàn bộ** z rồi `np.where` mới chọn.

```python
import warnings

import numpy as np

z = np.array([-1000.0, -30.0, 0.0, 30.0, 1000.0])
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    naive = 1 / (1 + np.exp(-z))                  # exp(1000) tràn số
print(naive, "| số cảnh báo:", len(caught))         # giá trị đúng nhưng có 1 RuntimeWarning
print(np.logaddexp(0.0, 1000.0), np.logaddexp(0.0, -1000.0))   # 1000.0 và 0.0, không cảnh báo

near_one = 1 / (1 + np.exp(-40.0))
print(near_one == 1.0, 1 - near_one)              # True 0.0: σ(40) đã làm tròn thành đúng 1
```

Dòng cuối là bẫy thứ hai: với z từ khoảng 37 trở lên, `1 − σ(z)` nhỏ hơn độ phân giải của `float64` quanh 1, nên σ(z) làm tròn thành **đúng** 1.0 và `log(1 − p) = −inf`: lý do bài 2 phải kẹp p (mục 3.3). Quy ước bài 1: nhận mảng, trả mảng cùng shape, không sinh cảnh báo nào; test còn kiểm `σ(−0.5) ≈ 0.3775`.

## 3. Binary cross-entropy

### 3.1. Dẫn từ MLE

> **Nhắc lại — Bernoulli và MLE** (chi tiết: module 00, mục 5). Biến 0/1 với `P(y = 1) = p` có phân phối **Bernoulli**, viết gộp `P(y) = pʸ(1 − p)^{1−y}`. **MLE** chọn tham số làm lớn nhất likelihood (xác suất của dữ liệu quan sát được), tương đương làm lớn nhất log của nó vì log đồng biến.

Giả định: các mẫu độc lập, nhãn của mẫu i là Bernoulli với `pᵢ = σ(wᵀxᵢ + b)`. Từng bước:

1. Xác suất quan sát đúng nhãn yᵢ: `pᵢ^{yᵢ}·(1 − pᵢ)^{1−yᵢ}`.
2. Độc lập nên xác suất cả bộ dữ liệu là tích: `Lik(w, b) = Πᵢ pᵢ^{yᵢ}(1 − pᵢ)^{1−yᵢ}`.
3. Lấy log, dùng `log(aᶜ) = c·log a`: `log Lik = Σᵢ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ]`.
4. Đổi dấu để "lớn nhất" thành "nhỏ nhất", chia n (không đổi nghiệm):

```
L = −(1/n) Σ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ]
```

Đây là **binary cross-entropy** (BCE), còn gọi **log loss**. Loss một mẫu `ℓᵢ = −[yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ)]`, và `L = (1/n)Σᵢ ℓᵢ`.

### 3.2. Trực giác: −log của xác suất gán cho nhãn đúng

Vì yᵢ chỉ là 0 hoặc 1, trong ℓᵢ luôn có một số hạng biến mất: `yᵢ = 1` cho `ℓᵢ = −log pᵢ`, `yᵢ = 0` cho `ℓᵢ = −log(1 − pᵢ)`. Tức ℓᵢ là −log của xác suất mô hình gán cho **nhãn đúng**:

| Xác suất gán cho nhãn đúng | 0.99 | 0.9 | 0.5 | 0.1 | 0.01 |
|---|---|---|---|---|---|
| ℓᵢ = −log(·) | 0.0101 | 0.1054 | 0.6931 | 2.3026 | 4.6052 |

Đoán đúng và chắc gần như không mất gì; đoán 50/50 mất `log 2 ≈ 0.6931`; đoán sai mà chắc chắn bị phạt rất nặng, tiến tới ∞. Mô hình luôn đoán 0.5 có `L = log 2`: mốc so sánh khi đọc loss lúc huấn luyện.

**Dạng theo z: logistic loss.** Với `y± = 2y − 1 ∈ {−1, +1}`, dùng `σ(−z) = 1 − σ(z)` được `ℓᵢ = log(1 + e^{−y±·zᵢ})` (với yᵢ = 1: `−log σ(zᵢ) = log(1 + e^{−zᵢ})`). Module 07 dùng dạng này để so với hinge loss của SVM; các thư viện tính nó ổn định bằng `logaddexp` từ z thay vì từ p.

### 3.3. Kẹp xác suất trước khi lấy log (bài 2)

Khi `pᵢ = 0` mà `yᵢ = 1` (hoặc `pᵢ = 1` mà `yᵢ = 0`), `log 0 = −inf` và loss thành `inf`; mục 2.4 cho thấy p bằng đúng 0 hay 1 vẫn xảy ra do làm tròn. Thêm một bẫy: `yᵢ = 0`, `pᵢ = 0` cho `0·(−inf) = nan`, dù số hạng đó lẽ ra bằng 0. Cách chữa chung:

- Khi tính log, kẹp p vào `[ε, 1−ε]` để tránh `log(0)`.

Kẹp (clip) là thay giá trị nhỏ hơn ε bằng ε, lớn hơn 1 − ε bằng 1 − ε (`np.clip`). Với ε = 10⁻¹², một mẫu sai hoàn toàn bị tính `−log(10⁻¹²) ≈ 27.63`: lớn nhưng hữu hạn. Quy ước bài 2: trả **BCE trung bình** (chia n, không phải tổng) dưới dạng một số; `test_bce` có `p = [0, 1, 1]` với `y = [1, 0, 1]` và đòi kết quả hữu hạn. Với p bình thường, kẹp không đổi kết quả.

### 3.4. Vì sao không dùng MSE

- Không dùng MSE: MSE + sigmoid không lồi, gradient biến mất khi dự đoán sai mạnh.

Cụ thể hơn, MSE ghép với sigmoid tạo hàm mất mát có vùng phẳng, có thể có cực tiểu địa phương, còn BCE thì lồi (mục 4.3). Đạo hàm theo z của một mẫu (BCE dẫn ở mục 4.1; MSE dùng cùng quy tắc chuỗi):

```
BCE:  ∂ℓ/∂z = p − y                      MSE:  ∂(p − y)²/∂z = 2(p − y)·p(1 − p)
```

Mẫu y = 1 mà mô hình đoán z = −10 (p ≈ 0.0000454, sai rất tự tin): gradient BCE ≈ −1.0000, gradient MSE ≈ −0.0000908. Thừa số `p(1 − p)` gần 0 ở hai đầu sigmoid làm MSE gần như không học được từ chính những mẫu sai nhất.

## 4. Gradient và tính lồi

### 4.1. Đạo hàm của loss một mẫu theo z

> **Nhắc lại — quy tắc chuỗi** (chi tiết: module 00, mục 3). `d/dz f(g(z)) = f′(g(z))·g′(z)`; `(log u)′ = 1/u`.

Một mẫu, viết gọn `p = σ(z)`, `ℓ = −[y log p + (1 − y) log(1 − p)]`:

```
dℓ/dp = −y/p + (1 − y)/(1 − p)
dp/dz = p(1 − p)                                       (đạo hàm sigmoid)
dℓ/dz = [−y/p + (1 − y)/(1 − p)] · p(1 − p)
      = −y(1 − p) + (1 − y)p  =  −y + yp + p − yp  =  p − y
```

Kết quả gọn: **dự đoán trừ nhãn thật**. Thừa số `p(1 − p)` của sigmoid bị triệt tiêu bởi mẫu số của log, nên gradient không biến mất khi sai nặng (mục 3.4).

### 4.2. Gom thành vector

`zᵢ = Σⱼ Xᵢⱼwⱼ + b` nên `∂zᵢ/∂wⱼ = Xᵢⱼ`, `∂zᵢ/∂b = 1`. Theo quy tắc chuỗi, với `L = (1/n)Σᵢ ℓᵢ`:

```
∂L/∂wⱼ = (1/n) Σᵢ (pᵢ − yᵢ)·Xᵢⱼ          ∂L/∂b = (1/n) Σᵢ (pᵢ − yᵢ)
```

`Σᵢ Xᵢⱼ(pᵢ − yᵢ)` là tích vô hướng của **cột j** của X với `p − y`, tức phần tử thứ j của `Xᵀ(p − y)` (cùng lập luận như module 01, mục 4):

```
L = −(1/n) Σ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ]
∇_w L = (1/n) Xᵀ(p − y)        ∇_b L = mean(p − y)

shape:  Xᵀ (d, n) @ (p − y) (n,) = (d,)   ✓ cùng shape với w;    mean(p − y) là một số, như b
```

- Gradient có dạng giống hệt linear regression: (dự đoán − thật) × đặc trưng.

Chính xác hơn: so với `(2/n)X̃ᵀ(X̃w − y)` của module 01 (ở đó X̃ là X thêm cột toàn 1, shape `(n, d+1)`, và w gộp cả bias, `w = [b, w₁, …, w_d]`, như module 01, mục 1.1) chỉ khác hệ số 2 (do bình phương) và "dự đoán" ở đây là xác suất p.

**Hệ quả.** Tại cực tiểu, `∂L/∂b = 0` nghĩa là `mean(p) = ȳ`: khi có bias không bị phạt, trung bình xác suất dự đoán trên tập train bằng đúng tỉ lệ positive. Riêng khi w = 0: `σ(b) = ȳ`, tức `b = log(ȳ/(1 − ȳ))`, với điều kiện `0 < ȳ < 1` (nếu mọi nhãn cùng một lớp, ȳ = 0 hoặc 1, thì không có b hữu hạn).

### 4.3. Tính lồi

- Đến từ MLE với y ~ Bernoulli(p).
- Lồi theo w → GD hội tụ về nghiệm toàn cục.

Dòng thứ hai cần thêm điều kiện. Đúng hơn: L **lồi** theo (w, b), nên mọi điểm có gradient bằng 0 là cực tiểu toàn cục (module 00, mục 3); GD với η đủ nhỏ (mục 5.4) làm L giảm về giá trị nhỏ nhất, và hội tụ về một nghiệm **nếu nghiệm tồn tại** (mục 4.4 là trường hợp không tồn tại).

<details><summary>Vì sao L lồi (ma trận đạo hàm bậc hai)</summary>

Đạo hàm bậc hai của ℓᵢ theo zᵢ là `d(p − y)/dz = p(1 − p) > 0`. Gộp θ = (w, b), viết `uᵢ = [xᵢ; 1]` (xᵢ thêm số 1 vào cuối) thì `zᵢ = uᵢᵀθ`, và ma trận đạo hàm bậc hai của L là

```
H = (1/n) Σᵢ pᵢ(1 − pᵢ) · uᵢ uᵢᵀ          shape (d+1, d+1)
vᵀHv = (1/n) Σᵢ pᵢ(1 − pᵢ) · (uᵢᵀv)² ≥ 0   với mọi v
```

H nửa xác định dương tại mọi điểm nên L lồi. Cộng `(λ/2)‖w‖²` với λ > 0 thêm `λ·Σⱼ vⱼ²` (phần w của v) vào vᵀHv: tổng bằng 0 buộc phần w bằng 0, rồi số hạng đầu buộc phần b bằng 0. Vậy J **lồi ngặt** khi λ > 0, có nhiều nhất một cực tiểu.
</details>

Khác linear regression, phương trình `Xᵀ(σ(Xw + b) − y) = 0` **không có nghiệm dạng đóng** vì σ phi tuyến. Phải dùng phương pháp lặp: gradient descent (mục 5), hoặc Newton, L-BFGS (dùng thêm thông tin độ cong) như scikit-learn.

### 4.4. Dữ liệu tách được hoàn toàn

Nếu dữ liệu tách tuyến tính hoàn toàn, ‖w‖ → ∞ khi tối ưu. Regularization L2 giữ w hữu hạn.

Lý do: nếu có siêu phẳng chia đúng mọi mẫu và không mẫu nào nằm trên nó, nhân w và b với hệ số càng lớn thì mọi pᵢ càng gần nhãn đúng, L càng gần 0 nhưng không bao giờ đạt 0, nên không có điểm nhỏ nhất và GD tăng w mãi. Ví dụ: đổi nhãn học sinh thành `y = [0, 0, 0, 1, 1, 1]` (tách được tại x = 0), GD với η = 0.5, λ = 0:

| Số bước | 10 | 100 | 1000 | 10000 |
|---|---|---|---|---|
| w | 1.488 | 3.067 | 5.158 | 7.424 |
| L | 0.0883 | 0.0159 | 0.0019 | 0.0002 |

w tăng chậm nhưng không dừng, xác suất trở nên cực đoan. Với λ = 0.1, GD dừng ở `w ≈ 1.3247`. Tách được hoàn toàn hay gặp khi d lớn so với n.

## 5. Gradient descent có L2

### 5.1. Hàm mục tiêu và gradient

Thêm L2 (không phạt bias b):

```
J = L + (λ/2)‖w‖²
∇_w J = (1/n) Xᵀ(p − y) + λw    ∇_b J = mean(p − y)    # bias không có số hạng λ
```

Đạo hàm của `(λ/2)Σⱼ wⱼ²` theo wⱼ là `λwⱼ`; hệ số ½ chỉ để triệt tiêu số 2. Lý do không phạt bias như module 01, mục 8.2: bias chỉ dời ranh giới, phạt nó kéo mô hình về `p = 0.5` bất kể tỉ lệ lớp thật; hệ quả `mean(p) = ȳ` (mục 4.2) cũng chỉ đúng khi bias không bị phạt.

> **Nhắc lại — gradient descent** (chi tiết: module 00, mục 4; module 01, mục 5). Lặp `θ ← θ − η·∇J(θ)`: đi ngược hướng gradient, η là độ dài bước. **Batch** GD dùng toàn bộ n mẫu ở mỗi bước.

Một bước GD, cả hai gradient tính tại **cùng** điểm (w, b) hiện tại rồi mới cập nhật cả hai:

```
p   = σ(Xw + b)                                  (n,)
w ← w − η·[ (1/n)Xᵀ(p − y) + λw ]                (d,)
b ← b − η·mean(p − y)                            số
```

### 5.2. Quy ước bài 3 (`LogisticRegressionGD`)

- `fit(X, y)` khởi tạo `w = zeros(d)`, `b = 0`, chạy đúng `n_iters` bước batch GD trên `J = BCE trung bình + (l2/2)‖w‖²`. Sau `fit`, mô hình phải có `self.w` shape `(d,)` và `self.b` là **một số** (float): test đọc thẳng hai thuộc tính này.
- `fit` phải **`return self`**: test gọi nối chuỗi `LogisticRegressionGD(...).fit(X, y).predict(X)` và `.fit(X, y).w`. Thiếu dòng này, `fit` trả `None` và test báo `AttributeError`.
- `predict_proba(X)` trả `P(y = 1 | x)` shape `(n,)`, khác sklearn (trả `(n, 2)`, cột 1 mới là lớp 1).
- `predict(X, threshold=0.5)` trả nhãn 0/1 (số nguyên), `ŷ = 1` khi `p ≥ threshold` (lớn hơn **hoặc bằng**).

Test kiểm chặt, nên làm đúng công thức mục 5.1:

- `test_l2_gradient_check` chạy `n_iters` = 1, 2, 3 và so (w, b) với GD dùng gradient số (module 00, mục 3) của J, lệch tối đa 10⁻⁶: dùng tổng thay trung bình, quên ½ (gradient thành 2λw), hay tính gradient của b bằng w **đã** cập nhật đều bị bắt.
- `test_l2_does_not_penalize_bias` dựng dữ liệu mà w luôn bằng 0 (75% mẫu dương), kiểm b hội tụ về `log(0.75/0.25) = log 3 ≈ 1.0986` dù `l2 = 10`: hệ quả `σ(b) = ȳ` ở mục 4.2.
- `test_l2_matches_sklearn` so với scikit-learn (mục 5.5); `test_logistic_breast_cancer` chuẩn hoá bằng `StandardScaler` rồi đòi accuracy trên test > 0.95.

### 5.3. Ví dụ số trên dữ liệu học sinh

**Bước đầu bằng tay** (η = 0.5, w = 0, b = 0). Mọi zᵢ = 0 nên mọi pᵢ = 0.5, `L = log 2 ≈ 0.6931`:

```
p − y      = [0.5, −0.5, 0.5, −0.5, −0.5, −0.5]
x·(p − y)  = [−1.5, 1, −0.5, −0.5, −1, −1.5]     tổng = −4
∂J/∂w = −4/6 ≈ −0.6667          ∂J/∂b = mean(p − y) = −1/6 ≈ −0.1667      (λw = 0 vì w = 0)
w = 0 − 0.5·(−0.6667) = 0.3333   b = 0 − 0.5·(−0.1667) = 0.0833
```

Gradient theo w âm vì học sinh ôn nhiều (x > 0) đa số đỗ mà mô hình mới đoán 0.5; gradient theo b âm vì 4/6 học sinh đỗ. **Các bước tiếp theo** (cùng η = 0.5, số tính bằng máy):

| Bước | w (λ = 0) | b (λ = 0) | J (λ = 0) | w (λ = 0.1) | b (λ = 0.1) | J (λ = 0.1) |
|---|---|---|---|---|---|---|
| 0 | 0.0000 | 0.0000 | 0.6931 | 0.0000 | 0.0000 | 0.6931 |
| 1 | 0.3333 | 0.0833 | 0.5206 | 0.3333 | 0.0833 | 0.5262 |
| 2 | 0.4841 | 0.1574 | 0.4750 | 0.4674 | 0.1574 | 0.4889 |
| 3 | 0.5686 | 0.2253 | 0.4545 | 0.5353 | 0.2251 | 0.4728 |
| 10 | 0.7456 | 0.5860 | 0.4078 | 0.6487 | 0.5720 | 0.4345 |
| 50 | 0.9343 | 1.2345 | 0.3788 | 0.7507 | 1.0733 | 0.4155 |
| 200 | 1.0019 | 1.4106 | 0.3777 | 0.7654 | 1.1284 | 0.4153 |

(Với λ = 0, J chính là L.) Bước 1 giống nhau ở hai bên vì λw = 0 khi w = 0; J khác nhau do khoản phạt `0.05·0.3333² ≈ 0.0056`. λ = 0 hội tụ về `w ≈ 1.0027`, `b ≈ 1.4125` (số dùng ở mục 2.2), J ≈ 0.3777, thấp hơn nhiều so với mốc `log 2`. λ = 0.1 co w còn 0.7654; b cũng đổi dù không bị phạt, vì b tự chỉnh để `mean(p) = 4/6` vẫn đúng. J giảm ở mọi bước, như mục 5.4 bảo đảm.

### 5.4. Learning rate và chuẩn hoá

Lời khuyên của module 01, mục 5.2 và 5.4 áp dụng nguyên vẹn: thử η theo thang 1, 0.3, 0.1, …; vẽ J theo bước; **chuẩn hoá** đặc trưng với mean, std tính trên train (module 00, mục 1).

Một cận đủ (chấp nhận, không chứng minh): vì `p(1 − p) ≤ 1/4`, độ cong của J không vượt quá

```
M = eig_max(X̃ᵀX̃) / (4n) + λ        (X̃ = X thêm cột 1; eig_max là trị riêng lớn nhất, module 00, mục 2)
```

và GD với `0 < η < 2/M` làm J giảm sau mỗi bước, tiến về giá trị nhỏ nhất. Đây là điều kiện **đủ**, không cần. Dữ liệu học sinh có `X̃ᵀX̃ = [[6, 0], [0, 28]]`, nên với λ = 0 thì `M = 28/24 ≈ 1.167`, cận `η < 2/M ≈ 1.714`; η = 0.5 an toàn. Đặc trưng thang đo lớn làm `eig_max` lớn và cận rất nhỏ: lý do test bài 3 chuẩn hoá dữ liệu trước khi dùng `lr = 0.1`.

### 5.5. Liên hệ với tham số `C` của scikit-learn

sklearn tối thiểu `C · Σᵢ lossᵢ + ½‖w‖²` (tổng, không chia n), nên với loss trung bình `J` ở trên thì `C = 1/(n·λ)`. Chia n chỉ đổi thang đo: cùng một `C` ứng với `λ` nhỏ dần khi có thêm dữ liệu.

Kiểm: chia hàm của sklearn cho `C·n > 0` (không đổi nghiệm) được `(1/n)Σᵢ lossᵢ + (1/(2Cn))‖w‖²`, khớp J khi `λ = 1/(Cn)`. Nhớ chiều ngược: **C lớn là phạt nhẹ**. sklearn cũng không phạt intercept với solver mặc định. `test_l2_matches_sklearn` dùng đúng quan hệ này (`n = 200`, `l2 = 0.1`, `C = 1/20`), đòi w, b khớp tới 10⁻⁴.

## 6. Nhiều lớp: One-vs-Rest và softmax regression

Khi nhãn là một trong `K > 2` lớp (`y ∈ {0, …, K−1}`), có hai cách phổ biến.

### 6.1. One-vs-Rest

- **One-vs-Rest**: huấn luyện K mô hình nhị phân.

Mô hình thứ k học "lớp k hay không" (nhãn 1 cho lớp k, 0 cho mọi lớp khác); khi dự đoán, chọn lớp có xác suất lớn nhất. Đơn giản, dùng lại mục 1–5, nhưng K xác suất không cộng lại bằng 1 và mỗi mô hình con thấy dữ liệu mất cân bằng.

### 6.2. Softmax regression

- **Softmax regression** (multinomial): `P(y=k|x) = softmax(Wx + b)_k`, loss = categorical cross-entropy trung bình `−(1/n) Σᵢ log p_{i, yᵢ}`. Gradient: `Xᵀ(P − Y_onehot) / n`. Chính là lớp cuối của mạng nơ-ron phân loại.

Dòng trên viết tắt; dưới đây ghi rõ shape. Để gọn, **gộp bias** như module 01, mục 1.1: X̃ là X thêm cột toàn 1, shape `(n, d+1)`; mọi tham số nằm trong W̃ shape `(d+1, K)`, cột k là (bias, trọng số) của lớp k.

```
Z = X̃W̃                      (n, d+1) @ (d+1, K) = (n, K)      Zᵢₖ: điểm của mẫu i cho lớp k
P = softmax(Z) theo từng hàng (n, K)                           Pᵢₖ = P(yᵢ = k | xᵢ), mỗi hàng tổng 1
Y = one-hot của y            (n, K)                           Yᵢₖ = 1[yᵢ = k]
L = −(1/n) Σᵢ Σₖ Yᵢₖ log Pᵢₖ = −(1/n) Σᵢ log P_{i, yᵢ}
```

**One-hot** của nhãn yᵢ là vector dài K, bằng 1 ở vị trí yᵢ, 0 ở chỗ khác (K = 3: nhãn 2 thành `[0, 0, 1]`), nên cross-entropy chỉ giữ −log xác suất của lớp đúng, như mục 3.2.

> **Nhắc lại — softmax và log-sum-exp** (chi tiết: module 00, mục 5). `softmax(z)ₖ = exp(zₖ)/Σₘ exp(zₘ)` (m chạy qua K lớp): dương, tổng 1, giữ thứ tự; tính ổn định bằng cách trừ max của từng hàng. `LSE(z) = log Σₘ exp(zₘ)`, và `log softmax(z)ₖ = zₖ − LSE(z)`.

Với K = 2, `softmax([z₀, z₁])₁ = σ(z₁ − z₀)`: logistic regression là softmax regression hai lớp. Cộng cùng một vector vào mọi cột của W̃ không đổi P, nên nghiệm không duy nhất nếu không có regularization.

### 6.3. Gradient của softmax cross-entropy

Một mẫu: vector điểm z shape `(K,)`; nhãn đúng y là một số nguyên trong `{0, …, K−1}`; one-hot Y shape `(K,)`; xác suất `P = softmax(z)` shape `(K,)`. Trong mục này Y, P là của **một** mẫu, không phải ma trận `(n, K)` như mục 6.2. Dùng `log softmax(z)_y = z_y − LSE(z)`:

```
ℓ = −log softmax(z)_y = −z_y + LSE(z)
∂LSE/∂zₖ = exp(zₖ) / Σₘ exp(zₘ) = softmax(z)ₖ = Pₖ
∂(−z_y)/∂zₖ = −1[k = y] = −Yₖ
⇒  ∂ℓ/∂zₖ = Pₖ − Yₖ          (vector: P − Y, shape (K,))
```

Lại là "dự đoán − thật", như mục 4.1. Với n mẫu, `∂L/∂Zᵢₖ = (Pᵢₖ − Yᵢₖ)/n`. Vì `Zᵢₖ = Σⱼ X̃ᵢⱼW̃ⱼₖ`, đạo hàm theo W̃ⱼₖ chỉ đến từ cột k của Z:

```
∂L/∂W̃ⱼₖ = (1/n) Σᵢ X̃ᵢⱼ (Pᵢₖ − Yᵢₖ)   ⇒   ∇_W̃ L = (1/n) X̃ᵀ(P − Y)
shape: (d+1, n) @ (n, K) = (d+1, K)   ✓ cùng shape với W̃
```

Đây là dòng "Gradient: `Xᵀ(P − Y_onehot) / n`" ở trên, với X̃ thay X vì bias đã gộp. Module 10 dùng đúng kết quả này cho lớp cuối của mạng nơ-ron, dưới tên `dZ = (P − Y)/n`.

**Ví dụ số.** Một mẫu có `z = [0, 1, 3]` (ví dụ của module 00), nhãn đúng là lớp 0:

```
P = softmax(z) ≈ [0.0420, 0.1142, 0.8438]          Y = [1, 0, 0]
ℓ = −log 0.0420 ≈ 3.1698                           (mô hình tin nhầm vào lớp 2)
P − Y ≈ [−0.9580, 0.1142, 0.8438]                  (tổng bằng 0 vì P và Y đều có tổng 1)
```

GD trừ η lần gradient: điểm của lớp đúng tăng mạnh, điểm của lớp 2 (đang bị tin nhầm) giảm mạnh nhất, lớp 1 giảm nhẹ.

## 7. Confusion matrix, precision, recall, F1

Từ đây mô hình đã cho ra **điểm số** `sᵢ` cho mỗi mẫu (thường là xác suất pᵢ); ta học cách đánh giá và chọn ngưỡng. Các metric chỉ cần nhãn thật và điểm số, không quan tâm mô hình là gì.

**Ví dụ chạy suốt mục 7–10.** Mười bệnh nhân, nhãn 1 là có bệnh, đã sắp theo điểm giảm dần:

```
s = [0.95, 0.85, 0.80, 0.70, 0.60, 0.55, 0.45, 0.30, 0.20, 0.10]
y = [   1,    1,    0,    1,    0,    1,    0,    0,    0,    0]       n₊ = 4, n₋ = 6
```

### 7.1. Confusion matrix (bài 4)

Với một ngưỡng, mỗi mẫu rơi vào đúng một trong bốn ô: **TP** (true positive: đoán dương, đúng), **FP** (false positive: đoán dương, sai), **FN** (false negative: đoán âm, sai), **TN** (true negative: đoán âm, đúng). Chữ thứ hai là dự đoán, chữ thứ nhất nói dự đoán đúng hay sai.

Confusion matrix (nhị phân, lớp 1 = positive):

|  | Dự đoán 0 | Dự đoán 1 |
|---|---|---|
| **Thật 0** | TN | FP |
| **Thật 1** | FN | TP |

Hàng là nhãn thật, cột là dự đoán, cùng xếp 0 rồi 1. Quy ước bài 4: trả mảng `[[TN, FP], [FN, TP]]` kiểu **số nguyên**, đúng thứ tự trên (cũng là thứ tự của `sklearn.metrics.confusion_matrix` với nhãn 0/1). Mỗi ô đếm được bằng mặt nạ boolean: FP là số vị trí mà nhãn thật bằng 0 **và** dự đoán bằng 1 (toán tử `&`, module 00, mục 6). Tổng bốn ô bằng n; hàng dưới cộng lại là n₊, hàng trên là n₋.

Ví dụ bệnh nhân với ngưỡng 0.5: sáu người đầu bị đoán dương, gồm 4 có bệnh và 2 không, nên `TP = 4, FP = 2, FN = 0, TN = 4`, confusion matrix `[[4, 2], [0, 4]]`, accuracy `(TP + TN)/n = 0.8`.

### 7.2. Precision, recall, F1, TPR, FPR (bài 5)

```
precision = TP / (TP + FP)       trong những mẫu bị báo dương, bao nhiêu thật sự dương
recall    = TP / (TP + FN)       trong những mẫu thật sự dương, bắt được bao nhiêu
F1        = 2·P·R / (P + R)      trung bình điều hoà của precision P và recall R
TPR       = TP / (TP + FN)       true positive rate, chính là recall (còn gọi sensitivity)
FPR       = FP / (FP + TN)       false positive rate: trong những mẫu thật sự âm, bao nhiêu bị báo nhầm
TNR       = TN / (TN + FP) = 1 − FPR    (specificity)
```

Ở mục này P, R viết tắt cho precision, recall (không liên quan ma trận P của mục 6). Mẫu số của precision là **cột** "dự đoán 1"; của recall là **hàng** "thật 1" (n₊); của FPR là hàng "thật 0" (n₋). Nhầm hàng với cột là lỗi phổ biến nhất.

**Vì sao F1 dùng trung bình điều hoà.** `2/(1/P + 1/R)` bị kéo về số **nhỏ hơn**: P = 1, R = 0.01 cho trung bình cộng 0.505 nhưng F1 ≈ 0.0198, nên mô hình chỉ báo đúng một mẫu chắc chắn nhất không "ăn gian" được. Dạng tương đương: `F1 = 2TP/(2TP + FP + FN)`.

Ví dụ ngưỡng 0.5: precision `4/6 ≈ 0.6667`, recall `4/4 = 1`, F1 `= 2·0.6667·1/1.6667 = 0.8`, FPR `= 2/6 ≈ 0.3333`.

### 7.3. Khi mẫu số bằng 0

- Không mẫu nào bị đoán dương (`TP + FP = 0`): precision không xác định.
- Không có mẫu dương thật (`TP + FN = 0`): recall không xác định.
- `P + R = 0` (khi TP = 0): F1 không xác định.

Quy ước bài 5: **giá trị nào có mẫu số bằng 0 thì trả 0.0**, và trả bộ ba số thực `(precision, recall, f1)`. Test có `y_true = [1, 1]`, `y_pred = [0, 0]`: TP = FP = 0, FN = 2, nên precision là 0/0, recall `= 0/2`, F1 là 0/0; kết quả phải đúng `(0.0, 0.0, 0.0)`. Kiểm mẫu số trước khi chia thay vì để NumPy ra `nan`. scikit-learn làm giống vậy (kèm cảnh báo, chỉnh bằng tham số `zero_division`).

### 7.4. Ngưỡng tạo ra đánh đổi

Ngưỡng 0.5 không bắt buộc: hạ ngưỡng → recall ↑, precision ↓.

Bảng dưới duyệt ngưỡng t qua **từng giá trị điểm** của ví dụ bệnh nhân (dự đoán dương khi `s ≥ t`), thêm hàng đầu là ngưỡng lớn hơn mọi điểm. Mục 8–10 đều đọc từ bảng này.

| t | TP | FP | FN | TN | Precision | Recall = TPR | FPR |
|---|---|---|---|---|---|---|---|
| > 0.95 | 0 | 0 | 4 | 6 | 0 (quy ước) | 0 | 0 |
| 0.95 | 1 | 0 | 3 | 6 | 1 | 0.25 | 0 |
| 0.85 | 2 | 0 | 2 | 6 | 1 | 0.5 | 0 |
| 0.80 | 2 | 1 | 2 | 5 | 0.6667 | 0.5 | 0.1667 |
| 0.70 | 3 | 1 | 1 | 5 | 0.75 | 0.75 | 0.1667 |
| 0.60 | 3 | 2 | 1 | 4 | 0.6 | 0.75 | 0.3333 |
| 0.55 | 4 | 2 | 0 | 4 | 0.6667 | 1 | 0.3333 |
| 0.45 | 4 | 3 | 0 | 3 | 0.5714 | 1 | 0.5 |
| 0.30 | 4 | 4 | 0 | 2 | 0.5 | 1 | 0.6667 |
| 0.20 | 4 | 5 | 0 | 1 | 0.4444 | 1 | 0.8333 |
| 0.10 | 4 | 6 | 0 | 0 | 0.4 | 1 | 1 |

- Hạ ngưỡng chỉ **thêm** mẫu vào nhóm đoán dương, nên TP, FP không giảm: recall và FPR không giảm.
- Precision **không** đơn điệu (0.75 tại 0.70, 0.6 tại 0.60, 0.6667 tại 0.55): nó dao động khi lần lượt gặp mẫu dương và âm.
- Ngưỡng nằm giữa hai điểm liên tiếp cho cùng kết quả với điểm lớn hơn ngay trên nó: t = 0.5 giống hệt t = 0.55.

## 8. ROC và ROC-AUC

### 8.1. Đường ROC

**Đường ROC** (Receiver Operating Characteristic) vẽ mọi cặp `(FPR, TPR)` khi ngưỡng chạy từ rất cao (điểm `(0, 0)`, không ai bị đoán dương) xuống rất thấp (điểm `(1, 1)`). Lấy hai cột cuối của bảng mục 7.4 theo ngưỡng giảm dần: mỗi mẫu dương làm đường đi **lên** `1/n₊`, mỗi mẫu âm làm đường đi **sang phải** `1/n₋`.

```
1.00 |            #########################
     |            #                 . .
0.75 |      #######             . .
     |      #               . .
0.50 |#######         . . .
     |#           . .
0.25 |#       . .
     |#   . .
0.00 |# .
     +------+-----+-----+-----+-----+-----+--> FPR
     0    1/6   2/6   3/6   4/6   5/6    1
```

(Trục dọc là TPR; `#` là đường ROC của ví dụ; `.` là đường chéo của mô hình đoán ngẫu nhiên.) Mô hình hoàn hảo đi thẳng lên `(0, 1)` rồi sang phải; mô hình cho điểm ngẫu nhiên đi quanh đường chéo, vì tỉ lệ bị báo trong nhóm dương và nhóm âm như nhau.

### 8.2. ROC-AUC và công thức cặp (bài 6)

**ROC-AUC** (Area Under the Curve) là diện tích dưới đường ROC, từ 0 đến 1. Nghĩa xác suất: lấy ngẫu nhiên một mẫu dương và một mẫu âm, AUC là xác suất mẫu dương được chấm điểm **cao hơn**, tính nửa nếu bằng điểm:

```
AUC = (1/(n₊·n₋)) · Σ_{mẫu dương a} Σ_{mẫu âm c} ( 1[s_a > s_c] + 0.5·1[s_a = s_c] )
```

Đây là công thức gợi ý trong docstring bài 6. Vì sao bằng diện tích: chia hình vuông đơn vị thành lưới `n₊ × n₋` ô, mỗi ô một cặp (dương a, âm c). Khi đường đi sang phải qua mẫu âm c, phần dưới đường ở cột đó gồm đúng các ô của những mẫu dương đã đi qua, tức có điểm cao hơn c. Cặp bằng điểm làm đường đi **chéo**, cắt ô làm đôi: lý do có 0.5.

**Ví dụ bệnh nhân.** Với mỗi mẫu dương, đếm mẫu âm có điểm thấp hơn: 0.95 thắng cả 6, 0.85 thắng 6, 0.70 thắng 5 (thua 0.80), 0.55 thắng 4 (thua 0.80, 0.60). AUC `= (6 + 6 + 5 + 4)/(4·6) = 21/24 = 0.875`, bằng số ô dưới đường ROC ở hình trên.

- AUC chỉ phụ thuộc **thứ tự** điểm số: bình phương mọi điểm (khi mọi điểm số ≥ 0, như xác suất p), hay dùng z thay p, không đổi AUC. Vì thế AUC không nói gì về việc xác suất có đúng hay không.
- AUC không phụ thuộc ngưỡng: nó tóm tắt mọi ngưỡng cùng lúc. AUC = 0.5 là ngẫu nhiên; AUC < 0.5 là xếp hạng ngược, đảo dấu điểm cho `1 − AUC`.
- Cần ít nhất một mẫu mỗi lớp; nếu không, `n₊·n₋ = 0` và AUC không xác định (sklearn trả `nan` kèm cảnh báo). Test bài 6 luôn có đủ hai lớp.

Cài theo công thức cặp: tách điểm nhóm dương và nhóm âm bằng mặt nạ, rồi so mọi cặp; nhờ broadcasting (module 00, mục 6), so mảng shape `(n₊, 1)` với mảng shape `(1, n₋)` cho ma trận True/False `(n₊, n₋)`. Bộ nhớ `O(n₊·n₋)`, đủ cho bài tập (test dùng n = 300); với hàng triệu mẫu, công thức thứ hạng (mục 8.3) chỉ tốn `O(n log n)` để sắp xếp.

### 8.3. Công thức thứ hạng (Mann–Whitney)

**AUC theo thứ hạng** (Mann–Whitney): xếp hạng điểm số tăng dần (hạng từ 1, điểm bằng nhau lấy hạng trung bình),
`AUC = (Σ hạng của positive − n₊(n₊+1)/2) / (n₊ · n₋)`.

**Vì sao đúng (khi không có điểm bằng nhau).** Hạng của mẫu dương a bằng 1 cộng số mẫu (âm và dương) đứng dưới nó. Cộng theo mọi mẫu dương:

```
Σ hạng của positive = n₊ + Σ_a (số âm dưới a) + Σ_a (số dương dưới a)
                    = n₊ + (số cặp dương > âm) + (0 + 1 + … + (n₊ − 1))
                    = (số cặp dương > âm) + n₊(n₊ + 1)/2
```

Trừ `n₊(n₊+1)/2` còn đúng số cặp dương thắng âm; chia `n₊·n₋` là AUC. Đại lượng `U = Σ hạng của positive − n₊(n₊+1)/2` là thống kê **Mann–Whitney U** của thống kê học, nên `AUC = U/(n₊·n₋)`. Khi có điểm bằng nhau, hạng trung bình làm mỗi cặp dương–âm bằng điểm được tính đúng 0.5, khớp công thức cặp.

**Ví dụ có điểm bằng nhau.** `s = [0.3, 0.5, 0.5, 0.8, 0.9]`, `y = [0, 1, 0, 1, 0]` (n₊ = 2, n₋ = 3):

```
hạng tăng dần:  0.3 → 1,  0.5 và 0.5 → (2 + 3)/2 = 2.5 mỗi điểm,  0.8 → 4,  0.9 → 5
Σ hạng positive = 2.5 + 4 = 6.5;   trừ n₊(n₊+1)/2 = 3  →  U = 3.5;   AUC = 3.5/(2·3) ≈ 0.5833
công thức cặp:  dương 0.5: thắng 0.3 (1), hoà 0.5 (0.5), thua 0.9 (0) → 1.5
                dương 0.8: thắng 0.3, 0.5 (2), thua 0.9 → 2;      (1.5 + 2)/6 ≈ 0.5833 ✓
```

Test bài 6 làm tròn điểm tới một chữ số thập phân để tạo nhiều điểm bằng nhau rồi so với `sklearn.metrics.roc_auc_score`: quên phần 0.5 cho cặp hoà sẽ lệch.

## 9. Đường Precision–Recall và PR-AUC

### 9.1. Đường PR và mốc so sánh

**Đường Precision–Recall** vẽ precision (trục dọc) theo recall (trục ngang) khi ngưỡng giảm dần, lấy từ bảng mục 7.4. Vì precision không đơn điệu, đường PR có răng cưa.

Mô hình cho điểm ngẫu nhiên có precision xấp xỉ **tỉ lệ positive** ở mọi ngưỡng (báo ngẫu nhiên thì tỉ lệ đúng trong nhóm bị báo bằng tỉ lệ dương chung); với ví dụ bệnh nhân là 0.4. Precision không dùng TN, nên đường PR không được "tô đẹp" bởi một khối lớn mẫu âm dễ đoán: lý do PR-AUC hợp với dữ liệu mất cân bằng (mục 11).

### 9.2. Average precision (bài 7)

**PR-AUC dạng average precision (AP).** Sắp điểm giảm dần, lấy mỗi giá trị điểm phân biệt làm một ngưỡng (dự đoán dương khi `score ≥ ngưỡng`; các điểm bằng nhau đi chung một ngưỡng), tính precision `P_n` và recall `R_n` tại từng ngưỡng:

```
AP = Σₙ (R_n − R_{n−1}) · P_n        R_0 = 0
```

Ở đây chỉ số dưới n là **số thứ tự của ngưỡng** (ngưỡng thứ 1 là điểm cao nhất), không phải số mẫu; giữ cách viết của docstring bài 7. `R_n − R_{n−1}` là phần recall tăng thêm ở ngưỡng thứ n, nên chỉ ngưỡng bắt thêm mẫu dương mới đóng góp: mỗi đoạn recall tăng thêm nhân với precision tại ngưỡng đạt được nó, tức diện tích **bậc thang** dưới đường PR.

Đây là tổng bậc thang, không nội suy hình thang (nội suy tuyến tính giữa các điểm PR cho kết quả quá lạc quan). Khớp `sklearn.metrics.average_precision_score`. Mốc so sánh của mô hình ngẫu nhiên là tỉ lệ positive (với ROC-AUC là 0.5), nên AP = 0.3 có thể là tốt khi positive chỉ chiếm 1%.

**Ví dụ bệnh nhân** (bảng mục 7.4, chỉ các ngưỡng làm recall tăng):

```
t = 0.95:  R 0 → 0.25,   P = 1        đóng góp 0.25·1      = 0.25
t = 0.85:  R → 0.5,      P = 1        đóng góp 0.25·1      = 0.25
t = 0.70:  R → 0.75,     P = 0.75     đóng góp 0.25·0.75   = 0.1875
t = 0.55:  R → 1,        P = 0.6667   đóng góp 0.25·0.6667 ≈ 0.1667
AP ≈ 0.8542        (mốc ngẫu nhiên: 0.4)
```

Ngưỡng 0.80, 0.60, 0.45, … không đóng góp, nhưng FP chúng thêm vào kéo precision của các ngưỡng sau xuống. Quy ước bài 7: giả sử có ít nhất một positive (để chia cho n₊ khi tính recall), trả về một số.

### 9.3. Vì sao điểm bằng nhau phải đi chung một ngưỡng

Ngưỡng chỉ tách được hai mẫu khác điểm. Các mẫu cùng điểm luôn cùng được đoán dương hoặc cùng âm, nên những điểm PR "giữa nhóm hoà" không ngưỡng nào đạt được. Nếu xử lý từng mẫu một sau khi sắp xếp, kết quả phụ thuộc thứ tự tuỳ ý trong nhóm hoà. Ví dụ `s = [0.9, 0.6, 0.6, 0.6, 0.3]`, `y = [1, 0, 1, 1, 0]`:

```
Đúng (gộp nhóm 0.6):   t = 0.9: R = 1/3, P = 1;   t = 0.6: R = 1, P = 3/4
                       AP = (1/3)·1 + (2/3)·(3/4) ≈ 0.8333            (khớp sklearn)
Sai, nhóm hoà xếp âm trước:  P lần lượt 1, 1/2, 2/3, 3/4 tại R = 1/3, 1/3, 2/3, 1
                       AP = (1/3)·1 + (1/3)·(2/3) + (1/3)·(3/4) ≈ 0.8056
Sai, nhóm hoà xếp dương trước:  AP = 1
```

Cùng dữ liệu mà ra ba số: chỉ cách gộp đúng định nghĩa. Khi gộp, với mỗi giá trị điểm phân biệt, đếm TP, FP của **toàn bộ** các mẫu có điểm ≥ giá trị đó. Test bài 7 có dữ liệu làm tròn điểm để tạo nhiều điểm hoà, và một trường hợp nhỏ mà cài không gộp sẽ lệch sklearn.

## 10. Chọn ngưỡng theo chi phí

### 10.1. Thử mọi ứng viên (bài 8)

**Chọn ngưỡng theo chi phí.** Khi biết giá của từng loại sai, chọn ngưỡng `t` làm nhỏ nhất

```
cost(t) = c_FN · FN(t) + c_FP · FP(t)
```

với `c_FN`, `c_FP` là chi phí của một FN, một FP: bỏ sót một bệnh nhân tốn điều trị muộn, báo nhầm tốn một lần xét nghiệm thêm.

Mọi ngưỡng cho cùng tập dự đoán dương như một giá trị trong `unique(scores)`, cộng thêm trường hợp dự đoán toàn âm (ngưỡng > max). Chỉ cần thử các ứng viên đó, mỗi ứng viên O(n).

Lý do: tập `{i : sᵢ ≥ t}` chỉ đổi khi t vượt qua một giá trị điểm (mục 7.4). Thiếu ứng viên "toàn âm" là sai: khi FP rất đắt, không báo ai có thể là tốt nhất, và không giá trị nào trong `unique(scores)` cho kết quả đó. Ứng viên này là bất kỳ số nào lớn hơn max, kể cả `np.inf`. Một vòng lặp qua các ứng viên là đủ cho bài tập.

**Ví dụ bệnh nhân với `c_FN = 5`, `c_FP = 1`**, lấy cột FN, FP của bảng mục 7.4:

```
t:     > 0.95  0.95  0.85  0.80  0.70  0.60  0.55  0.45  0.30  0.20  0.10
cost:      20    15    10    11     6     7     2     3     4     5     6
```

Ngưỡng tốt nhất là 0.55, chi phí 2 (bắt cả 4 người bệnh, 2 báo nhầm). Quy ước bài 8: dự đoán dương khi `scores >= threshold`; trả bộ `(threshold, total_cost)`. Nhiều ứng viên cùng chi phí nhỏ nhất thì trả ngưỡng nào trong số đó cũng được: test kiểm chi phí trả về bằng chi phí nhỏ nhất, và chi phí của **chính** ngưỡng trả về (tính lại bằng `scores >= threshold`) khớp con số đó. Test còn có ví dụ mà phương án tốt nhất là dự đoán toàn âm.

### 10.2. Ngưỡng lý thuyết t* và điều kiện của nó

Nếu `p` là xác suất đã hiệu chỉnh tốt, ngưỡng tối ưu lý thuyết là `t* = c_FP / (c_FP + c_FN)`: dự đoán dương khi chi phí kỳ vọng `p·c_FN` của việc bỏ qua vượt chi phí kỳ vọng `(1−p)·c_FP` của báo động nhầm. FN đắt gấp 9 lần FP → `t* = 0.1`. Nên chọn ngưỡng trên tập validation, không trên tập test.

**Dẫn giải.** Mẫu có xác suất dương thật p: đoán âm thì chi phí kỳ vọng `p·c_FN`, đoán dương thì `(1 − p)·c_FP`. Đoán dương có lợi khi

```
(1 − p)·c_FP ≤ p·c_FN   ⇔   c_FP ≤ p·(c_FP + c_FN)   ⇔   p ≥ c_FP / (c_FP + c_FN) = t*
```

(chia hai vế cho `c_FP + c_FN > 0`; dấu bằng thì hai lựa chọn tốn như nhau). Điều kiện để dùng t*:

- **p hiệu chỉnh tốt** (calibrated): trong các mẫu được gán p ≈ 0.3, khoảng 30% thật sự dương. Logistic regression không reweight lớp thường gần như vậy trên dữ liệu giống train; khi dùng `class_weight` (mục 11) thì không.
- Chi phí **không âm, cố định** cho mọi mẫu, `c_FP + c_FN > 0`, đoán đúng không tốn gì.
- Quyết định từng mẫu độc lập, không có ràng buộc kiểu "chỉ được báo tối đa 100 người".

Ví dụ bệnh nhân có `t* = 1/(1 + 5) ≈ 0.167`, ứng với ngưỡng thực 0.20 và chi phí 5, kém xa 0.55 (chi phí 2) của mục 10.1, vì điểm số của ví dụ không hiệu chỉnh. Khi không chắc, thử ứng viên như bài 8 trên **tập validation**.

## 11. Dữ liệu mất cân bằng và chọn metric

Dữ liệu **mất cân bằng** khi một lớp chiếm áp đảo: gian lận thẻ 0.1%, bệnh hiếm 1%. Hai hậu quả:

- **Accuracy đánh lừa.** Với 99% âm, luôn đoán âm có accuracy 0.99 mà recall bằng 0. Thay bằng precision, recall, F1 của lớp dương, PR-AUC, hoặc **balanced accuracy** `= (TPR + TNR)/2` (luôn đoán một lớp cho 0.5).
- **ROC-AUC có thể trông đẹp.** FPR chia cho n₋ rất lớn, nên hàng nghìn báo nhầm vẫn là FPR nhỏ; precision (và PR-AUC) cho thấy ngay phần lớn cảnh báo là nhầm.

Bảng tóm tắt các metric:

| Metric | Công thức | Ý nghĩa |
|---|---|---|
| Accuracy | (TP+TN)/n | Sai lệch khi dữ liệu mất cân bằng |
| Precision | TP/(TP+FP) | Trong những cái báo positive, bao nhiêu đúng? (quan trọng khi FP đắt: lọc spam) |
| Recall (Sensitivity) | TP/(TP+FN) | Bắt được bao nhiêu positive thật? (quan trọng khi FN đắt: chẩn đoán ung thư) |
| F1 | 2PR/(P+R) | Trung bình điều hoà P và R |
| ROC-AUC | Diện tích dưới đường TPR–FPR | Xác suất mô hình xếp một positive ngẫu nhiên cao hơn một negative ngẫu nhiên; không phụ thuộc ngưỡng |
| PR-AUC | Diện tích dưới đường Precision–Recall | Tốt hơn ROC-AUC khi positive rất hiếm |

Chú thích dòng PR-AUC: "tốt hơn" nghĩa là phản ánh rõ hơn chất lượng trên lớp dương hiếm (mục 9.1); hai metric đo hai thứ khác nhau và thường được báo cáo cùng nhau.

**Cách xử lý khi huấn luyện:**

- **Dời ngưỡng** theo chi phí (mục 10): rẻ nhất, mô hình giữ nguyên.
- **Trọng số lớp**: `class_weight="balanced"` của sklearn nhân loss mỗi mẫu với `n/(K·n_k)` (lớp k có `n_k` mẫu). Xác suất bị đẩy về lớp hiếm, không còn hiệu chỉnh tốt.
- **Lấy mẫu lại** (bỏ bớt lớp đông, nhân bản lớp hiếm): chỉ trên **tập train**, nếu không bản sao lọt vào tập test (leakage, module 00, mục 1).
- Chia dữ liệu **theo tầng** (stratify) để mỗi phần giữ tỉ lệ lớp, như `train_test_split(..., stratify=y)` trong test bài 3.

## 12. Ưu, nhược, khi nào dùng

- Ưu: nhanh, ra xác suất, dễ diễn giải hệ số, baseline mạnh cho dữ liệu bảng và văn bản (TF-IDF).
- Nhược: ranh giới tuyến tính (cần tự tạo đặc trưng phi tuyến), nhạy với đặc trưng tương quan và chưa chuẩn hoá.

TF-IDF biến văn bản thành vector đếm từ có trọng số. Đặc trưng tương quan làm hệ số không ổn định (như đa cộng tuyến, module 01, mục 4.2); chưa chuẩn hoá thì GD chậm (mục 5.4) và L2 phạt không công bằng (module 01, mục 8.4).

**Không nên dùng khi:** ranh giới phi tuyến có nhiều tương tác giữa đặc trưng (cây, gradient boosting ở module 05–06 thường tốt hơn trên dữ liệu bảng); dữ liệu ảnh, âm thanh thô (module 10).

## 13. Lỗi hay gặp

| Lỗi | Vì sao sai | Cách tránh |
|---|---|---|
| Sigmoid bằng `np.where` hai công thức | cả hai nhánh tính trên toàn mảng, vẫn tràn số | mặt nạ thật sự hoặc `logaddexp` (mục 2.4) |
| Lấy log của p không kẹp | `log 0 = −inf`, `0·(−inf) = nan` | kẹp vào `[ε, 1 − ε]` (mục 3.3) |
| Gradient dùng tổng thay trung bình, hoặc phạt cả b | lệch công thức J, test bài 3 bắt ngay | mục 5.1, 5.2 |
| Quên `return self` trong `fit` | nối chuỗi `.fit(X, y).predict(X)` gặp `None` | mục 5.2 |
| Nhầm hàng/cột của confusion matrix | precision và recall đổi chỗ | hàng là thật, cột là dự đoán (mục 7.1) |
| Chọn ngưỡng hoặc C trên tập test | điểm test lạc quan | chọn trên validation hoặc cross-validation (mục 14) |
| Tính ROC-AUC từ `predict` (nhãn) | mất thứ hạng, chỉ còn một ngưỡng | dùng xác suất hoặc điểm số |

## 14. scikit-learn

Đoạn dưới chạy được nguyên văn. Dữ liệu breast cancer có nhãn 0 = ác tính; ta đổi lại để lớp 1 là lớp cần phát hiện. Chia ba phần có stratify: train để fit, validation để chọn ngưỡng, test chỉ dùng một lần ở cuối. C được chọn bằng **cross-validation** (CV) chỉ trên train: chia train thành 5 phần gọi là **fold**, lần lượt lấy mỗi fold làm validation và fit trên 4 fold còn lại, lấy điểm trung bình (chi tiết ở module 03); `GridSearchCV` làm việc này cho từng C rồi fit lại mô hình tốt nhất trên toàn bộ train. `StandardScaler` nằm trong `make_pipeline` nên mean, std chỉ học từ dữ liệu đang được fit.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
y = 1 - y                                             # lớp 1 = ác tính, lớp cần phát hiện
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=1 / 3, random_state=0,
                                                  stratify=y_rest)

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
search = GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]}, cv=5, scoring="roc_auc")
search.fit(X_train, y_train)                          # 1) chọn C bằng CV trên train
model = search.best_estimator_
print("C tốt nhất:", search.best_params_["logisticregression__C"])

# 2) chọn ngưỡng trên validation: bỏ sót ác tính (FN) đắt gấp 10 lần báo nhầm (FP)
p_val = model.predict_proba(X_val)[:, 1]              # cột 1 = P(y = 1)
val_cost = {}
for thr in (0.5, 0.3, 0.1):
    tn, fp, fn, tp = confusion_matrix(y_val, (p_val >= thr).astype(int)).ravel()
    val_cost[thr] = int(10 * fn + fp)
best_thr = min(val_cost, key=val_cost.get)
print("chi phí trên validation:", val_cost, "→ chọn ngưỡng", best_thr)

# 3) đo trên test đúng một lần
p_test = model.predict_proba(X_test)[:, 1]
print(classification_report(y_test, (p_test >= best_thr).astype(int), digits=3))
print("ROC-AUC", round(roc_auc_score(y_test, p_test), 4), "| AP", round(average_precision_score(y_test, p_test), 4),
      "| tỉ lệ dương", round(y_test.mean(), 3))
```

Đọc kết quả: ROC-AUC và AP trên test đều trên 0.95 vì bộ dữ liệu này dễ; AP nên so với tỉ lệ dương (khoảng 0.37). `classification_report` in precision, recall, F1 của từng lớp, cùng `macro avg` (trung bình cộng giữa các lớp) và `weighted avg` (trung bình theo số mẫu mỗi lớp). Nhiều lớp: `LogisticRegression` tự dùng softmax (mục 6.2); muốn One-vs-Rest thì bọc trong `sklearn.multiclass.OneVsRestClassifier`. Thêm: `sklearn.metrics.roc_curve`, `precision_recall_curve`, và `sklearn.model_selection.TunedThresholdClassifierCV` để chọn ngưỡng bằng CV.

---

## Câu hỏi ôn tập

1. Dữ liệu 99% âm, 1% dương. Mô hình luôn đoán âm có accuracy bao nhiêu? Nên dùng metric gì?
2. Hệ số w₃ = 0.7. Diễn giải?
3. Vì sao không dùng MSE cho logistic regression?
4. Một mô hình có AUC = 0.5 nghĩa là gì? AUC = 0.2?
5. Bài toán phát hiện gian lận thẻ: ưu tiên precision hay recall? Tại sao?

<details><summary>Đáp án</summary>

1. 99%. Dùng precision/recall/F1 của lớp dương, PR-AUC, hoặc balanced accuracy.
2. Tăng x₃ thêm 1 đơn vị (giữ các biến khác cố định) nhân odds của lớp 1 lên e^0.7 ≈ 2.01 lần.
3. MSE + sigmoid cho hàm mất mát không lồi, có vùng phẳng nên gradient gần 0 khi mô hình sai tự tin → học rất chậm.
4. 0.5 = ngẫu nhiên. 0.2 = xếp hạng ngược (đảo dấu điểm số sẽ thành 0.8) — thường là bug đảo nhãn.
5. Thường ưu tiên recall (bỏ sót gian lận rất đắt), nhưng giữ precision chấp nhận được để không khoá thẻ nhầm quá nhiều. Chọn ngưỡng theo chi phí thực tế.
</details>

## Bài tính tay

**B1.** w = [2, −1], b = 0.5, x = [1, 3]. Tính p và nhãn dự đoán.

**B2.** y_true = [1, 0, 1, 1, 0, 0, 1, 0], y_pred = [1, 0, 0, 1, 1, 0, 1, 0]. Tính TP, FP, FN, TN, precision, recall, F1.

**B3.** Điểm số [0.1, 0.4, 0.35, 0.8], nhãn [0, 0, 1, 1]. Tính AUC.

<details><summary>Đáp án</summary>

**B1.** z = 2 − 3 + 0.5 = −0.5, p = 1/(1+e^{0.5}) ≈ 0.378 → nhãn 0.

**B2.** TP=3, FP=1, FN=1, TN=3. Precision = 0.75, Recall = 0.75, F1 = 0.75.

**B3.** Các cặp (positive, negative): (0.35 vs 0.1) đúng, (0.35 vs 0.4) sai, (0.8 vs 0.1) đúng, (0.8 vs 0.4) đúng → 3/4 = 0.75.
</details>

**B4.** Điểm số [0.9, 0.7, 0.7, 0.4, 0.2], nhãn [1, 0, 1, 1, 0]. Tính ROC-AUC bằng công thức thứ hạng, rồi tính AP (nhớ gộp hai điểm 0.7).

<details><summary>Đáp án B4</summary>

**B4.** n₊ = 3, n₋ = 2. Hạng tăng dần: 0.2 → 1, 0.4 → 2, hai điểm 0.7 → 3.5 mỗi điểm, 0.9 → 5. Σ hạng positive = 5 + 3.5 + 2 = 10.5; trừ 3·4/2 = 6 được U = 4.5; AUC = 4.5/(3·2) = 0.75. AP: ngưỡng 0.9 cho R = 1/3, P = 1; ngưỡng 0.7 (gộp hai mẫu) cho TP = 2, FP = 1, R = 2/3, P = 2/3; ngưỡng 0.4 cho R = 1, P = 3/4; ngưỡng 0.2 không tăng recall. AP = (1/3)(1 + 2/3 + 3/4) = 29/36 ≈ 0.806.
</details>

## Bài tập lập trình (`exercises.py`)

| Bài | Hàm/Lớp | Ý chính | Đọc mục |
|---|---|---|---|
| 1 | `sigmoid(z)` ổn định số | không cảnh báo overflow với z = ±1000; mặt nạ thật hoặc `logaddexp` | 2.1, 2.4 |
| 2 | `binary_cross_entropy(y, p)` | BCE trung bình, kẹp p vào `[eps, 1 − eps]` trước khi lấy log | 3.1, 3.2, 3.3 |
| 3 | `LogisticRegressionGD` (có L2 tuỳ chọn) | batch GD trên BCE + (l2/2)‖w‖², không phạt b; `fit` trả về `self`; `predict_proba` `(n,)`; `predict` dùng `≥` | 2.4, 4.1, 4.2, 5.1, 5.2, 5.3, 5.4, 5.5 |
| 4 | `confusion_matrix(y_true, y_pred)` | `[[TN, FP], [FN, TP]]` kiểu int | 7.1 |
| 5 | `precision_recall_f1(y_true, y_pred)` | mẫu số 0 thì giá trị đó bằng 0.0 | 7.1, 7.2, 7.3 |
| 6 | `roc_auc(y_true, scores)` | so mọi cặp (dương, âm), hoà tính 0.5 | 8.1, 8.2, 8.3 |
| 7 | `pr_auc(y_true, scores)` — average precision bậc thang | AP bậc thang, điểm bằng nhau chung một ngưỡng | 7.2, 7.4, 9.2, 9.3 |
| 8 | `best_threshold_by_cost(y_true, scores, cost_fn, cost_fp)` | ứng viên `unique(scores)` và một ngưỡng > max; dự đoán dương khi `≥` | 7.1, 7.4, 10.1, 10.2 |

Chấm bài: `python run.py 02`. Bài 3 dùng bài 1; bài 5 có thể dùng bài 4. Bài 6–8 chỉ cần NumPy: thử trước trên ví dụ bệnh nhân ở mục 7 và so với bảng mục 7.4.
