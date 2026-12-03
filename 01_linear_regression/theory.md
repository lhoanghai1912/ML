# 01 — Linear Regression, Polynomial, Ridge, Lasso

## Học xong module này bạn làm được gì

- Dẫn công thức OLS một biến và dạng ma trận `X̃ᵀX̃w = X̃ᵀy`, kiểm shape từng dòng; biết vì sao dùng `lstsq`/`solve` chứ không `inv`.
- Cài gradient descent, chọn learning rate, hiểu vì sao phải chuẩn hoá đặc trưng.
- Đọc validation curve để chẩn đoán underfit/overfit; hiểu Ridge, Lasso và thang đo của α.
- Đánh giá bằng MSE, RMSE, MAE, R²; làm hết 7 bài trong `exercises.py`.

## Cần biết trước

- NumPy cơ bản: `shape`, phép toán theo phần tử, `@` (nhân ma trận), `.T`, `np.sum`, `np.mean`.
- Toán phổ thông: hàm số, đạo hàm của đa thức, giải hệ hai phương trình bậc nhất.
- Phần nền đầy đủ ở `00_foundations/theory.md`; các ô **Nhắc lại** trong bài tóm tắt đúng phần cần dùng.

## Bảng ký hiệu

| Ký hiệu | Nghĩa | Shape | Trong code |
|---|---|---|---|
| `n` | số mẫu (số hàng) | số | `X.shape[0]` |
| `d` | số đặc trưng (số cột) | số | `X.shape[1]` |
| `i`, `j` | chỉ số mẫu (hàng), chỉ số đặc trưng (cột) | | |
| `X` | ma trận đặc trưng, hàng i là mẫu thứ i | `(n, d)` | `X` |
| `x` | một đặc trưng duy nhất | `(n,)` | `x` |
| `y` | nhãn (giá trị thật) | `(n,)` | `y` |
| `X̃` | X thêm cột toàn số 1 ở bên trái | `(n, d+1)` | kết quả `add_bias(X)` |
| `x̃ᵢ` | mẫu thứ i thêm số 1 đứng đầu, viết thành vector cột; `x̃ᵢᵀ` là hàng i của X̃ | `(d+1,)` | `Xb[i]` |
| `w` | vector tham số, `w[0]` là bias, `w[1:]` là trọng số | `(d+1,)` | `w` |
| `ŷ` | dự đoán, `ŷ = X̃w`, tức `ŷᵢ = x̃ᵢᵀw` | `(n,)` | `y_pred` |
| `e` | phần dư (residual), `e = y − ŷ` | `(n,)` | |
| `x̄`, `ȳ` | trung bình của x, của y | số | `x.mean()`, `y.mean()` |
| `η` | learning rate (tốc độ học) | số | `lr` |
| `α` | hệ số regularization của Ridge, Lasso | số | `alpha` |
| `p` | bậc đa thức | số | `degree` |
| `I` | ma trận đơn vị: đường chéo bằng 1, ô khác bằng 0; `IA = AI = A` | `(d+1, d+1)` | `np.eye(d + 1)` |
| `I'` | giống `I` nhưng ô `[0, 0]` bằng 0 | `(d+1, d+1)` | |
| `‖v‖₂²` | tổng bình phương các phần tử: `Σ vⱼ²` | số | `np.sum(v**2)` |
| `‖v‖₁` | tổng trị tuyệt đối các phần tử: Σ \|vⱼ\| | số | `np.sum(np.abs(v))` |

Trong ví dụ **một biến** (mục 3, mục 8) ta viết riêng `b` (bias, hệ số chặn) và `w` (độ dốc): `ŷ = b + w·x`. Dạng ma trận gộp cả hai vào `w = [b, w₁, …, w_d]`.

## Mục lục

1. Bài toán hồi quy và mô hình tuyến tính
2. Hàm mất mát: vì sao là tổng bình phương
3. OLS một biến: dẫn công thức từng bước
4. OLS nhiều biến: gradient dạng ma trận và normal equation
5. Gradient descent
6. Polynomial regression
7. Bias–variance và validation curve
8. Regularization: Ridge và Lasso
9. Đánh giá: MSE, RMSE, MAE, R²
10. Giả định, khi nào dùng và không dùng
11. Lỗi hay gặp
12. scikit-learn

Cuối file: câu hỏi ôn tập, bài tính tay, bảng bài tập lập trình.

---

## 1. Bài toán hồi quy và mô hình tuyến tính

**Hồi quy** (regression) là dự đoán một **con số** từ các đặc trưng, ví dụ giá nhà từ diện tích. Khác với phân loại (module 02), nhãn y là số thực.

**Ví dụ chạy suốt bài.** Bốn căn nhà, x là diện tích (đơn vị chục m²), y là giá (tỷ đồng):

```
x = [1, 2, 3, 4]      (10 m², 20 m², 30 m², 40 m²)
y = [2, 3, 5, 6]
```

Mô hình tuyến tính một biến đoán `ŷ = b + w·x`: w là "mỗi chục m² thêm bao nhiêu tỷ", b là phần giá không phụ thuộc diện tích. Với d đặc trưng, `ŷ = b + w₁x₁ + … + w_d·x_d`: một đường thẳng (d = 1), mặt phẳng (d = 2), tổng quát là **siêu phẳng**. Học mô hình là chọn b và các wⱼ để siêu phẳng đi "gần" dữ liệu nhất.

### 1.1. Mẹo gộp bias vào w (bài 1)

Viết b riêng làm công thức rườm rà. Mẹo: thêm vào X một cột toàn số 1 ở **bên trái**, gọi là X̃. Khi đó `b·1 + w₁x₁ + … = X̃w` với `w = [b, w₁, …, w_d]`:

```
X = [[x₁₁, x₁₂],         X̃ = [[1, x₁₁, x₁₂],        w = [b, w₁, w₂]
     [x₂₁, x₂₂],   →          [1, x₂₁, x₂₂],
     [x₃₁, x₃₂]]              [1, x₃₁, x₃₂]]

X̃w = [b + w₁x₁₁ + w₂x₁₂,  b + w₁x₂₁ + w₂x₂₂,  b + w₁x₃₁ + w₂x₃₂]
shape:  (n, d)  →  (n, d+1);   (n, d+1) @ (d+1,) = (n,)
```

Vì cột 1 nằm bên trái, `w[0]` là bias; test kiểm đúng thứ tự đó. Hàng i của X̃ là `x̃ᵢᵀ`, nên `ŷᵢ = x̃ᵢᵀw`. Công cụ NumPy: `np.ones((n, 1))` tạo cột toàn 1; `np.hstack([A, B])` ghép theo chiều ngang, cột của A đứng trước. Bẫy: `np.hstack` mảng 1 chiều `(n,)` với mảng 2 chiều sẽ báo lỗi, cột phải có shape `(n, 1)`.

> **Nhắc lại — nhân ma trận và chuyển vị** (chi tiết: module 00, mục 2).
> `(n×k) @ (k×m) = (n×m)`; ma trận `(n×k)` nhân vector `(k,)` cho `(n,)`. Chuyển vị đổi hàng thành cột: `(AB)ᵀ = BᵀAᵀ`, và `vᵀv = Σ vᵢ² = ‖v‖₂²`. Trước mỗi phép `@`, viết shape hai bên ra giấy.

## 2. Hàm mất mát: vì sao là tổng bình phương

Với tham số w, mỗi mẫu có **phần dư** `eᵢ = yᵢ − ŷᵢ`: khoảng cách **theo chiều dọc** từ điểm dữ liệu tới đường thẳng (dương khi điểm nằm trên đường, âm khi nằm dưới). Ta muốn mọi phần dư đều nhỏ, nên gộp chúng thành một con số gọi là **hàm mất mát** (loss). Linear regression dùng **sai số bình phương trung bình** (Mean Squared Error):

```
MSE(w) = (1/n) Σᵢ (yᵢ − ŷᵢ)² = (1/n) ‖X̃w − y‖₂²
```

Chọn w làm nhỏ nhất tổng bình phương này gọi là **bình phương tối thiểu thông thường** (Ordinary Least Squares, OLS). Nhân MSE với n không đổi chỗ cực tiểu, nên tối thiểu MSE hay tổng bình phương cho cùng w (mục 8 cần điều này).

Hình dưới: ví dụ 4 căn nhà (`o`) với đường OLS `ŷ = 0.5 + 1.4x` (dãy `.`, tính ở mục 3), bên phải là phần dư từng căn.

```
    |                                     ...
  6 +                                 ..o.     e4 = -0.1
    |                             ....
  5 +                         o...             e3 = +0.3
    |                      ....
  4 +                   ...
    |               ....
  3 +            ...o                          e2 = -0.3
    |        ....
  2 +    .o..                                  e1 = +0.1
    | ...
    +-----+---------+---------+---------+--> x
          1         2         3         4
```

**Vì sao bình phương mà không lấy trị tuyệt đối hay tổng phần dư?**

- Tổng phần dư không dùng được: phần dư dương và âm triệt tiêu nhau.
- Bình phương có đạo hàm ở mọi nơi, nên ta dẫn được nghiệm đóng (mục 3, 4) và dùng được gradient descent (mục 5); trị tuyệt đối không có đạo hàm tại 0. Hàm này còn **lồi** theo w (mục 4), nên không có cực tiểu địa phương.
- Lý do thống kê: giả sử `yᵢ = x̃ᵢᵀw + εᵢ`, trong đó các nhiễu εᵢ **độc lập** với nhau, có **trung bình 0**, **cùng phương sai σ²** và **phân phối chuẩn**. Khi đó tối thiểu tổng bình phương chính là ước lượng hợp lý cực đại (MLE), xem ô dưới.
- Mặt trái: bình phương phóng đại sai số lớn (sai 10 bị tính 100), nên OLS nhạy với ngoại lai (mục 9).

> **Nhắc lại — MLE** (chi tiết: module 00, mục 5).
> MLE chọn w làm dữ liệu quan sát được "có khả năng xảy ra nhất", tức làm lớn nhất **log-likelihood** `ℓ(w)` (log ở đây là logarit tự nhiên ln). Với giả định nhiễu ở trên, `ℓ(w) = hằng số − (1/(2σ²))·Σᵢ (yᵢ − x̃ᵢᵀw)²`. Vì `1/(2σ²) > 0`, làm **lớn nhất** ℓ(w) tương đương làm **nhỏ nhất** `Σ(yᵢ − x̃ᵢᵀw)²`: đó là OLS.

<details><summary>Các bước biến đổi ra ℓ(w)</summary>

1. Mật độ của phân phối chuẩn `N(0, σ²)` tại ε là `(1/√(2πσ²))·exp(−ε²/(2σ²))` (chấp nhận công thức này).
2. Mẫu i có nhiễu `εᵢ = yᵢ − x̃ᵢᵀw`. Các nhiễu độc lập nên mật độ của cả bộ dữ liệu là **tích** các mật độ: `Lik(w) = Πᵢ (1/√(2πσ²))·exp(−(yᵢ − x̃ᵢᵀw)²/(2σ²))`.
3. Lấy ln hai vế; ln biến tích thành tổng và `ln(exp(a)) = a`:
   ```
   ℓ(w) = ln Lik(w) = Σᵢ [ −½ ln(2πσ²) − (yᵢ − x̃ᵢᵀw)² / (2σ²) ]
        = −(n/2)·ln(2πσ²) − (1/(2σ²)) · Σᵢ (yᵢ − x̃ᵢᵀw)²
   ```
4. Số hạng đầu không chứa w; ln đồng biến nên w làm lớn nhất `Lik` cũng làm lớn nhất `ℓ`.
</details>

## 3. OLS một biến: dẫn công thức từng bước

Bài tính tay B1 và `test_hand_example` dùng công thức này.

> **Nhắc lại — đạo hàm** (chi tiết: module 00, mục 3). Tại cực tiểu của hàm trơn, đạo hàm bằng 0; với hàm nhiều biến, mọi **đạo hàm riêng** (đạo hàm theo một biến, coi các biến khác là hằng số) đều bằng 0. Quy tắc chuỗi dùng liên tục bên dưới: `[g(w)²]' = 2·g(w)·g'(w)`.

**Bước 1 — hàm cần tối thiểu** (bỏ 1/n, không đổi nghiệm):

```
L(b, w) = Σᵢ (yᵢ − b − w·xᵢ)²
```

**Bước 2 — đạo hàm riêng theo b, cho bằng 0.** Theo quy tắc chuỗi, đạo hàm của `(yᵢ − b − wxᵢ)²` theo b là `2(yᵢ − b − wxᵢ)·(−1)`:

```
∂L/∂b = −2 Σᵢ (yᵢ − b − w·xᵢ) = 0
⇔ Σyᵢ − n·b − w·Σxᵢ = 0
⇔ b = ȳ − w·x̄                       (chia hai vế cho n)
```

Ý nghĩa: đường OLS luôn đi qua điểm trung bình `(x̄, ȳ)`.

**Bước 3 — thế b vào L.** Vì `yᵢ − b − wxᵢ = (yᵢ − ȳ) − w(xᵢ − x̄)`, L chỉ còn một biến w:

```
L(w) = Σᵢ [ (yᵢ − ȳ) − w(xᵢ − x̄) ]²
```

**Bước 4 — đạo hàm theo w, cho bằng 0.** Đạo hàm của `[(yᵢ − ȳ) − w(xᵢ − x̄)]²` theo w là `2[(yᵢ − ȳ) − w(xᵢ − x̄)]·(−(xᵢ − x̄))`:

```
dL/dw = −2 Σᵢ (xᵢ − x̄)[(yᵢ − ȳ) − w(xᵢ − x̄)] = 0
⇔ Σ(xᵢ − x̄)(yᵢ − ȳ) − w·Σ(xᵢ − x̄)² = 0
⇔ w = Σ(xᵢ − x̄)(yᵢ − ȳ) / Σ(xᵢ − x̄)²
```

Đây là cực tiểu vì L(w) là parabol có hệ số w² là `Σ(xᵢ − x̄)² > 0`. Mẫu số phải khác 0: các xᵢ không được bằng nhau hết.

Đặt `Sxy = Σ(x−x̄)(y−ȳ)` và `Sxx = Σ(x−x̄)²`. Chia cho n, tử số là hiệp phương sai của x và y, mẫu số là phương sai của x.

**Bước 5 — tính trên ví dụ 4 căn nhà.** x̄ = 10/4 = 2.5, ȳ = 16/4 = 4:

| i | xᵢ | yᵢ | xᵢ − x̄ | yᵢ − ȳ | (xᵢ − x̄)(yᵢ − ȳ) | (xᵢ − x̄)² |
|---|---|---|---|---|---|---|
| 1 | 1 | 2 | -1.5 | -2 | 3 | 2.25 |
| 2 | 2 | 3 | -0.5 | -1 | 0.5 | 0.25 |
| 3 | 3 | 5 | 0.5 | 1 | 0.5 | 0.25 |
| 4 | 4 | 6 | 1.5 | 2 | 3 | 2.25 |
| Tổng | 10 | 16 | 0 | 0 | 7 | 5 |

```
w = 7 / 5 = 1.4          b = ȳ − w·x̄ = 4 − 1.4 × 2.5 = 0.5
ŷ = [1.9, 3.3, 4.7, 6.1]
e = y − ŷ = [0.1, -0.3, 0.3, -0.1]
```

Mỗi 10 m² thêm 1.4 tỷ; căn 35 m² được đoán `0.5 + 1.4 × 3.5 = 5.4` tỷ. Tổng phần dư bằng 0, đúng như bước 2.

## 4. OLS nhiều biến: gradient dạng ma trận và normal equation

> **Nhắc lại — gradient** (chi tiết: module 00, mục 3). Gradient `∇L = [∂L/∂w₀, …, ∂L/∂w_d]` gồm mọi đạo hàm riêng, cùng shape với w, chỉ hướng L **tăng** nhanh nhất; tại cực tiểu `∇L = 0`.

**Bước 1 — đạo hàm riêng theo một tham số wⱼ.** `ŷᵢ = x̃ᵢᵀw = Σₖ X̃ᵢₖ wₖ`, nên đạo hàm của ŷᵢ theo wⱼ là `X̃ᵢⱼ` (chỉ số hạng `X̃ᵢⱼwⱼ` chứa wⱼ). Theo quy tắc chuỗi:

```
L(w) = Σᵢ (ŷᵢ − yᵢ)²
∂L/∂wⱼ = Σᵢ 2(ŷᵢ − yᵢ) · X̃ᵢⱼ
```

**Bước 2 — gom thành vector.** `X̃w − y` có phần tử thứ i là `ŷᵢ − yᵢ` (chính là `−eᵢ`). Tổng `Σᵢ X̃ᵢⱼ(ŷᵢ − yᵢ)` là tích vô hướng của **cột j** của X̃ với vector đó, tức phần tử thứ j của `X̃ᵀ(X̃w − y)`:

```
∇L   = 2 X̃ᵀ(X̃w − y)           shape: (d+1, n) @ (n,) = (d+1,)   ✓ cùng shape với w
∇MSE = (2/n) X̃ᵀ(X̃w − y)       (MSE = L/n nên gradient cũng chia n)
```

**Bước 3 — cho gradient bằng 0, được normal equation.**

```
2 X̃ᵀ(X̃w − y) = 0
⇔ X̃ᵀX̃ w − X̃ᵀy = 0
⇔ X̃ᵀX̃ w = X̃ᵀy                (normal equation)
```

Kiểm shape từng thành phần:

```
X̃            (n, d+1)
X̃ᵀ           (d+1, n)
X̃ᵀX̃          (d+1, n) @ (n, d+1) = (d+1, d+1)    ma trận vuông, đối xứng
X̃ᵀy          (d+1, n) @ (n,)     = (d+1,)
X̃ᵀX̃ w        (d+1, d+1) @ (d+1,) = (d+1,)        ✓ hai vế cùng shape
```

Đây là hệ d+1 phương trình bậc nhất, d+1 ẩn. Nếu X̃ᵀX̃ khả nghịch, nghiệm duy nhất là `w = (X̃ᵀX̃)⁻¹ X̃ᵀy`. Tên "normal" (pháp tuyến): `X̃ᵀ(y − X̃w) = 0` nói rằng vector phần dư **vuông góc** với mọi cột của X̃; với cột toàn 1 nghĩa là tổng phần dư bằng 0.

**Kiểm lại trên ví dụ 4 căn nhà.** X̃ có hàng `[1, xᵢ]`:

```
X̃ᵀX̃ = [[4, 10], [10, 30]]       ([[n, Σx], [Σx, Σx²]])
X̃ᵀy = [16, 47]                   ([Σy, Σxy])
Hệ:   4·b + 10·w = 16
     10·b + 30·w = 47    ⇒   b = 0.5, w = 1.4
```

Khớp với mục 3 (`w[0] = b = 0.5`, `w[1] = 1.4`).

<details><summary>Cách dẫn khác: khai triển bình phương (dành cho ai quen đạo hàm ma trận)</summary>

```
‖X̃w − y‖₂² = (X̃w − y)ᵀ(X̃w − y) = wᵀX̃ᵀX̃w − 2yᵀX̃w + yᵀy
```

Dùng hai quy tắc `∇(aᵀw) = a` và `∇(wᵀAw) = 2Aw` khi A đối xứng: `∇ = 2X̃ᵀX̃w − 2X̃ᵀy`, trùng với bước 2.
</details>

> **Nhắc lại — hạng, khả nghịch, lồi** (chi tiết: module 00, mục 2–3).
> - Các cột **phụ thuộc tuyến tính** khi một cột viết được thành **tổ hợp tuyến tính** (tổng các cột, mỗi cột nhân một hằng số) của các cột còn lại, ví dụ cột 3 = 2 × cột 2. Tương đương: có vector `v ≠ 0` với `X̃v = 0`. X̃ **đủ hạng cột** khi không có cột nào phụ thuộc (**hạng** là số cột độc lập tối đa).
> - Ma trận vuông A **khả nghịch** (có A⁻¹ với `A⁻¹A = I`) khi và chỉ khi chỉ có `v = 0` thoả `Av = 0`; ngược lại gọi là **suy biến**.
> - X̃ᵀX̃ khả nghịch **khi và chỉ khi** X̃ đủ hạng cột: nếu `X̃ᵀX̃v = 0` thì `vᵀX̃ᵀX̃v = ‖X̃v‖₂² = 0`, nên `X̃v = 0`, và đủ hạng cột buộc `v = 0`. Ngược lại, có `v ≠ 0` với `X̃v = 0` thì `X̃ᵀX̃v = 0`, suy biến.
> - MSE là hàm **lồi** theo w (hình cái bát, chấp nhận không chứng minh): mọi điểm có gradient bằng 0 là cực tiểu toàn cục. Đủ hạng cột thì đáy là một điểm; nếu không, đáy là cả một đường phẳng, vô số nghiệm.

### 4.1. Giải trong code: `lstsq` hoặc `solve`, không dùng `inv` (bài 2)

| Cách | Làm gì | Nhận xét |
|---|---|---|
| `np.linalg.inv(X̃ᵀX̃) @ X̃ᵀy` | tính hẳn ma trận nghịch đảo rồi nhân | Tốn hơn, kém chính xác hơn; ma trận gần suy biến cho kết quả rác **mà không báo lỗi**. Không dùng. |
| `np.linalg.solve(X̃ᵀX̃, X̃ᵀy)` | giải thẳng hệ `Aw = c` bằng phép khử ẩn | Nhanh, chính xác khi ma trận khả nghịch; báo `LinAlgError` khi suy biến. |
| `np.linalg.lstsq(X̃, y, rcond=None)` | tìm thẳng w làm nhỏ nhất `‖X̃w − y‖₂²` | Ổn định nhất; không lập X̃ᵀX̃; luôn trả về nghiệm, kể cả khi cột phụ thuộc. |

Vì sao `inv` kém: giải `3w = 6` thì chia luôn, không ai tính `1/3 = 0.333…` rồi nhân, vì bước thừa thêm sai số làm tròn. Hơn nữa, khi X̃ đủ hạng cột, **số điều kiện** (condition number, đo mức một sai số nhỏ ở đầu vào bị khuếch đại ở nghiệm) của X̃ᵀX̃ bằng **bình phương** số điều kiện của X̃; `lstsq` làm việc thẳng trên X̃ nên tránh được điều này.

`np.linalg.lstsq` trả về **bốn** giá trị; giá trị đầu tiên là nghiệm, các giá trị còn lại không cần cho bài này. Đối số `rcond=None` chọn ngưỡng mặc định để coi những hướng "gần như phụ thuộc" là phụ thuộc hẳn; ghi rõ để NumPy không cảnh báo. Docstring bài 2 cho phép cả hai: `lstsq` nhận thẳng X̃ và y; `solve` cần lập `X̃ᵀX̃` và `X̃ᵀy` trước.

### 4.2. Khi các cột phụ thuộc tuyến tính

**Ví dụ — một cột bị lặp.** Thêm lần nữa cột diện tích vào ví dụ 4 căn nhà: X̃ có ba cột `[1, x, x]` nhưng hạng 2. Mô hình `b + w₁x + w₂x` chỉ phụ thuộc tổng `w₁ + w₂`, nên mọi cặp có `w₁ + w₂ = 1.4` (và b = 0.5) đều cho cùng MSE nhỏ nhất: vô số nghiệm.

```python
import numpy as np

A = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 2.0], [1.0, 3.0, 3.0], [1.0, 4.0, 4.0]])  # cột 2 và 3 trùng nhau
c = np.array([2.0, 3.0, 5.0, 6.0])
print(np.linalg.matrix_rank(A))                 # 2, nhỏ hơn số cột 3
try:
    np.linalg.solve(A.T @ A, A.T @ c)
except np.linalg.LinAlgError as err:
    print("solve báo lỗi:", err)                 # Singular matrix
sol = np.linalg.lstsq(A, c, rcond=None)[0]
print(sol)                                      # [0.5, 0.7, 0.7]: chia đều 1.4 cho hai cột trùng
```

`lstsq` chọn nghiệm có **chuẩn nhỏ nhất** (`‖w‖₂` nhỏ nhất), ở đây là chia đều; dự đoán vẫn như mô hình một cột. Tương tự khi một cột là bội hoặc tổ hợp tuyến tính của các cột khác.

**Gần phụ thuộc (đa cộng tuyến).** Thực tế hay gặp hơn là các cột **gần** phụ thuộc, ví dụ hai nhiệt kế đo cùng một nơi. X̃ vẫn đủ hạng nhưng X̃ᵀX̃ **gần suy biến**: dữ liệu đổi rất ít mà nghiệm đổi rất nhiều, hệ số có thể rất lớn và trái dấu nhau. Dự đoán có thể vẫn ổn, nhưng từng hệ số không còn diễn giải được. Cách chữa là Ridge (mục 8) hoặc bỏ bớt cột trùng thông tin.

## 5. Gradient descent

### 5.1. Trực giác

Đứng trên sườn đồi trong sương mù, chỉ cảm nhận được độ dốc dưới chân, ta xuống thung lũng bằng cách bước theo hướng dốc xuống nhất rồi lặp lại. **Gradient descent** (GD) làm vậy với hàm mất mát:

```
khởi tạo w
lặp:   w ← w − η · ∇L(w)
```

Gradient chỉ hướng lên dốc nên ta trừ đi; **learning rate** η là độ dài bước. Mỗi bước rẻ, và GD dùng được cho cả mô hình không có công thức đóng (logistic regression, mạng nơ-ron).

### 5.2. Vai trò của η: ví dụ một biến

Lấy hàm đơn giản `L(w) = (w − 3)²`, cực tiểu tại w = 3, đạo hàm `L'(w) = 2(w − 3)`. Một bước GD:

```
w_mới = w − η·2(w − 3)   ⇔   (w_mới − 3) = (1 − 2η)·(w − 3)
```

Mỗi bước, khoảng cách tới đáy nhân với `(1 − 2η)`. Bắt đầu từ w₀ = 0:

| k | η = 0.1 | η = 0.9 | η = 1.1 |
|---|---|---|---|
| 0 | 0.000 | 0.000 | 0.000 |
| 1 | 0.600 | 5.400 | 6.600 |
| 2 | 1.080 | 1.080 | -1.320 |
| 3 | 1.464 | 4.536 | 8.184 |
| 4 | 1.771 | 1.771 | -3.221 |
| 5 | 2.017 | 3.983 | 10.465 |
| 6 | 2.214 | 2.214 | -5.958 |

- **η = 0.1**: hệ số 0.8, w tiến dần về 3 từ một phía.
- **η = 0.9**: hệ số −0.8, w nhảy qua lại hai bên đáy, biên độ giảm dần: **dao động** nhưng vẫn hội tụ.
- **η = 1.1**: hệ số −1.2, mỗi bước xa đáy hơn: **phân kỳ**, cuối cùng ra `inf`/`nan`.

Điều kiện hội tụ ở ví dụ này là `|1 − 2η| < 1`, tức `0 < η < 1`. Hình dưới là đường cong `L(w)` (dấu `.`), đáy `*`, các số là vị trí sau bước thứ k:

```
η = 0.1: trượt dần xuống một phía
  9 |0                                                           .
  8 | ..                                                       ..
  7 |   ..                                                   ..
  6 |     .1                                               ..
  5 |       ..                                           ..
  4 |         ..2                                     ...
  3 |            ...                               ...
  2 |               3..4                        ...
  1 |                  ..5..               .....
  0 |                       .......*.......
    ++---------+---------+---------+---------+---------+---------+--> w
     0         1         2         3         4         5         6
```

```
η = 0.9: nhảy qua lại hai bên đáy, biên độ giảm dần
  9 |0                                                           .
  8 | ..                                                       ..
  7 |   ..                                                   ..
  6 |     ..                                               1.
  5 |       ..                                           ..
  4 |         ..2                                     ...
  3 |            ...                               ...
  2 |               ...4                        ..3
  1 |                  .....               ..5..
  0 |                       .......*.......
    ++---------+---------+---------+---------+---------+---------+--> w
     0         1         2         3         4         5         6
```

Thực hành: thử η = 1, 0.3, 0.1, 0.03…, vẽ loss theo vòng lặp; loss tăng hoặc ra `nan` thì giảm η, giảm quá chậm thì tăng η.

### 5.3. Áp dụng cho linear regression (bài 3)

Thay ∇L bằng gradient của MSE ở mục 4:

```
w ← w − η · (2/n) X̃ᵀ(X̃w − y)
shape: (d+1,) ← (d+1,) − số · (d+1, n) @ (n,)
```

Mỗi vòng dùng **toàn bộ** n mẫu, nên gọi là **batch** gradient descent. Yêu cầu bài 3 (docstring và test):

- `fit(X, y)` khởi tạo `w = 0` shape `(d+1,)` cho **mọi** phần tử, kể cả bias; lặp `n_iters` bước; lưu MSE mỗi bước vào list `self.loss_history`, nên sau khi fit list có `n_iters` phần tử và MSE giảm dần khi η phù hợp.
- `fit` phải **`return self`**: test gọi nối chuỗi `LinearRegressionGD(...).fit(X, y)` rồi dùng ngay kết quả. Thiếu dòng này, `fit` trả về `None` và test báo `AttributeError`.
- `predict(X)` thêm cột bias giống lúc `fit` rồi nhân với w; kết quả shape `(n,)`.

**Bảng vài vòng lặp bằng số.** Ví dụ 4 căn nhà nhưng x đã **trừ trung bình**: `x − x̄ = [−1.5, −0.5, 0.5, 1.5]` (lý do ở mục 5.4), η = 0.2. Tại w = 0, `X̃w − y = −y`, gradient bằng `(2/4)·[Σ(−yᵢ), Σ(xᵢ − x̄)(−yᵢ)] = 0.5·[−16, −7] = [−8, −3.5]`, nên w sau bước 1 là `0 − 0.2·[−8, −3.5] = [1.6, 0.7]`:

| k | w₀ (bias) | w₁ | MSE(wₖ) |
|---|---|---|---|
| 0 | 0.0000 | 0.0000 | 18.5000 |
| 1 | 1.6000 | 0.7000 | 6.4225 |
| 2 | 2.5600 | 1.0500 | 2.2767 |
| 3 | 3.1360 | 1.2250 | 0.8348 |
| 4 | 3.4816 | 1.3125 | 0.3283 |
| 5 | 3.6890 | 1.3562 | 0.1491 |
| 10 | 3.9758 | 1.3986 | 0.0506 |
| 30 | 4.0000 | 1.4000 | 0.0500 |

(wₖ là vector w sau k bước; cột w₁ là phần tử độ dốc của nó.) MSE giảm đều về 0.05, đúng MSE nhỏ nhất của OLS ở mục 3. Độ dốc hội tụ về 1.4 như cũ. Bias hội tụ về 4 chứ không phải 0.5, vì trục x đã dời: `ŷ = 4 + 1.4(x − 2.5) = 0.5 + 1.4x`, cùng một đường thẳng.

### 5.4. Vì sao phải chuẩn hoá đặc trưng

Chạy GD trên x gốc `[1, 2, 3, 4]` và trên x đã trừ trung bình, đếm số vòng tới khi MSE cách giá trị nhỏ nhất dưới 10⁻⁶:

| Dữ liệu | η | Số vòng lặp |
|---|---|---|
| x gốc [1, 2, 3, 4] | 0.1 | 72 |
| x gốc [1, 2, 3, 4] | 0.13 | phân kỳ (MSE sau 30 vòng ≈ 2e+05) |
| x − x̄ = [−1.5, −0.5, 0.5, 1.5] | 0.2 | 17 |
| x − x̄ = [−1.5, −0.5, 0.5, 1.5] | 0.4 | 6 |

Với x gốc, cột 1 và cột x cùng dương nên bias và độ dốc "kéo" lẫn nhau, mặt loss là thung lũng **dẹt và chéo**: một hướng rất dốc (bước lớn văng ra), hướng kia rất thoải (bước nhỏ bò mãi). η an toàn bị giới hạn bởi hướng dốc nhất (ở đây phải dưới khoảng 0.120), và số điều kiện của X̃ᵀX̃ (tỉ lệ độ cong giữa hướng dốc nhất và hướng thoải nhất) khoảng 56. Sau khi trừ trung bình, số điều kiện của X̃ᵀX̃ chỉ còn 1.25, thung lũng gần tròn, mọi η dưới 0.8 đều hội tụ.

Cách chữa: **chuẩn hoá** (standardize) từng cột `z = (x − mean)/std`, với mean và std tính **trên tập train** rồi dùng lại đúng hai số đó cho val/test (module 00, mục 1). Bảng trên chỉ trừ trung bình để số đẹp; chia thêm std đưa các cột về cùng thang đo. Test bài 3 dùng X sinh từ phân phối chuẩn chuẩn tắc (trung bình 0, độ lệch chuẩn 1), tức đã gần chuẩn hoá sẵn, nên `lr = 0.1` hội tụ.

Bẫy shape: nếu y shape `(n, 1)` còn `X̃w` shape `(n,)`, phép trừ `X̃w − y` broadcast (NumPy tự giãn chiều cho khớp) thành ma trận `(n, n)` mà không báo lỗi, gradient sai hoàn toàn. Luôn để y shape `(n,)`.

### 5.5. So sánh normal equation và gradient descent

| | Normal equation (`lstsq`/`solve`) | Gradient descent |
|---|---|---|
| Kết quả | chính xác (tới sai số làm tròn) | xấp xỉ, theo số vòng lặp |
| Siêu tham số | không có | η, số vòng lặp |
| Chi phí | `O(nd² + d³)`, cần cả dữ liệu trong bộ nhớ | `O(nd)` mỗi vòng; chia nhỏ được (mini-batch) |
| Dùng khi | d nhỏ hoặc vừa | d hoặc n rất lớn, dữ liệu dạng luồng, không có nghiệm đóng |

## 6. Polynomial regression (bài 4)

Dữ liệu cong thì đường thẳng không đủ. Mẹo: tạo thêm đặc trưng là các lũy thừa của x, rồi vẫn chạy linear regression:

```
x (n,)  →  [x, x², …, xᵖ]  shape (n, p)
ŷ = w₀ + w₁x + w₂x² + … + w_p·xᵖ
```

Mô hình vẫn "tuyến tính" theo **tham số** w dù cong theo x, nên mục 3–5 áp dụng nguyên vẹn.

Ví dụ với `x = [−1, 0.5, 2]`, p = 3, mỗi hàng là `[x, x², x³]`:

```
[[−1, 1, −1], [0.5, 0.25, 0.125], [2, 4, 8]]
```

Quy ước bài 4: đầu vào x shape `(n,)`, đầu ra shape `(n, degree)`, cột thứ k (đếm từ 1) là `xᵏ`, **không** có cột x⁰ = 1. Cột 1 do `add_bias` thêm sau; nếu `polynomial_features` cũng thêm thì X̃ có hai cột 1 trùng nhau (mục 4.2). Trong NumPy, `np.column_stack([a, b])` xếp các mảng `(n,)` thành các cột của ma trận `(n, 2)`; đầu vào shape `(n, 1)` thì `.ravel()` về `(n,)` trước.

Với x trong [−1, 1], mọi cột xᵏ cũng nằm trong [−1, 1]. Với x khoảng 100, cột x¹⁰ cỡ 10²⁰; khi đó phải chuẩn hoá (mục 7.3).

## 7. Bias–variance và validation curve

### 7.1. Underfit, overfit và bias–variance

Tăng bậc p làm mô hình linh hoạt hơn. Thiếu linh hoạt thì không bắt được hình dạng thật (**underfit**); thừa thì uốn theo cả nhiễu của tập train (**overfit**).

- **Bias** (độ chệch): lặp lại việc lấy dữ liệu và huấn luyện rất nhiều lần, dự đoán **trung bình** lệch khỏi hàm thật bao nhiêu. Mô hình quá đơn giản có bias lớn.
- **Variance** (phương sai): dự đoán dao động bao nhiêu giữa các lần huấn luyện đó. Mô hình quá phức tạp có variance lớn.

Với hàm mất mát bình phương, sai số kỳ vọng trên một điểm mới tách đúng thành ba phần (chấp nhận, không chứng minh):

```
E[(y − ŷ)²] = bias² + variance + σ²          (σ² là phương sai của nhiễu, không giảm được)
```

<details><summary>Ví dụ số thật: mô phỏng bias² và variance</summary>

Hàm thật `f(x) = sin(3x)`, nhiễu chuẩn độ lệch 0.2 (σ² = 0.04). Dùng `np.random.default_rng(0)` (seed = 0), lặp 500 lần: lấy 30 điểm x đều trên [−1, 1], fit đa thức bậc p bằng OLS, dự đoán trên 50 điểm cách đều trong [−0.9, 0.9]; rồi tính bias² và variance trung bình trên 50 điểm đó (seed khác cho số khác, nhất là variance bậc 9):

| Bậc p | bias² | variance | bias² + variance + nhiễu (0.04) |
|---|---|---|---|
| 1 | 0.1280 | 0.0154 | 0.1833 |
| 3 | 0.0023 | 0.0060 | 0.0482 |
| 9 | 0.0003 | 0.3969 | 0.4372 |

Cột cuối được cộng từ các số chưa làm tròn, nên có thể lệch 0.0001 so với cộng tay các số trong bảng.

Bậc 1 sai vì **bias** (đường thẳng không uốn theo hình sin được). Bậc 9 gần như không chệch nhưng **variance** rất lớn. Bậc 3 cân bằng hai thứ, tổng sai số gần sát mức nhiễu 0.04.
</details>

Thực tế chỉ có **một** tập dữ liệu nên không tính được bias và variance trực tiếp; thay vào đó dùng validation curve.

### 7.2. Validation curve: quy trình (bài 7)

Giữ lại một phần dữ liệu **không dùng để fit** (tập validation), coi như "dữ liệu mới", đo sai số trên đó cho từng mức độ phức tạp.

1. Chia dữ liệu một lần thành train/val. Docstring bài 7 ghi sẵn hai dòng code chia: xáo các chỉ số 0…n−1 bằng `np.random.default_rng(seed).permutation(n)`, lấy `n_val = int(round(val_ratio * n))` chỉ số **đầu** làm validation, phần còn lại làm train. Cố định seed để chạy lại ra đúng kết quả cũ.
2. Với mỗi p: tạo đặc trưng đa thức → fit trên train → tính MSE trên train và val. Trong bài 7, "fit" là gọi `ridge_closed_form` trên đặc trưng đa thức của **tập train** với `alpha` cho trước (alpha = 0 là OLS), không chuẩn hoá thêm. Dự đoán trên val tạo đặc trưng đúng cách đó (cùng bậc p, cùng thêm cột 1) rồi nhân với w học từ train.
3. Chọn p có val MSE nhỏ nhất (hoặc p nhỏ nhất có val MSE gần mức tốt nhất).

Hàm trả về hai mảng shape `(len(degrees),)`, phần tử thứ k ứng với `degrees[k]`.

Hai lưu ý. Thứ nhất, `round` của Python làm tròn số đúng nửa về số **chẵn**: `round(7.5) = 8` nhưng `round(2.5) = 2`. Với n = 30 và `val_ratio = 0.25` thì `0.25 × 30 = 7.5` nên `n_val = 8`. Thứ hai, về chuẩn hoá có hai chuyện riêng:

- Với alpha = 0, dữ liệu test có x trong [−1, 1] nên các cột x…x¹² cũng vậy, đủ ổn định số mà không cần chuẩn hoá.
- Bài 7 không chuẩn hoá thêm (kể cả khi alpha > 0) là theo **quy ước của docstring**. Test chạy hàm của bạn và kiểm tính chất (train MSE không tăng khi alpha = 0, val MSE nhỏ nhất ở bậc vừa, alpha rất lớn cho đường train MSE gần nằm ngang), nên hãy làm đúng docstring. Ngoài bài tập, khi alpha > 0 phải chuẩn hoá trước khi dùng Ridge (mục 8.4), mean/std tính trên phần train rồi áp cho val.

### 7.3. Ví dụ số và cách đọc đường cong

Dữ liệu: 30 điểm, `x = rng.uniform(−1, 1, 30)`, `y = sin(3x) + nhiễu N(0, 0.2²)` với `rng = np.random.default_rng(0)`; chia theo đúng quy trình trên với seed = 0, `val_ratio = 0.25` (8 điểm val, 22 điểm train), alpha = 0:

| Bậc p | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Train MSE | 0.165 | 0.165 | 0.020 | 0.019 | 0.018 | 0.018 | 0.017 | 0.016 | 0.016 | 0.013 | 0.013 | 0.012 |
| Val MSE | 0.226 | 0.227 | 0.038 | 0.030 | 0.023 | 0.025 | 0.050 | 0.048 | 0.050 | 0.105 | 0.277 | 0.297 |

```
0.30 +                                              v
     |                                          v
     |
     |
     |  v   v
0.20 +
     |
     |  t   t
     |
     |
0.10 +                                      v
     |
     |                          v
     |          v   v               v   v
     |          t   t   *   *   t   t   t   t   t   t
0.00 +
     +--+---+---+---+---+---+---+---+---+---+---+---+--> bậc p
        1   2   3   4   5   6   7   8   9  10  11  12
```

(`t` = train MSE, `v` = val MSE, `*` = hai giá trị rơi vào cùng một ô.)

Cách đọc: train và val cùng cao, gần nhau là **bias cao** (underfit); train rất thấp mà val tăng vọt là **variance cao** (overfit). Ở đây p = 1, 2 underfit (sin(3x) là hàm lẻ nên x² gần như không giúp). Val MSE nhỏ nhất ở p = 5 (0.023); p = 4 (0.030) gần bằng mà đơn giản hơn. Từ p = 10, train MSE vẫn giảm nhưng val MSE tăng vọt: overfit.

- Với alpha = 0, các mô hình lồng nhau (bậc p chứa bậc p−1) nên train MSE **không bao giờ tăng** khi tăng p → không dùng train MSE để chọn p. Với alpha rất lớn (test dùng 10⁸), mọi trọng số trừ bias bị ép về 0, mọi bậc cùng đoán một hằng số, đường train MSE gần như nằm ngang.
- Khi x lớn (x ~ 100), chuẩn hoá x **trước** khi lấy lũy thừa để tránh số quá lớn; nếu dùng Ridge/Lasso thì chuẩn hoá tiếp các cột đa thức **sau** khi tạo, như Pipeline ở mục 12.
- Val MSE từ một lần chia còn nhiễu (chỉ 8 điểm val, nên mức tốt nhất 0.023 thấp hơn cả mức nhiễu 0.04); cross-validation (module 03) ổn định hơn.
- Validation dùng để **chọn**, nên điểm val của mô hình được chọn hơi lạc quan. Con số báo cáo cuối cùng đo trên một tập test riêng, chỉ dùng một lần.

## 8. Regularization: Ridge và Lasso

### 8.1. Ý tưởng và thang đo của α

Overfit và đa cộng tuyến có chung triệu chứng: trọng số rất lớn. **Regularization** cộng vào hàm mất mát một **khoản phạt** theo độ lớn của trọng số. Hệ số α ≥ 0 điều chỉnh mức phạt: α = 0 là OLS, α càng lớn phạt càng mạnh. Khoản phạt chỉ tính trên `w[1:]`, **không** tính bias `w[0]` (lý do ở mục 8.2).

| | Hàm mất mát | Thang đo phần sai số | Dùng ở |
|---|---|---|---|
| MSE (không phạt) | `(1/n)‖X̃w − y‖₂²` | trung bình | đánh giá, GD bài 3 |
| Ridge (L2) | `‖X̃w − y‖₂² + α‖w[1:]‖₂²` | tổng | bài 5, `sklearn.linear_model.Ridge` |
| Lasso (L1) | `(1/2n)‖X̃w − y‖₂² + α‖w[1:]‖₁` | nửa trung bình | `sklearn.linear_model.Lasso` |

Ridge co nhỏ đều mọi trọng số và ổn định khi đa cộng tuyến; Lasso đưa nhiều trọng số về **đúng 0**, tức tự chọn đặc trưng.

Khi **không** có khoản phạt, nhân phần sai số với hằng số dương không đổi nghiệm. Khi **có**, nó đổi tỉ lệ giữa sai số và phạt, nên cùng con số α có nghĩa khác nhau:

- `‖X̃w − y‖₂² + α‖w[1:]‖₂²` có cùng nghiệm với `(1/n)‖X̃w − y‖₂² + (α/n)‖w[1:]‖₂²` (chia cả hàm cho n): α dạng tổng ứng với α/n dạng trung bình. Ở dạng tổng, càng nhiều dữ liệu thì cùng α phạt càng "nhẹ"; dạng trung bình (Lasso) thì không. Hệ số ½ của Lasso chỉ để đạo hàm gọn.
- Ví dụ: nhân đôi ví dụ 4 căn nhà (n = 8), Ridge với α = 5 cho độ dốc 0.7 trên 4 căn nhưng 0.933 trên 8 căn (`14/15`); Lasso với α = 0.5 cho độ dốc 1.0 trên cả hai.

Vậy đừng đem α của Ridge dùng cho Lasso, hay giữa các thư viện mà chưa xem công thức. Bài 5 dùng dạng tổng để khớp `sklearn.linear_model.Ridge` (test so trực tiếp).

### 8.2. Ridge: dẫn nghiệm, vì sao không phạt bias, vì sao dùng `lstsq` (bài 5)

Viết khoản phạt chỉ trên `w[1:]` bằng ma trận `I'` (giống ma trận đơn vị nhưng ô `[0, 0]` bằng 0): `Σⱼ₌₁ wⱼ² = wᵀI'w`.

```
L(w) = ‖X̃w − y‖₂² + α wᵀI'w
∂/∂wⱼ (α wⱼ²) = 2α wⱼ  với j ≥ 1;   = 0 với j = 0   →  gom lại: 2α I'w
∇L = 2X̃ᵀ(X̃w − y) + 2α I'w = 0
⇔ (X̃ᵀX̃ + αI') w = X̃ᵀy
shape: ((d+1, d+1) + số·(d+1, d+1)) @ (d+1,) = (d+1,)   ✓
```

Hình thức nghiệm: `w = (X̃ᵀX̃ + αI')⁻¹X̃ᵀy`, tức normal equation cộng α vào đường chéo, trừ ô của bias.

**Ví dụ một biến.** Bias không bị phạt nên đường vẫn đi qua `(x̄, ȳ)`; làm như mục 3 được `w = Sxy / (Sxx + α)`. Ví dụ 4 căn nhà có `Sxy = 7`, `Sxx = 5`:

| α | w (độ dốc) = 7/(5 + α) | b = 4 − 2.5·w | ‖ŷ − y‖₂² |
|---|---|---|---|
| 0 | 1.4000 | 0.5000 | 0.2000 |
| 5 | 0.7000 | 2.2500 | 2.6500 |
| 100 | 0.0667 | 3.8333 | 9.0889 |

α tăng thì độ dốc co dần về 0 (nhưng không về đúng 0 nếu nghiệm OLS khác 0), bias tiến về ȳ = 4, sai số train tăng; α → ∞ thì chỉ còn đoán hằng số ȳ.

**Vì sao không phạt bias.** Bias chỉ dời cả đường thẳng lên xuống. Nếu phạt nó, mô hình bị kéo về đoán quanh 0: cộng 1000 vào mọi giá nhà sẽ làm dự đoán đổi khác 1000, tức kết quả phụ thuộc gốc đo của y. Không phạt bias thì khi α rất lớn, bias tự về mean(y), đúng điều `test_ridge` kiểm (alpha = 10⁸ cho `w[1:] ≈ 0` và `w[0] ≈ mean(y)`).

**Vì sao docstring yêu cầu `lstsq`.**

- Khi α > 0, `A = X̃ᵀX̃ + αI'` luôn khả nghịch. Theo ô Nhắc lại ở mục 4, chỉ cần chứng minh `Av = 0` buộc `v = 0`. Nếu `Av = 0` thì `vᵀAv = ‖X̃v‖₂² + α·Σⱼ₌₁ vⱼ² = 0`; hai số hạng không âm nên cùng bằng 0: `v₁ = … = v_d = 0`, rồi `X̃v = v₀·1 = 0` cho `v₀ = 0`. Đây là lý do Ridge chữa được đa cộng tuyến.
- Khi α = 0 và X có cột phụ thuộc tuyến tính, A chính là X̃ᵀX̃ suy biến, `np.linalg.solve` báo `LinAlgError`. Test `test_ridge_singular` cố tình tạo trường hợp này.
- `np.linalg.lstsq(A, c, rcond=None)` với `c = X̃ᵀy` vẫn trả nghiệm: A khả nghịch thì đúng nghiệm duy nhất, A suy biến thì nghiệm chuẩn nhỏ nhất, vẫn làm nhỏ nhất sai số. Bài 5 gọi `lstsq` trên hệ vuông này như docstring ghi; bài 2 có thể gọi thẳng trên X̃ và y.

### 8.3. Lasso: vì sao L1 cho nghiệm thưa

Lasso thay `wⱼ²` bằng `|wⱼ|`. Hàm `|w|` không có đạo hàm tại 0, nên **trong trường hợp tổng quát** Lasso không có công thức đóng và được giải bằng coordinate descent (tối ưu lần lượt từng wⱼ). Module này không có bài cài Lasso; phần dưới giải thích vì sao trọng số về **đúng** 0.

**Ví dụ một biến.** Bias không bị phạt nên vẫn là `b = ȳ − w·x̄`. Đặt `c = Sxy/n` và `v = Sxx/n` (ví dụ 4 căn nhà: c = 7/4 = 1.75, v = 5/4 = 1.25). Giải tay (xét riêng w > 0, w < 0, w = 0) được:

```
w = sign(c) · max(|c| − α, 0) / v          ("soft-thresholding": trừ bớt α rồi cắt về 0)
sign(c) = +1 nếu c > 0,  −1 nếu c < 0,  0 nếu c = 0      (trong NumPy là np.sign)
```

| α | w theo công thức | w của sklearn `Lasso` | b = 4 − 2.5·w |
|---|---|---|---|
| 0 | 1.4000 | (α = 0 là OLS) | 0.5000 |
| 0.5 | 1.0000 | 1.0000 | 1.5000 |
| 1.75 | 0.0000 | 0.0000 | 4.0000 |

Ridge **chia** cho `(Sxx + α)` nên độ dốc nhỏ dần mà không về đúng 0; Lasso **trừ** đi α nên khi α ≥ |c| = 1.75 độ dốc bằng đúng 0, đặc trưng bị loại. Với nhiều đặc trưng đã chuẩn hoá, ít tương quan, đặc trưng có |c| nhỏ bị loại trước: Lasso tự chọn đặc trưng.

**Hình học L1 so với L2.** Bài toán có phạt tương đương với tối thiểu sai số với ràng buộc `‖w‖₁ ≤ t` (Lasso, vùng **hình thoi** có đỉnh trên các trục) hoặc `‖w‖₂² ≤ t²` (Ridge, vùng **hình tròn**). Đường đồng mức của sai số là elip quanh nghiệm OLS; nghiệm có ràng buộc là điểm đầu tiên elip (nở dần từ tâm) chạm vùng.

```
  Lasso: |w1| + |w2| <= 1.5      Ridge: w1^2 + w2^2 <= 1.5^2
     ..  |      ...            .. |     ...
     .   |        ..           .  |       ..
     .   |         .           .  |        ..
     ..  |  o      ..          .  |  o      .
      .  |         ..          .. |         .
       ..|         .            ...        ..
        #@#      ...           #####@#......
      ###|###.....           ###  |  ###
    ###  |  ###             ##    |    ##
  -##----+----##------     -#-----+-----#------
    ###  |  ###             ##    |    ##
      ###|###                ###  |  ###
        ###                    #######
```

(Trục ngang w1, trục dọc w2; `o` là nghiệm OLS (0.8, 3.2); `.` là đường đồng mức chạm vùng; `#` là biên vùng ràng buộc với t = 1.5; `@` là nghiệm có ràng buộc.)

Bên trái, elip chạm hình thoi đúng tại **đỉnh** (0, 1.5): nghiệm có `w1 = 0`. Bên phải, elip chạm tại điểm ≈ (0.60, 1.38) trên đường tròn: cả hai trọng số khác 0, chỉ bị co nhỏ. Đỉnh hình thoi "chìa ra" theo các trục, nên điểm chạm đầu tiên thường là một đỉnh, nơi một số toạ độ bằng 0.

**Elastic Net** cộng cả hai khoản phạt L1 và L2: vẫn thưa, nhưng giữ được cả một nhóm đặc trưng tương quan mạnh thay vì chọn tuỳ hứng một cái như Lasso.

### 8.4. Regularization cần chuẩn hoá

Regularization **bắt buộc** chuẩn hoá đặc trưng trước, nếu không thì phạt không công bằng: diện tích tính bằng m² cần trọng số nhỏ gấp 10 lần so với chục m², nên bị phạt ít hơn dù thông tin như nhau. Thực tế luôn đặt `StandardScaler` trước `Ridge`/`Lasso` (mục 12). Bài 7 là ngoại lệ theo quy ước docstring (mục 7.2).

## 9. Đánh giá: MSE, RMSE, MAE, R² (bài 6)

| Thước đo | Công thức | Đơn vị | Ý nghĩa |
|---|---|---|---|
| MSE | `(1/n) Σ(yᵢ − ŷᵢ)²` | bình phương đơn vị của y | thứ OLS tối thiểu; phạt nặng sai số lớn |
| RMSE | `√MSE` | đơn vị của y | "sai số điển hình" |
| MAE | (1/n) Σ \|yᵢ − ŷᵢ\| | đơn vị của y | ít nhạy với ngoại lai |
| R² | `1 − SS_res/SS_tot` | không đơn vị | tỉ lệ biến thiên của y được giải thích |

Với `SS_res = Σ(y − ŷ)²` và `SS_tot = Σ(y − ȳ)²`. SS_tot chính là SS_res của mô hình "luôn đoán ȳ", nên R² = 1 là hoàn hảo, R² = 0 là ngang việc luôn đoán trung bình, R² < 0 là tệ hơn thế. Trên tập train, OLS có bias luôn cho R² ≥ 0; trên tập test thì R² âm có thể xảy ra.

**Ví dụ 4 căn nhà** (`e = [0.1, −0.3, 0.3, −0.1]`), và khi phần dư cuối là −2.1 (nhập sai giá):

```
SS_res = 0.01 + 0.09 + 0.09 + 0.01 = 0.2       MSE = 0.2/4 = 0.05     RMSE = √0.05 ≈ 0.224
MAE    = (0.1 + 0.3 + 0.3 + 0.1)/4 = 0.2
SS_tot = (−2)² + (−1)² + 1² + 2² = 10           R² = 1 − 0.2/10 = 0.98
Có ngoại lai:  MAE 0.2 → 0.7 (gấp 3.5),  MSE 0.05 → 1.15 (gấp 23),  RMSE ≈ 1.072
```

Dự đoán lệch điển hình khoảng 0.2 tỷ, mô hình giải thích 98% biến thiên của giá. Một điểm xấu chi phối MSE mạnh hơn nhiều so với MAE. Khi có ngoại lai, báo cáo thêm MAE, và cân nhắc huấn luyện bằng MAE hoặc **Huber loss** (bình phương khi sai số nhỏ, trị tuyệt đối khi sai số lớn).

Nếu mọi yᵢ bằng nhau thì SS_tot = 0; bài 6 không yêu cầu xử lý, còn `sklearn.metrics.r2_score` trả 1.0 nếu dự đoán khớp hoàn toàn, 0.0 nếu không.

## 10. Giả định, khi nào dùng và không dùng

- Giả định: quan hệ tuyến tính, sai số độc lập, phương sai đồng nhất, không đa cộng tuyến nặng; thêm nữa, nhiễu có phân phối chuẩn (mục 2). Quan hệ tuyến tính quan trọng nhất cho dự đoán. Sai số độc lập, **phương sai đồng nhất** (độ lớn nhiễu như nhau ở mọi vùng của x, chứ không phải nhà càng đắt sai số càng lớn) và phân phối chuẩn chỉ cần khi muốn **suy luận về hệ số**, tức tính khoảng sai số của từng wⱼ hay kiểm xem wⱼ có thật sự khác 0. Đa cộng tuyến làm hệ số không đáng tin (mục 4.2).
- Nhạy với ngoại lai (mục 9). Đừng ngoại suy xa ngoài miền dữ liệu, nhất là với đa thức bậc cao.

**Nên dùng khi:** cần baseline nhanh; cần mô hình dễ giải thích (mỗi hệ số là tác động của một đặc trưng khi giữ các đặc trưng khác cố định); ít mẫu so với số đặc trưng (dùng Ridge/Lasso).

**Không nên dùng khi:** quan hệ phi tuyến phức tạp có tương tác (cây, gradient boosting ở module 05–06 thường tốt hơn); nhãn là lớp (module 02); y luôn dương mà mô hình có thể đoán ra số âm: khi y > 0 có thể dự đoán `log(y)`, còn với số đếm có giá trị 0 thì dùng `log(1 + y)` hoặc mô hình dành cho dữ liệu đếm.

## 11. Lỗi hay gặp

| Lỗi | Vì sao sai | Cách tránh |
|---|---|---|
| y shape `(n, 1)` | `X̃w − y` broadcast thành `(n, n)`, sai mà không báo lỗi | giữ y shape `(n,)` |
| Chuẩn hoá bằng mean/std của toàn bộ dữ liệu | thông tin val/test lọt vào train (leakage) | tính mean/std trên train, hoặc dùng `Pipeline` |
| Dùng α của Ridge cho Lasso hoặc giữa các thư viện | hai hàm mất mát khác thang đo (tổng so với 1/(2n)) | xem mục 8.1, chọn α bằng validation |
| Chọn bậc p theo train MSE | với α = 0, train MSE không bao giờ tăng theo p → luôn chọn bậc cao nhất | chọn theo val MSE (mục 7) |
| GD loss tăng hoặc ra `nan` | η quá lớn, đặc trưng chưa chuẩn hoá, hoặc gradient dùng tổng thay vì trung bình (lớn gấp n lần) | giảm η, chuẩn hoá (mục 5.4), kiểm hệ số `2/n` |

## 12. scikit-learn

Đoạn dưới chạy được nguyên văn. Trong sklearn, bias là `intercept_`, trọng số là `coef_`; `Ridge(alpha)` dùng dạng tổng như bài 5 và không phạt intercept, `Lasso(alpha)` dùng dạng 1/(2n). Mô hình đặt trong `make_pipeline` sau `StandardScaler`, nên mean/std chỉ học từ tập train.

```python
import numpy as np
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(0)
x = rng.uniform(-3, 3, size=(80, 1))
y = np.sin(x[:, 0]) + rng.normal(scale=0.2, size=80)

# Chia ba phần: train để fit, validation để chọn bậc, test chỉ dùng một lần ở cuối
x_rest, x_test, y_rest, y_test = train_test_split(x, y, test_size=0.25, random_state=0)
x_train, x_val, y_train, y_val = train_test_split(x_rest, y_rest, test_size=1 / 3, random_state=0)

def poly_ridge(degree, alpha=1e-6):
    # PolynomialFeatures tạo x..x^p (không có cột 1); StandardScaler học mean/std trên train
    return make_pipeline(PolynomialFeatures(degree, include_bias=False), StandardScaler(), Ridge(alpha=alpha))

val_r2 = {}
for degree in (1, 3, 5, 15):
    model = poly_ridge(degree).fit(x_train, y_train)
    val_r2[degree] = model.score(x_val, y_val)          # score của mô hình hồi quy là R²
    print("bậc", degree, "R2 train", round(model.score(x_train, y_train), 3), "R2 val", round(val_r2[degree], 3))

best = max(val_r2, key=val_r2.get)                     # chọn theo validation, không theo test
final = poly_ridge(best).fit(x_train, y_train)
y_pred = final.predict(x_test)
print("chọn bậc", best, "| test MSE", round(mean_squared_error(y_test, y_pred), 3),
      "MAE", round(mean_absolute_error(y_test, y_pred), 3), "R2", round(r2_score(y_test, y_pred), 3))

lasso = make_pipeline(PolynomialFeatures(9, include_bias=False), StandardScaler(), Lasso(alpha=0.01, max_iter=100000))
lasso.fit(x_train, y_train)
coef = lasso[-1].coef_
print("Lasso bậc 9, hệ số:", np.round(coef, 3), "| số hệ số bằng 0:", int(np.sum(coef == 0)))
```

Kết quả: bậc 1 có R² thấp ở cả train lẫn val (underfit); bậc 15 có R² train cao nhất nhưng R² val thấp hơn hẳn bậc 3 (overfit); bậc 3 được chọn theo val rồi đo test một lần. Lasso trên 9 cột đa thức đưa 5 hệ số về đúng 0. Chọn siêu tham số bằng cross-validation: `RidgeCV`, `LassoCV`, `sklearn.model_selection.validation_curve` (module 03).

---

## Câu hỏi ôn tập

1. Khi nào chọn Normal Equation, khi nào chọn Gradient Descent?
2. Vì sao không phạt bias trong Ridge?
3. Khi α → ∞ trong Ridge, trọng số tiến về đâu? Mô hình dự đoán gì?
4. Có 1000 đặc trưng, nghi chỉ ~20 cái có ích. Dùng Ridge hay Lasso?
5. R² trên test âm nghĩa là gì?

<details><summary>Đáp án</summary>

1. Normal Equation khi d nhỏ/vừa và dữ liệu vừa bộ nhớ (chính xác, không cần chọn η). GD khi d hoặc n rất lớn, cần online learning, hoặc mô hình không có nghiệm đóng.
2. Bias chỉ dịch chuyển dự đoán theo mức trung bình của y, không gây overfit. Phạt nó làm mô hình phụ thuộc vào việc y có được center hay không.
3. w → 0 (trừ bias), mô hình dự đoán hằng số = mean(y_train).
4. Lasso (hoặc Elastic Net) — tạo nghiệm thưa, tự chọn đặc trưng.
5. Mô hình dự đoán tệ hơn việc luôn đoán mean — thường do overfit nặng hoặc phân phối test khác train.
</details>

**Câu hỏi thêm**

6. Đưa vào cả cột "diện tích (m²)" và "diện tích (chục m²)". Chuyện gì xảy ra với X̃ᵀX̃, với `np.linalg.solve`, với `np.linalg.lstsq`?
7. Nhân đôi tập dữ liệu (mỗi mẫu lặp hai lần). Với cùng α, nghiệm Ridge (dạng tổng) đổi thế nào? Lasso (dạng 1/(2n)) thì sao?

<details><summary>Đáp án câu hỏi thêm</summary>

6. Cột thứ nhất bằng 10 lần cột thứ hai nên X̃ không đủ hạng cột và X̃ᵀX̃ suy biến (hoặc gần suy biến do làm tròn). `solve` có thể báo `LinAlgError` hoặc trả về một nghiệm tuỳ sai số làm tròn; `lstsq` trả về nghiệm chuẩn nhỏ nhất, dự đoán vẫn đúng nhưng từng hệ số không diễn giải được. Nên bỏ một cột hoặc dùng Ridge.
7. Ridge dạng tổng: phần sai số gấp đôi còn phạt giữ nguyên, nên trọng số co ít hơn (giống dùng α/2 trên dữ liệu gốc). Lasso dạng 1/(2n): phần sai số là trung bình nên không đổi, nghiệm giữ nguyên.
</details>

## Bài tính tay

**B1.** Dữ liệu: x = [1, 2, 3], y = [2, 4, 5]. Tìm w, b của đường thẳng OLS. (Gợi ý: `w = Σ(x−x̄)(y−ȳ)/Σ(x−x̄)²`, `b = ȳ − w x̄`.)

**B2.** Với kết quả B1, tính MSE và R².

<details><summary>Đáp án</summary>

**B1.** x̄ = 2, ȳ = 11/3. Σ(x−x̄)(y−ȳ) = (−1)(−5/3) + 0 + (1)(4/3) = 3. Σ(x−x̄)² = 2. w = 1.5, b = 11/3 − 3 = 2/3 ≈ 0.667.

**B2.** ŷ = [2.167, 3.667, 5.167], sai số = [−0.167, 0.333, −0.167], SS_res = 0.0278 + 0.111 + 0.0278 = 0.1667. MSE = 0.0556. SS_tot = (5/3)² + (1/3)² + (4/3)² = 4.667. R² = 1 − 0.1667/4.667 ≈ 0.964.
</details>

**B3.** Cùng dữ liệu B1. Lập X̃ᵀX̃ và X̃ᵀy, giải normal equation và kiểm lại kết quả B1. (Gợi ý: nghịch đảo ma trận 2×2 là `[[a, b], [c, d]]⁻¹ = (1/(ad − bc))·[[d, −b], [−c, a]]`.)

**B4.** Cùng dữ liệu B1, giải Ridge (dạng tổng, không phạt bias) với α = 1, tức giải hệ `(X̃ᵀX̃ + αI')w = X̃ᵀy`.

<details><summary>Đáp án B3–B4</summary>

**B3.** X̃ có hàng `[1, xᵢ]`: X̃ᵀX̃ = [[3, 6], [6, 14]], X̃ᵀy = [11, 25]. det = 3·14 − 6·6 = 6. w = (1/6)·[14·11 − 6·25, −6·11 + 3·25] = (1/6)·[4, 9] = [2/3, 3/2] ≈ [0.667, 1.5]. Khớp B1 (b = 0.667, w = 1.5).

**B4.** Ma trận `X̃ᵀX̃ + αI'` = [[3, 6], [6, 15]] (chỉ cộng 1 vào ô của độ dốc), vế phải [11, 25]. det = 45 − 36 = 9. w = (1/9)·[15·11 − 6·25, −6·11 + 3·25] = (1/9)·[15, 9] ≈ [1.667, 1]. Kiểm bằng công thức một biến: độ dốc = Sxy/(Sxx + α) = 3/(2 + 1) = 1, bias = 11/3 − 1·2 ≈ 1.667. So với OLS (1.5), độ dốc bị co về 1.
</details>

## Bài tập lập trình (`exercises.py`)

| Bài | Hàm/Lớp | Ý chính | Đọc mục |
|---|---|---|---|
| 1 | `add_bias(X)` | thêm cột 1 bên trái, `(n, d)` → `(n, d+1)` | 1.1 |
| 2 | `fit_normal_equation(X, y)` | công thức đóng, `lstsq` hoặc `solve`, không `inv` | 3, 4, 4.1, 4.2 |
| 3 | `LinearRegressionGD` | batch GD trên MSE, w khởi tạo 0, lưu MSE mỗi bước, `fit` trả về `self` | 5.2, 5.3, 5.4 |
| 4 | `polynomial_features(x, degree)` | cột x¹ … xᵖ, không có cột 1 | 6 |
| 5 | `ridge_closed_form(X, y, alpha)` | không phạt bias; giải bằng `lstsq` để alpha = 0 với X suy biến vẫn chạy | 8.1, 8.2 |
| 6 | `r2_score(y, y_pred)` | `1 − SS_res/SS_tot` | 9 |
| 7 | `validation_curve(x, y, degrees, alpha=0.0, val_ratio=0.25, seed=0)` | train/val MSE theo bậc, chia đúng quy trình docstring | 7.2, 7.3 |

Chấm bài: `python run.py 01`. Làm bài 1 trước (bài 2, 3, 5, 7 dùng lại nó); bài 7 dùng bài 4 và 5.
