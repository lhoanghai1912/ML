# 09 — PCA & SVD (giảm chiều)

## Học xong module này bạn làm được gì

- Giải thích PCA tìm gì theo hai cách nhìn: phương sai lớn nhất và lỗi tái tạo nhỏ nhất.
- Tính tay ma trận hiệp phương sai, trị riêng, vector riêng cho dữ liệu 2 chiều.
- Làm PCA bằng SVD, nắm shape và quy ước dấu.
- Chọn số thành phần, tái tạo dữ liệu, đo lỗi tái tạo; chuẩn hoá đúng chỗ.
- Làm hết 4 bài trong `exercises.py`.

## Cần biết trước

- NumPy: `shape`, `axis`, broadcasting (tự giãn chiều cho khớp), `@`, `.T` (module 00, mục 6).
- Tích vô hướng, nhân ma trận, hạng, trị riêng (module 00, mục 2).
- Trung bình, phương sai, hiệp phương sai (module 00, mục 5).

## Bảng ký hiệu

| Ký hiệu | Nghĩa | Shape | Trong code |
|---|---|---|---|
| `n`, `d` | số mẫu (hàng), số đặc trưng (cột) | số | `X.shape` |
| `i`; `j`, `j′` | chỉ số mẫu; chỉ số đặc trưng. `a[j]` là phần tử j của a. Khi tính tay đếm từ 1 (`a[1]`, `a[2]` là phần tử đầu và thứ hai, `X_c[i, 1]` là cột đầu), trong code đếm từ 0 (`a[0]`, `a[1]`) | | |
| `q`, `p` | chỉ số thành phần chính, đếm từ 1 (code đếm từ 0) | | |
| `k`, `r` | số thành phần giữ lại; `r = min(n, d)` | số | `n_components`, `len(s)` |
| `X`, `x_i` | ma trận dữ liệu; mẫu thứ i viết thành vector cột | `(n, d)`, `(d,)` | `X`, `X[i]` |
| `x̄` | trung bình của từng cột | `(d,)` | `mean_` |
| `X_c`, `a_i` | X đã trừ x̄ ("đã center"); `a_i = x_i − x̄` (vector cột), các hàng của X_c là `a_iᵀ` | `(n, d)`, `(d,)` | |
| `v` | một **hướng**: vector có độ dài 1 | `(d,)` | |
| `‖a‖` | độ dài của a: `√(Σⱼ a[j]²)` | số | `np.linalg.norm(a)` |
| `C` | ma trận hiệp phương sai, **chia n − 1** | `(d, d)` | |
| `λ_q`, `v_q` | trị riêng lớn thứ q của C và vector riêng độ dài 1 của nó (λ ở đây không phải hệ số regularization) | số, `(d,)` | `explained_variance_[q-1]`, `components_[q-1]` |
| `U`, `s`, `V` | SVD; `s_q` là giá trị kỳ dị thứ q, `u_q` là cột q của U | `(n, r)`, `(r,)`, `(d, r)` | |
| `S` | ma trận chéo mang các `s_q` | `(r, r)` | |
| `V_k`, `U_k`, `S_k` | k cột đầu của V, của U; khối k×k góc trên trái của S | | |
| `W` | bằng `V_k`: các thành phần xếp theo **cột** | `(d, k)` | `components_.T` |
| `Z` | toạ độ của dữ liệu trên k hướng mới | `(n, k)` | kết quả `transform` |
| `X̂`, `x̂` | dữ liệu, điểm tái tạo từ Z | `(n, d)`, `(d,)` | kết quả `inverse_transform` |
| `ρ_q` | tỉ lệ phương sai mà thành phần q giải thích | số | `explained_variance_ratio_[q-1]` |
| `τ` | ngưỡng của tổng tỉ lệ tích luỹ | số | `threshold` |
| `I` | ma trận đơn vị (đường chéo 1, còn lại 0) | vuông | |

## Mục lục

1. Vì sao giảm chiều
2. Trực giác PCA
3. Phương sai theo một hướng và ma trận hiệp phương sai
4. Hướng tốt nhất là vector riêng
5. Thuật toán và một ví dụ số trọn vẹn
6. PCA qua SVD
7. Lớp PCA trong bài tập
8. Explained variance và chọn số thành phần
9. Tái tạo và lỗi tái tạo
10. Chuẩn hoá trước PCA, và chỉ fit trên train
11. Giới hạn, khi nào dùng
12. Lỗi hay gặp
13. scikit-learn

---

## 1. Vì sao giảm chiều

Bảng dữ liệu có d cột thì mỗi mẫu là một điểm trong không gian d chiều. **Giảm chiều** là thay d đặc trưng bằng `k < d` con số mới cho mỗi mẫu, giữ lại càng nhiều thông tin càng tốt. Lý do:

- Trực quan hoá (về 2–3 chiều).
- Giảm nhiễu, chống curse of dimensionality, tăng tốc mô hình phía sau.
- Nén dữ liệu, loại bỏ đặc trưng tương quan mạnh (đa cộng tuyến).

**Curse of dimensionality** ("lời nguyền số chiều"): khi d lớn, điểm trở nên thưa và khoảng cách giữa các cặp xấp xỉ nhau, nên phương pháp dựa trên khoảng cách (KNN, module 03) kém đi. Hai đặc trưng **tương quan mạnh** (biết cột này gần như đoán được cột kia) mang gần như cùng thông tin.

**PCA** (Principal Component Analysis, phân tích thành phần chính) là cách giảm chiều tuyến tính phổ biến nhất: mỗi con số mới là một tổng có trọng số của các đặc trưng đã trừ trung bình. PCA không dùng nhãn.

## 2. Trực giác PCA

Bốn từ cần hiểu trước:

- **Phương sai**: đo mức trải rộng của một dãy số, tính từ bình phương độ lệch so với trung bình.
- **Trực giao**: vuông góc với nhau.
- **Chiếu** một điểm lên một đường thẳng: thả đường vuông góc từ điểm xuống đường đó; chân đường vuông góc là **hình chiếu**.
- **Không gian con k chiều**: đường thẳng (k = 1), mặt phẳng (k = 2), và tổng quát hơn. Trong PCA nó đi qua điểm trung bình của dữ liệu.

Câu tóm tắt PCA:

Tìm các hướng trực giao mà dữ liệu **trải rộng nhất** (phương sai lớn nhất). Chiếu dữ liệu lên k hướng đầu tiên. Tương đương: tìm không gian con k chiều sao cho **lỗi tái tạo** (khoảng cách bình phương từ điểm tới hình chiếu) nhỏ nhất.

"Lỗi" ở đây được cộng trên mọi điểm. Mục 4 giải thích vì sao hai cách nói là một.

### 2.1. Ví dụ chạy suốt bài

Điểm toán x_1 và điểm lý x_2 (thang 20) của 5 học sinh:

| Học sinh | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| x_1 (toán) | 2 | 13 | 10 | 7 | 18 |
| x_2 (lý) | 2 | 4 | 8 | 12 | 14 |

Hình vẽ 5 điểm (số là thứ tự học sinh; học sinh 3 nằm đúng điểm trung bình (10, 8)) và hai đường ta sẽ tính ra: `.` là hướng dữ liệu trải dài nhất, `:` vuông góc với nó.

```
x_2 (điểm lý)
 16 +        :                               .
    |          :                           ..
    |           :                       .5.
    |            :                    ..
 12 +              4               ...
    |                :          ...
    |                 :      ...
    |                  :   ..
  8 +                   .3.
    |                 ..   :
    |              ...      :
    |           ...          :
  4 +        ...               2
    |      ..                    :
    |   .1.                       :
    | ..                           :
  0 +.                               :
    +---------+---------+---------+---------+--> x_1 (điểm toán)
    0         5         10        15        20
```

Nếu mỗi học sinh chỉ được giữ **một** con số, vị trí dọc đường `.` (học khá chung đến đâu) là lựa chọn tốt nhất; vị trí dọc đường `:` (nghiêng về lý hay toán) biến thiên ít hơn.

### 2.2. Chiếu một điểm lên một hướng

Một **hướng** là vector v có `‖v‖ = 1`. Với điểm a tính từ gốc, tích vô hướng `a·v = Σⱼ a[j]·v[j]` là **toạ độ** của hình chiếu dọc theo v (có thể âm); hình chiếu là điểm `(a·v)·v`.

```
                       * a
                      /|
                     / |   đoạn bị bỏ đi: a − (a·v)·v, vuông góc với v
       gốc 0  ------+--o---------->  hướng v
                       o = hình chiếu, cách gốc a·v
```

Ví dụ `a = (3, −4)`, `v = (1, 0)`: toạ độ 3, hình chiếu `(3, 0)`, đoạn bỏ đi `(0, −4)`; Pythagoras: `‖a‖² = 25 = 3² + 4²`.

## 3. Phương sai theo một hướng và ma trận hiệp phương sai

### 3.1. Trừ trung bình (center)

PCA đo độ trải **quanh điểm trung bình**, nên việc đầu tiên là dời gốc toạ độ về đó:

```
x̄ = (1/n) Σᵢ x_i          trung bình từng CỘT, shape (d,)   (NumPy: mean theo axis=0)
X_c = X − x̄               broadcasting: (n, d) − (d,) = (n, d)
```

Ở ví dụ, `x̄ = (10, 8)` và

```
X_c = [[−8, −6], [3, −4], [0, 0], [−3, 4], [8, 6]]        mỗi cột cộng lại bằng 0
```

> **Nhắc lại — phương sai và `ddof`** (chi tiết: module 00, mục 5). Với dãy `z_1, …, z_n` có trung bình z̄, phương sai là `Σᵢ (z_i − z̄)²` chia cho n (`ddof=0`) hoặc cho n − 1 (`ddof=1`). **Module này luôn chia n − 1** (cần n ≥ 2), giống docstring bài 1, bài 2 và scikit-learn `PCA`. Cẩn thận: `np.var`, `np.std` mặc định chia n.

### 3.2. Phương sai theo một hướng

Chiếu cả bộ lên hướng v, mỗi điểm còn một số `z_i = a_i·v`, tức `z = X_c v` với shape `(n, d) @ (d,) = (n,)`. Các `a_i` có tổng bằng 0 nên các `z_i` có trung bình 0, do đó:

```
Var(v) = (1/(n−1)) Σᵢ z_i²         "phương sai của dữ liệu theo hướng v"
```

Sáu hướng thử trên ví dụ (chia n − 1 = 4):

| Hướng v | (1, 0) | (0, 1) | (1, 1)/√2 | (1, −1)/√2 | (0.8, 0.6) | (−0.6, 0.8) |
|---|---|---|---|---|---|---|
| Var(v) | 36.5 | 26 | 49.25 | 13.25 | 50 | 12.5 |

PCA hỏi: **hướng nào cho phương sai lớn nhất?** Không thể thử hết mọi hướng, nên cần công thức.

### 3.3. Ma trận hiệp phương sai (bài 1)

**Hiệp phương sai** của hai cột j và j′ là `(1/(n−1)) Σᵢ X_c[i, j] · X_c[i, j′]`: dương khi hai cột cùng tăng giảm, âm khi ngược chiều, và là phương sai khi `j = j′`. Xếp mọi cặp vào một bảng được **ma trận hiệp phương sai**:

```
C = X_cᵀ X_c / (n − 1)          shape: (d, n) @ (n, d) = (d, d)
```

C vuông, đối xứng, đường chéo là phương sai từng cột. Ở ví dụ:

```
Σ X_c[i,1]² = 64 + 9 + 0 + 9 + 64 = 146          146/4 = 36.5
Σ X_c[i,2]² = 36 + 16 + 0 + 16 + 36 = 104        104/4 = 26
Σ X_c[i,1]·X_c[i,2] = 48 − 12 + 0 − 12 + 48 = 72   72/4 = 18

C = [[36.5, 18],
     [18,   26]]
```

**C cho phương sai theo mọi hướng.** Vì `Σᵢ z_i² = zᵀz` và `(X_c v)ᵀ = vᵀX_cᵀ`:

```
Var(v) = (1/(n−1)) (X_c v)ᵀ(X_c v) = vᵀ [X_cᵀX_c / (n−1)] v = vᵀ C v
shape:  (d,) @ (d, d) @ (d,) = một số
```

Kiểm với `v = (0.8, 0.6)`: `Cv = (36.5·0.8 + 18·0.6, 18·0.8 + 26·0.6) = (40, 30)`, `vᵀCv = 0.8·40 + 0.6·30 = 50`, khớp bảng ở mục 3.2.

Những chỗ dễ sai ở bài 1:

- Đầu vào X **chưa** trừ trung bình, hàm phải tự làm.
- Viết ngược `X_c X_cᵀ` cho ma trận `(n, n)`.
- Bài 1 không cho dùng `np.cov`. Khi tự kiểm, nhớ `np.cov` mặc định coi mỗi **hàng** là một biến nên phải đưa vào `X.T`.
- Module 00 viết C chia n: chỉ khác hệ số `n/(n−1)`, nên vector riêng như nhau, trị riêng khác đúng hệ số đó.

## 4. Hướng tốt nhất là vector riêng

> **Nhắc lại — trị riêng** (chi tiết: module 00, mục 2). `v ≠ 0` là **vector riêng** của ma trận vuông C với **trị riêng** λ nếu `Cv = λv`; ta luôn chọn v có độ dài 1, nên nó cũng là một hướng. Ma trận đối xứng `(d×d)` luôn có d vector riêng **trực chuẩn** (mỗi vector dài 1, đôi một vuông góc) với trị riêng là số thực (chấp nhận).

Xếp trị riêng giảm dần: `λ_1 ≥ λ_2 ≥ … ≥ λ_d`, vector riêng tương ứng `v_1, …, v_d`. Vì `v_qᵀCv_q = λ_q v_qᵀv_q = λ_q`:

- λ_q = phương sai của dữ liệu theo hướng v_q.

Phương sai không âm, nên mọi `λ_q ≥ 0`.

### 4.1. Vì sao v_1 là hướng tốt nhất

Bài toán: làm lớn nhất `vᵀCv` với điều kiện `‖v‖ = 1`. Phải ràng buộc độ dài, vì nhân v với 10 thì `vᵀCv` nhân 100 mà hướng không đổi.

**Bước 1.** d vector riêng trực chuẩn làm thành một hệ trục mới, nên mọi v viết được `v = β_1v_1 + … + β_dv_d`, với `β_q = v·v_q`.

**Bước 2.** Trong hệ trục vuông góc, Pythagoras cho `‖v‖² = Σ_q β_q² = 1`.

**Bước 3.** `Cv = Σ_q β_q λ_q v_q`. Nhân trái với `vᵀ`; các tích `v_pᵀv_q` bằng 0 khi `p ≠ q` và bằng 1 khi `p = q`:

```
vᵀCv = Σ_q λ_q β_q²
```

**Bước 4.** Đây là trung bình có trọng số của các λ (trọng số `β_q²` không âm, tổng bằng 1), nên không vượt quá λ lớn nhất:

```
vᵀCv ≤ λ_1 Σ_q β_q² = λ_1,       dấu bằng đạt được khi v = v_1
```

Vậy **hướng trải rộng nhất là vector riêng của trị riêng lớn nhất**, và phương sai theo hướng đó là λ_1. Điều kiện: nếu `λ_1 > λ_2` thì hướng này duy nhất (không kể dấu); nếu `λ_1 = λ_2` thì mọi hướng trong mặt phẳng của `v_1, v_2` đều tốt như nhau.

### 4.2. Các thành phần tiếp theo

Hướng thứ hai: trải rộng nhất trong số các hướng **vuông góc với v_1**. Khi đó `β_1 = 0` và lập luận trên cho đáp số v_2, phương sai λ_2. Cứ thế tiếp. Các `v_q` gọi là **thành phần chính** (principal components).

Hai tính chất quan trọng:

1. **Các cột toạ độ mới không tương quan.** Hiệp phương sai giữa toạ độ theo v_p và theo v_q (`p ≠ q`) là `v_pᵀCv_q = λ_q v_pᵀv_q = 0`. `test.py` có kiểm tính chất này trên Z.
2. **Tổng phương sai được bảo toàn.** **Vết** `tr(C)` là tổng đường chéo của C, tức tổng phương sai các cột gốc; nó bằng tổng trị riêng (chấp nhận). Ở ví dụ `36.5 + 26 = 62.5 = 50 + 12.5`.

### 4.3. Cách nhìn thứ hai: lỗi tái tạo nhỏ nhất

Giữ một hướng v, điểm a được thay bằng hình chiếu `(a·v)v`. Từ tam giác vuông ở mục 2.2:

```
‖a − (a·v)v‖² = ‖a‖² − (a·v)²
```

Cộng trên mọi điểm rồi chia n − 1:

```
(1/(n−1)) Σᵢ ‖a_i − (a_i·v)v‖²  =  tr(C)  −  vᵀCv
        lỗi bỏ đi                  cố định    phương sai giữ lại
```

Số hạng `tr(C)`, chính là `(1/(n−1)) Σᵢ ‖a_i‖²`, không phụ thuộc v, nên **làm phương sai lớn nhất chính là làm lỗi nhỏ nhất**. Với k hướng trực chuẩn, lỗi bằng `tr(C)` trừ tổng k phương sai; chọn `v_1, …, v_k` làm tổng đó lớn nhất, bằng `λ_1 + … + λ_k` (chấp nhận, không chứng minh; trực giác: mỗi bước lấy hướng tốt nhất còn lại).

PCA **không phải** hồi quy tuyến tính. Đường OLS của module 01 (đoán x_2 từ x_1) làm nhỏ nhất sai số **theo chiều dọc**, ở ví dụ có độ dốc `72/146 ≈ 0.493`; đường PCA làm nhỏ nhất khoảng cách **vuông góc**, có độ dốc `0.6/0.8 = 0.75`.

## 5. Thuật toán và một ví dụ số trọn vẹn

```
1. Center: X_c = X − mean(X)          (bắt buộc; thường chuẩn hoá luôn nếu đặc trưng khác đơn vị)
2. Hiệp phương sai: C = X_cᵀX_c / (n − 1)        (d × d)
3. Trị riêng/vector riêng của C: C v = λ v, sắp λ giảm dần
4. Thành phần chính (components) = k vector riêng đầu, W (d × k)
5. Chiếu: Z = X_c W                    (n × k)
6. Tái tạo: X̂ = Z Wᵀ + mean
```

`mean(X)` là trung bình **từng cột**; chuẩn hoá ở mục 10. W xếp thành phần theo **cột**, còn `components_` theo **hàng** (mục 7.1).

**Bước 1–2** đã làm ở mục 3.

**Bước 3.** `Cv = λv` có nghiệm `v ≠ 0` khi định thức `det(C − λI) = 0` (module 00, mục 2):

```
(36.5 − λ)(26 − λ) − 18² = 0
λ² − 62.5λ + 625 = 0
λ = (62.5 ± √(62.5² − 4·625)) / 2 = (62.5 ± 37.5) / 2     →   λ_1 = 50,  λ_2 = 12.5
```

Gọi `v = (g, h)`:

```
λ = 50:     (36.5 − 50)g + 18h = 0   →  h = 0.75g       →  chia cho độ dài: ±(0.8, 0.6)
λ = 12.5:   (36.5 − 12.5)g + 18h = 0 →  h = −(4/3)g     →  ±(−0.6, 0.8)
```

Cả hai dấu đều đúng; ta chọn `v_1 = (0.8, 0.6)`, `v_2 = (−0.6, 0.8)` theo quy ước ở mục 7.2.

**Bước 4–5.** Toạ độ `a·v_1 = 0.8·a[1] + 0.6·a[2]` và `a·v_2 = −0.6·a[1] + 0.8·a[2]`.

**Bước 6** với k = 1: `x̂ = x̄ + (a·v_1)·v_1`.

| Học sinh | x | a = x − x̄ | toạ độ trên v_1 | toạ độ trên v_2 | x̂ khi k = 1 |
|---|---|---|---|---|---|
| 1 | (2, 2) | (−8, −6) | −10 | 0 | (2, 2) |
| 2 | (13, 4) | (3, −4) | 0 | −5 | (10, 8) |
| 3 | (10, 8) | (0, 0) | 0 | 0 | (10, 8) |
| 4 | (7, 12) | (−3, 4) | 0 | 5 | (10, 8) |
| 5 | (18, 14) | (8, 6) | 10 | 0 | (18, 14) |

Kiểm: phương sai của hai cột toạ độ là `200/4 = 50 = λ_1` và `50/4 = 12.5 = λ_2`.

Học sinh 1, 3 và 5 nằm sẵn trên đường chính nên được tái tạo đúng. Học sinh 2 và 4 chỉ lệch theo hướng bị bỏ nên bị dồn về điểm trung bình. Với k = 2, X̂ = X.

(NumPy giải bước 3 bằng `np.linalg.eigh`: trị riêng **tăng** dần, vector riêng là các **cột**, dấu tuỳ thư viện.)

## 6. PCA qua SVD

### 6.1. SVD là gì

**SVD** (Singular Value Decomposition, phân tích giá trị kỳ dị): mọi ma trận `(n × d)`, kể cả không vuông, đều tách được thành ba ma trận (chấp nhận). Áp dụng cho X_c, với `r = min(n, d)`:

```
X_c = U S Vᵀ        (U: n×r, S: đường chéo, Vᵀ: r×d)
```

- Các cột `u_q` của U trực chuẩn: `UᵀU = I` (r × r).
- Các cột `v_q` của V trực chuẩn: `VᵀV = I` (r × r).
- S là ma trận chéo; các số `s_1 ≥ s_2 ≥ … ≥ s_r ≥ 0` là **giá trị kỳ dị**.

Đây là **thin SVD** (SVD gọn). Bản đầy đủ (mặc định của `np.linalg.svd`) làm U to `(n × n)`, Vᵀ to `(d × d)` mà phần thừa không đóng góp vào tích; `full_matrices=False` cho bản gọn.

Ba chỗ dễ nhầm:

- NumPy trả giá trị kỳ dị là **vector** `(r,)`, không phải ma trận S.
- Giá trị trả về thứ ba là **Vᵀ**, không phải V: thành phần chính nằm ở **hàng**.
- r không chắc là **hạng** (số cột độc lập tối đa). Sau khi center, các hàng của X_c cộng lại bằng 0 nên hạng không quá `min(n − 1, d)`. Khi `n ≤ d`, `s_r` bằng 0 (trên máy ra số cực nhỏ) và hướng đi kèm không mang ý nghĩa.

### 6.2. Liên hệ với ma trận hiệp phương sai

Thay `X_c = U S Vᵀ` vào C, dùng `(U S Vᵀ)ᵀ = V S Uᵀ` (S đối xứng) và `UᵀU = I`:

```
C = X_cᵀX_c / (n−1) = V S (UᵀU) S Vᵀ / (n−1) = V (S² / (n−1)) Vᵀ
shape khi lấy thin SVD:  (d, r) @ (r, r) @ (r, d) = (d, d)
```

Nhân hai vế với `v_q`: `Vᵀv_q` là vector có số 1 ở vị trí q và 0 ở chỗ khác (các cột trực chuẩn), nên:

```
C v_q = (s_q² / (n−1)) v_q
```

Đây đúng là phương trình trị riêng. Kết luận:

- Hàng của `Vᵀ` = thành phần chính.
- `λ_q = s_q² / (n − 1)`.
- `Z = X_c V_k = U_k S_k`.

Dòng cuối: `X_c V = U S VᵀV = U S`, lấy k cột đầu. Khi `n < d`, thin SVD chỉ cho r = n giá trị; các trị riêng còn lại của C đều bằng 0.

### 6.3. Ví dụ số

Với ví dụ 5 học sinh, ta đã biết λ và V nên suy ngược được SVD:

```
s_q = √((n − 1)·λ_q):      s_1 = √200 ≈ 14.1421,    s_2 = √50 ≈ 7.0711
u_q = (cột toạ độ q) / s_q:
      u_1 ≈ (−0.7071, 0, 0, 0, 0.7071)
      u_2 ≈ (0, −0.7071, 0, 0.7071, 0)
Vᵀ = [[ 0.8, 0.6],
      [−0.6, 0.8]]
```

```python
import numpy as np

A = np.array([[-8.0, -6.0], [3.0, -4.0], [0.0, 0.0], [-3.0, 4.0], [8.0, 6.0]])
U, s, Vh = np.linalg.svd(A, full_matrices=False)
print(U.shape, s.shape, Vh.shape)              # (5, 2) (2,) (2, 2)
print(s.round(4))                              # [14.1421  7.0711], đã giảm dần
print((s ** 2 / 4).round(4))                   # [50.  12.5]
print(Vh.round(3))                             # hàng 1: ±(0.8, 0.6); hàng 2: ±(-0.6, 0.8)
print(np.allclose(U @ np.diag(s) @ Vh, A))     # True
```

Dấu của từng cặp `(u_q, v_q)` có thể khác giữa các máy: đổi cả hai cùng lúc thì tích không đổi.

### 6.4. Vì sao dùng SVD (cách dùng trong thực tế)

- Ổn định số hơn tính C rồi phân rã trị riêng, và không cần tạo ma trận d × d.

Ổn định hơn vì lập `X_cᵀX_c` là **bình phương** các con số, mà số thực 64 bit chỉ giữ khoảng 16 chữ số. Một hướng có `s = 10⁻⁸` cạnh một hướng có `s = 1` chỉ đóng góp `10⁻¹⁶` vào tích; khi hai hướng không trùng trục toạ độ, phần này cộng lẫn vào các số cỡ 1 và bị làm tròn mất, trong khi SVD làm thẳng trên X_c vẫn thấy nó. Về bộ nhớ: d = 10 000 thì C có 10⁸ phần tử, khoảng 800 MB.

SVD còn là nền của: hệ gợi ý (matrix factorization), LSA trong xử lý văn bản, nén ảnh, pseudo-inverse. (Matrix factorization: viết một ma trận lớn thành tích các ma trận nhỏ; LSA: tìm chủ đề ẩn trong bảng từ × văn bản; pseudo-inverse: "nghịch đảo suy rộng" cho ma trận không khả nghịch.)

## 7. Lớp PCA trong bài tập

### 7.1. fit lưu gì (bài 2)

Docstring yêu cầu `np.linalg.svd(Xc, full_matrices=False)` với `Xc` là X đã trừ trung bình. `fit(X)` chỉ nhận X (không có nhãn y) và lưu bốn thuộc tính:

| Thuộc tính | Shape | Là gì |
|---|---|---|
| `mean_` | `(d,)` | x̄, trung bình từng cột |
| `components_` | `(k, d)` | k **hàng** đầu của Vᵀ |
| `explained_variance_` | `(k,)` | `λ_q = s_q²/(n−1)`, k giá trị đầu |
| `explained_variance_ratio_` | `(k,)` | k tỉ lệ đầu, mẫu số là tổng phương sai của **mọi** thành phần (mục 8.1) |

Cuối cùng `fit` phải **`return self`**: `test.py` viết `m.PCA(2).fit(X)` rồi đọc thuộc tính từ kết quả, và `fit_transform` (đã viết sẵn) là `self.fit(X).transform(X)`. Thiếu dòng này, `fit` trả `None` và bạn gặp `AttributeError`.

**Hai cách xếp thành phần.** Công thức toán dùng W `(d, k)`, mỗi thành phần một cột. Code (theo scikit-learn) dùng `components_ = Wᵀ`, shape `(k, d)`, mỗi thành phần một hàng: `components_[0]` là v_1.

Điều kiện và bẫy:

- `n_components` là số nguyên, `1 ≤ k ≤ r`. Cắt lát (slice) quá dài trong NumPy **không báo lỗi**: xin 5 hàng từ mảng 2 hàng chỉ nhận 2.
- Không sửa X của người gọi tại chỗ (module 00, mục 6): `X -= …` làm hỏng dữ liệu dùng về sau.

### 7.2. Quy ước dấu

- Dấu của mỗi vector riêng là tuỳ ý (v và −v đều đúng) → khi so sánh kết quả, cố định quy ước dấu.

Lý do: `C(−v) = λ(−v)`, và v, −v cùng nằm trên một đường thẳng, cho cùng phương sai. Docstring quy định:

> đổi dấu mỗi component sao cho phần tử có trị tuyệt đối lớn nhất là dương.

"Mỗi component" là mỗi **hàng** của `components_`. Ví dụ (hai hàng trực chuẩn, ba đặc trưng):

| Hàng trước khi sửa | Phần tử có trị tuyệt đối lớn nhất | Việc làm | Hàng sau khi sửa |
|---|---|---|---|
| (0.6, −0.8, 0) | −0.8, âm | nhân cả hàng với −1 | (−0.6, 0.8, 0) |
| (−0.48, −0.36, 0.8) | 0.8, dương | giữ nguyên | (−0.48, −0.36, 0.8) |

Chỉ phần tử có trị tuyệt đối lớn nhất quyết định. Ở ví dụ học sinh, mục 5 đã chọn sẵn `v_2 = (−0.6, 0.8)`; nếu SVD trả về `−v_2 = (0.6, −0.8)` thì phải đổi thành `(−0.6, 0.8)`. Vòng lặp qua k hàng là ổn; muốn vector hoá thì dùng công cụ ở module 00, mục 6.

- **Toạ độ đổi dấu theo thành phần.** Lật `v_q` thì cột q của Z cũng lật, còn tái tạo không đổi vì `(−z)(−v) = z·v`. Bẫy: lật Vᵀ rồi tính Z bằng `U_k S_k` (U chưa lật) thì hai bên lệch dấu. Tính Z từ `components_` đã sửa (mục 7.3) thì tự khớp.
- **Hoà.** Nếu hai phần tử cùng trị tuyệt đối lớn nhất, như `(1, −1)/√2`, quy ước không quyết định được; trong máy, sai số làm tròn ở chữ số cuối có thể quyết định thay. `(1, −1)/√2` chính là v₂ của bài tính tay; `test_hand_example` không kiểm dấu ở ví dụ đó (chỉ so **trị tuyệt đối** của `components_[0]`).

`test_pca_vs_sklearn` so `components_` với kết quả scikit-learn đã áp cùng quy ước, nên thiếu bước sửa dấu có thể FAIL dù các hướng đều đúng.

### 7.3. transform, inverse_transform (bài 2)

Công thức trong docstring, kèm shape:

```
transform(X)          = (X − mean) @ components_.T        (n, d) @ (d, k) = (n, k)
inverse_transform(Z)  = Z @ components_ + mean            (n, k) @ (k, d) = (n, d), rồi cộng (d,)
```

`mean` ở cả hai là `mean_` **học lúc fit**, kể cả khi X là dữ liệu mới. Học sinh mới (15, 13): `a = (5, 5)`, hai toạ độ là 7 và 1; với k = 1, `x̂ = (10, 8) + 7·(0.8, 0.6) = (15.6, 12.2)`. Lỡ trừ trung bình của chính dữ liệu mới thì với một mẫu duy nhất, toạ độ luôn bằng 0.

**Bẫy shape.** Khi k = d, `components_` là ma trận vuông, quên `.T` vẫn chạy và cho số sai:

```python
import numpy as np

P = np.array([[0.8, 0.6], [-0.6, 0.8]])    # hai thành phần xếp theo HÀNG
a = np.array([-8.0, -6.0])                  # học sinh 1 đã trừ trung bình
print(a @ P.T)                              # [-10.   0.]: đúng
print(a @ P)                                # [-2.8 -9.6]: SAI mà không báo lỗi
print(P[:5].shape)                          # (2, 2): cắt quá dài cũng không báo lỗi
```

## 8. Explained variance và chọn số thành phần

### 8.1. explained_variance_ratio_ (bài 2)

Tổng phương sai là `λ_1 + … + λ_r = tr(C)`. Phần mà thành phần q **giải thích** được:

- **Explained variance ratio**: `ρ_q = λ_q / Σλ`. Chọn k sao cho tổng tích luỹ ≥ 90–95%, hoặc theo scree plot.

(Scree plot: mục 8.2.) `Σλ` lấy trên **mọi** r thành phần, không chỉ k thành phần giữ lại; cũng có `ρ_q = s_q² / Σs²`. Ở ví dụ `ρ = (50/62.5, 12.5/62.5) = (0.8, 0.2)`. Với `PCA(1)` kết quả là `[0.8]`; nếu ra `[1.0]` là bạn đã chia cho tổng của riêng phần giữ lại.

Điều kiện: tổng phương sai phải dương. Nếu mọi mẫu giống hệt nhau thì ρ là `0/0`, không xác định.

### 8.2. Chọn k theo ngưỡng (bài 3)

**Tổng tích luỹ** là `ρ_1`, `ρ_1 + ρ_2`, … (NumPy: `np.cumsum`). Bài 3 hỏi: số thành phần **nhỏ nhất** để tổng tích luỹ **≥** τ. Ví dụ:

```
ratios     = [0.45, 0.25, 0.15, 0.10, 0.05]
tích luỹ   = [0.45, 0.70, 0.85, 0.95, 1.00]
```

| τ | 0.40 | 0.70 | 0.71 | 0.90 | 1.0 |
|---|---|---|---|---|---|
| số thành phần | 1 | 2 | 3 | 4 | 5 |

Kết quả là **số lượng** (từ 1), không phải chỉ số mảng (từ 0). Bằng đúng ngưỡng thì đã đạt (τ = 0.70 cho 2).

Điều kiện: τ không lớn hơn tổng của cả mảng. `ratios` lấy từ `PCA(k)` với k nhỏ thường có tổng dưới 1, ngưỡng có thể không bao giờ đạt. Muốn chọn k: fit với `n_components = min(n, d)`, đưa mảng tỉ lệ đầy đủ vào hàm bài 3, rồi fit lại với số vừa tìm.

**Scree plot** là đồ thị tỉ lệ (hoặc trị riêng) theo số thứ tự thành phần. Với bộ rượu vang `load_wine` (178 mẫu, 13 đặc trưng) đã chuẩn hoá (mỗi cột trừ trung bình, chia độ lệch chuẩn; mục 10), mỗi `#` là khoảng 1%:

```
 q |  ρ_q  | tích luỹ
 1 | 0.362 | 0.362 | ####################################
 2 | 0.192 | 0.554 | ###################
 3 | 0.111 | 0.665 | ###########
 4 | 0.071 | 0.736 | #######
 5 | 0.066 | 0.802 | #######
 6 | 0.049 | 0.851 | #####
 7 | 0.042 | 0.893 | ####
 8 | 0.027 | 0.920 | ###
 9 | 0.022 | 0.942 | ##
10 | 0.019 | 0.962 | ##
11 | 0.017 | 0.979 | ##
12 | 0.013 | 0.992 | #
13 | 0.008 | 1.000 | #
```

Ngưỡng 90% cần 8 thành phần, 95% cần 10. Cách đọc khác là tìm "khuỷu tay", nơi đồ thị chuyển từ dốc sang gần phẳng (ở đây quanh q = 4), một mẹo bằng mắt.

Mức 90–95% là thói quen, không phải luật. Khi PCA đứng trước một mô hình, hãy chọn k bằng **cross-validation**: chia train thành vài phần, lần lượt giữ một phần để chấm mô hình học trên các phần còn lại, lấy điểm trung bình (module 03).

### 8.3. Sai số dấu phẩy động

Máy lưu số thập phân gần đúng, nên tổng "đúng bằng ngưỡng" trên giấy có thể hụt một chút:

```python
import numpy as np

cum = np.cumsum([0.7, 0.2, 0.1])
print(cum.tolist())             # [0.7, 0.8999999999999999, 0.9999999999999999]
print((cum >= 0.9).tolist())    # [False, False, True]: lẽ ra phần tử thứ hai đã đạt
print(bool((cum >= 1.0).any()))  # False: ngưỡng 1.0 "không bao giờ đạt"
```

So thẳng `≥ 0.9` sẽ trả lời 3 thay vì 2; với ngưỡng 1.0 thì tuỳ cách viết mà ra lỗi hoặc số vô lý (`np.argmax` trên mảng toàn `False` trả 0 mà không báo gì). Ngay ví dụ học sinh, tỉ lệ đầu tính bằng máy có thể là `0.7999999999999999`.

Cách chữa: cho phép một **dung sai** rất nhỏ, coi là đạt khi tổng ≥ τ trừ đi cỡ 10⁻⁹, lớn hơn nhiều so với sai số làm tròn và nhỏ hơn mọi chênh lệch có ý nghĩa.

## 9. Tái tạo và lỗi tái tạo

### 9.1. Tái tạo

Từ k toạ độ, dựng lại điểm trong không gian d chiều:

```
x̂ = x̄ + z_1·v_1 + … + z_k·v_k          (z_q ở đây là toạ độ của một điểm trên v_q)
X̂ = Z Wᵀ + x̄ = Z @ components_ + mean_
```

Gộp hai phép: `X̂ = X_c V_k V_kᵀ + x̄`. Khi `k < d`, ma trận `V_k V_kᵀ` `(d × d)` **không** phải I (dù `V_kᵀV_k = I`): nó giữ phần nằm trong không gian con và xoá phần vuông góc. Khi `k = r` không mất gì: X̂ = X (tới sai số làm tròn).

Hai ứng dụng:

- **Nén**: lưu Z, `components_`, `mean_` thay cho X. `load_digits` (ảnh chữ số 8×8, n = 1797, d = 64) có 115 008 số; với k = 10 chỉ cần `17 970 + 640 + 64 = 18 674` số, khoảng 1/6, đổi lại ảnh bị nhoè.
- **Giảm nhiễu**: đúng khi tín hiệu nằm trong vài hướng phương sai lớn còn nhiễu nhỏ rải đều mọi hướng; không đúng nếu thông tin cần giữ có phương sai nhỏ.

### 9.2. Lỗi tái tạo (bài 4)

`reconstruction_error(X, X_hat)` là sai số bình phương trung bình trên **mọi phần tử**:

```
err = (1/(n·d)) Σᵢ Σⱼ (X[i, j] − X̂[i, j])²
```

Đó là trung bình trên cả `n·d` ô; "tổng theo hàng rồi lấy trung bình" sẽ lớn gấp d lần. Hai mảng phải cùng shape: nếu một bên là `(d,)`, broadcasting vẫn cho ra một con số mà không báo lỗi.

**Liên hệ với trị riêng bị bỏ.** Khi X̂ là tái tạo PCA của chính dữ liệu đã fit, phần mất của điểm i gồm các toạ độ theo `v_{k+1}, …, v_d`, nên theo Pythagoras:

```
Σᵢ ‖x_i − x̂_i‖² = Σᵢ Σ_{q>k} (a_i·v_q)² = Σ_{q>k} (n−1)·λ_q = Σ_{q>k} s_q²
err = Σ_{q>k} s_q² / (n·d)
```

Hệ quả: tăng k thêm 1 thì lỗi giảm đúng `s_{k+1}²/(n·d)`: không bao giờ tăng, giảm thật sự khi `s_{k+1} > 0`, và bằng 0 khi k đạt hạng của X_c.

### 9.3. Ví dụ số

Với ví dụ học sinh (n·d = 10):

| k | Phần bị bỏ | err | Từ công thức |
|---|---|---|---|
| 0 (chỉ đoán x̄) | cả hai hướng | 25 | (200 + 50)/10 |
| 1 | v_2 | 5 | 50/10 |
| 2 | không | 0 | |

Kiểm dòng k = 1 bằng bảng ở mục 5: chỉ học sinh 2 và 4 sai, lệch `(3, −4)` và `(−3, 4)`, tổng bình phương 50, chia 10 được 5. Tỉ số `5/25 = 0.2 = ρ_2`.

Trên `load_digits`, err lần lượt khoảng 13.42 (k = 2), 4.91 (k = 10), 0.849 (k = 29) và ≈ 0 từ k = 61: 3 cột pixel là hằng số, hạng chỉ còn 61.

## 10. Chuẩn hoá trước PCA, và chỉ fit trên train

PCA đo độ trải bằng chính các con số, nên **phụ thuộc đơn vị đo**. Ở ví dụ học sinh, đổi thang điểm lý lên gấp 10 lần: `C = [[36.5, 180], [180, 2600]]`, thành phần đầu thành khoảng `(0.070, 0.998)` với `ρ_1 ≈ 0.991`. Gần như chỉ còn cột lý, dù thông tin không đổi.

**Chuẩn hoá** (module 00, mục 1): mỗi cột trừ trung bình rồi chia độ lệch chuẩn σ̂ⱼ của cột đó:

```
X_std[i, j] = (X[i, j] − x̄[j]) / σ̂ⱼ
```

- Điều kiện `σ̂ⱼ > 0`. Cột hằng số thì thay mẫu số bằng 1, cột đó thành toàn 0.
- Nếu σ̂ⱼ chia n − 1 (và không có cột hằng số), C của X_std chính là **ma trận tương quan** (ô là hệ số tương quan, module 00, mục 5; đường chéo toàn 1), tổng trị riêng bằng d. `StandardScaler` chia n, nên tổng trị riêng (vẫn chia n − 1) là `d·n/(n−1)`; với `load_wine` là khoảng 13.07 chứ không đúng 13. Hai cách cho **cùng** thành phần và cùng ρ, vì mọi cột chỉ khác nhau một hệ số chung.

Ví dụ học sinh sau chuẩn hoá: tương quan hai cột là `18/√(36.5·26) ≈ 0.584`, thành phần đầu là `(1, 1)/√2`, `ρ ≈ (0.792, 0.208)`.

Trên `load_wine`:

| | ρ_1 | ρ_2 | Vì sao |
|---|---|---|---|
| Không chuẩn hoá | 0.998 | 0.002 | cột `proline` có độ lệch chuẩn khoảng 314, mọi cột khác dưới 15 |
| Đã chuẩn hoá | 0.362 | 0.192 | mọi cột được xét ngang nhau |

Không phải lúc nào cũng chuẩn hoá. Khi các cột **cùng đơn vị** và chênh lệch phương sai có ý nghĩa (cường độ pixel), chia cho σ̂ sẽ khuếch đại các cột gần như không đổi, vốn chủ yếu là nhiễu.

**Fit chỉ trên train.** x̄, các thành phần (và mean, std khi chuẩn hoá) đều được **học** từ dữ liệu:

- Fit PCA **chỉ trên train**, rồi transform test (tránh leakage).

**Leakage** là để thông tin của tập test lọt vào lúc học. Trong scikit-learn, `Pipeline` (chuỗi các bước được fit cùng nhau) làm đúng việc này tự động (mục 13).

## 11. Giới hạn, khi nào dùng

- PCA tuyến tính → không mở được cấu trúc phi tuyến (Swiss roll). Dùng Kernel PCA, t-SNE, UMAP, autoencoder.

**Swiss roll** là một tấm phẳng cuộn lại trong không gian 3 chiều. Ví dụ đơn giản hơn: các điểm trên một đường cong, chỉ cần một con số (vị trí dọc đường cong) để mô tả, nhưng PCA chỉ biết đường **thẳng**:

```
 x_2
  |  o                           o
  |    o                       o
  |  -----o-----------------o------    <- đường thẳng tốt nhất vẫn sai nhiều
  |          o           o
  |              o  o  o
  +---------------------------------> x_1
```

(**Kernel PCA**: PCA sau khi ánh xạ phi tuyến bằng kernel, module 07. **t-SNE, UMAP**: xếp điểm lên mặt phẳng sao cho láng giềng vẫn gần nhau. **Autoencoder**: mạng nơ-ron nén rồi tái tạo.)

- PCA không dùng nhãn → hướng phương sai lớn chưa chắc phân tách lớp tốt (khi đó dùng LDA).

```
 x_2
  |    o o o o o o o o o o o o        lớp o
  |
  |    x x x x x x x x x x x x        lớp x
  +--------------------------------> x_1
   PC1 nằm ngang: chiếu lên đó, hai lớp chồng khít. Trục phân biệt lớp bị bỏ khi k = 1.
```

**LDA** (Linear Discriminant Analysis) tìm hướng chiếu làm các lớp tách xa nhau so với độ phân tán trong mỗi lớp, tức là có dùng nhãn.

- Thành phần chính khó diễn giải (tổ hợp mọi đặc trưng gốc).
- **Nhạy với ngoại lai**, vì phương sai dùng bình phương. Thêm vào 5 học sinh một điểm nhập sai (40, −10): thành phần đầu thành khoảng `(0.885, −0.465)`, từ dốc lên đổi sang dốc xuống.
- **t-SNE / UMAP** chỉ để trực quan hoá: khoảng cách giữa các cụm và kích thước cụm trên hình không có ý nghĩa định lượng.

**Nên dùng khi:** nhiều đặc trưng số tương quan mạnh; cần vẽ 2D để nhìn sơ bộ (nhớ xem 2 thành phần giữ được bao nhiêu); cần nén hoặc tăng tốc mô hình phía sau.

**Không nên khi:** cần giữ ý nghĩa từng đặc trưng; cấu trúc cong; đặc trưng gần như không tương quan trên thang đo đã chuẩn hoá (các ρ xấp xỉ nhau, bỏ cái nào cũng mất nhiều).

## 12. Lỗi hay gặp

| Lỗi | Hậu quả | Cách tránh |
|---|---|---|
| Không trừ trung bình trước SVD | thành phần bị kéo về phía điểm trung bình, không báo lỗi | center theo cột (mục 3.1) |
| Chia n thay vì n − 1 | trị riêng lệch hệ số `(n−1)/n` | mục 3.1 |
| Nhầm Vᵀ với V, hoặc quên `.T` | sai âm thầm khi ma trận vuông | thành phần nằm ở **hàng** (mục 7.3) |
| Tỉ lệ chia cho tổng k giá trị giữ lại | tổng tỉ lệ luôn bằng 1 | mục 8.1 |
| So với ngưỡng không có dung sai | dư một thành phần, hoặc lỗi | mục 8.3 |
| Không chuẩn hoá đặc trưng khác đơn vị | thành phần đầu gần như là cột thang đo lớn nhất | mục 10 |
| Fit PCA trên cả test | leakage | fit trên train, hoặc `Pipeline` |

## 13. scikit-learn

Đoạn dưới chạy được nguyên văn, dùng dữ liệu có sẵn.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)          # 569 mẫu, 30 đặc trưng rất khác thang đo
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

scaler = StandardScaler().fit(X_train)              # mean, std chỉ học từ train
X_train_scaled = scaler.transform(X_train)
pca = PCA(n_components=0.95)          # giữ 95% phương sai
Z = pca.fit_transform(X_train_scaled)
print(pca.explained_variance_ratio_.round(3), pca.n_components_, Z.shape)

# PCA đứng trước một mô hình: chọn số thành phần bằng cross-validation, chỉ trên train
pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA()), ("clf", LogisticRegression(max_iter=5000))])
grid = [2, 5, 10, 20, 30]
search = GridSearchCV(pipe, {"pca__n_components": grid}, cv=5)
search.fit(X_train, y_train)
for k, acc in zip(grid, search.cv_results_["mean_test_score"]):
    print("k =", k, "| accuracy cross-validation", round(float(acc), 3))
print("chọn", search.best_params_, "| accuracy test (đo một lần):", round(search.score(X_test, y_test), 3))
```

`accuracy` là tỉ lệ mẫu đoán đúng lớp; `LogisticRegression` là bộ phân loại ở module 02; `stratify=y` giữ tỉ lệ lớp (module 00b). Với seed trong đoạn (scikit-learn 1.9.1): 95% phương sai ứng với 10 thành phần, cross-validation cũng chọn 10, accuracy test khoảng 0.965.

Khác biệt cần biết so với bài tập:

- `PCA` của scikit-learn tự trừ trung bình nhưng **không** chuẩn hoá.
- `n_components` là số thực trong (0, 1) thì scikit-learn lấy số thành phần để tổng tích luỹ **vượt** ngưỡng (lớn hơn hẳn), còn bài 3 tính cả trường hợp bằng. Lớp `PCA` bài 2 chỉ nhận số nguyên.
- Dấu thành phần có thể khác giữa các phiên bản; khi so kết quả hãy áp cùng một quy ước cho cả hai bên.

---

## Câu hỏi ôn tập

1. Vì sao phải center dữ liệu trước PCA?
2. Hai đặc trưng: chiều cao (cm) và cân nặng (tấn). Không chuẩn hoá thì thành phần chính đầu sẽ ra sao?
3. Có 100 đặc trưng, 3 thành phần đầu giải thích 98% phương sai. Điều đó nói gì về dữ liệu?
4. PCA có giúp tăng accuracy của phân loại không?

<details><summary>Đáp án</summary>

1. PCA tìm hướng phương sai quanh mean. Không center thì hướng đầu tiên chủ yếu trỏ về phía mean thay vì hướng trải rộng.
2. Gần như trùng trục chiều cao vì số đo theo cm có phương sai lớn hơn rất nhiều so với số đo theo tấn.
3. Dữ liệu gần như nằm trên một không gian con 3 chiều — các đặc trưng tương quan rất mạnh.
4. Có thể (giảm nhiễu, giảm overfit) hoặc không (mất thông tin phân biệt nằm ở hướng phương sai nhỏ). Phải kiểm chứng bằng cross-validation.

Chú thích: ý "trỏ về phía mean" ở câu 1 rõ nhất khi điểm trung bình nằm xa gốc toạ độ so với độ trải của dữ liệu. Ở câu 3, kết luận "tương quan rất mạnh" cần điều kiện các đặc trưng cùng thang đo (ví dụ đã chuẩn hoá): nếu chưa, 3 đặc trưng thang đo rất lớn, không tương quan gì, cũng đủ chiếm 98%.
</details>

## Bài tính tay

Dữ liệu 2D đã center: (−2, −2), (−1, −1), (0, 0), (1, 1), (2, 2), cộng (1, −1), (−1, 1).

**B1.** Tính ma trận hiệp phương sai (chia n − 1). Tìm trị riêng, vector riêng và explained variance ratio.

<details><summary>Đáp án</summary>

n = 7. Σx² = 4+1+0+1+4+1+1 = 12, Σy² = 12, Σxy = 4+1+0+1+4−1−1 = 8. C = [[2, 4/3], [4/3, 2]].
Trị riêng: 2 ± 4/3 → λ₁ = 10/3, λ₂ = 2/3. Vector riêng: v₁ = (1, 1)/√2, v₂ = (1, −1)/√2.
Explained variance ratio: 10/12 ≈ 0.833, 2/12 ≈ 0.167.

(Trong đáp án, x và y là hai toạ độ của một điểm, y không phải nhãn.)
</details>

**B2.** Với dữ liệu B1, giữ k = 1. Tính toạ độ của 7 điểm trên v₁, dữ liệu tái tạo và lỗi tái tạo (trung bình trên mọi phần tử). Kiểm lại bằng λ₂.

**B3.** X_c cỡ 10 × 3 có `s = (6, 3, 2)`. Tính các λ, các ρ, số thành phần nhỏ nhất đạt ngưỡng 0.9, và lỗi tái tạo khi k = 1.

<details><summary>Đáp án B2–B3</summary>

**B2.** Toạ độ `(a[1] + a[2])/√2`: −2√2, −√2, 0, √2, 2√2, 0, 0. Năm điểm đầu tái tạo đúng, (1, −1) và (−1, 1) thành (0, 0). Lỗi `(2 + 2)/14 = 2/7 ≈ 0.286`; kiểm `(n−1)·λ₂/(n·d) = 6·(2/3)/14`.

**B3.** `λ = s²/9 = (4, 1, 4/9)`; `ρ = s²/49 ≈ (0.735, 0.184, 0.082)`; tích luỹ 0.735, 0.918, 1 nên cần **2**; lỗi `(3² + 2²)/(10·3) = 13/30 ≈ 0.433`.
</details>

## Bài tập lập trình (`exercises.py`)

| Bài | Hàm/Lớp | Ý chính | Đọc mục |
|---|---|---|---|
| 1 | `covariance_matrix(X)` | tự trừ trung bình theo cột; kết quả `(d, d)`, chia n − 1; không dùng `np.cov` | 3.1, 3.3 |
| 2 | `PCA` qua SVD: fit, transform, inverse_transform, explained_variance_ratio_ | thin SVD; `components_ (k, d)`; quy ước dấu; tỉ lệ trên tổng mọi thành phần; `fit` trả về `self` | 3.1, 6.1, 6.2, 7.1, 7.2, 7.3, 8.1, 9.1; module 00, mục 6 |
| 3 | `n_components_for_variance(ratios, threshold)` | số lượng nhỏ nhất đạt ≥ ngưỡng; sai số dấu phẩy động | 8.1, 8.2, 8.3 |
| 4 | `reconstruction_error(X, X_hat)` | trung bình bình phương sai số trên mọi phần tử | 9.2 |

Chấm bài: `python run.py 09`. `test_hand_example` cần cả bài 1 và bài 2; `test_reconstruction` cần bài 2 và bài 4.
