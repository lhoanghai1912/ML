# 03 — K-Nearest Neighbors & Cross-Validation

## Học xong module này bạn làm được gì

- Dùng **KNN** (K-Nearest Neighbors, "k láng giềng gần nhất") cho phân loại và hồi quy; tính ma trận khoảng cách không dùng vòng lặp; biết vì sao phải chuẩn hoá đặc trưng.
- Chọn k bằng **K-fold cross-validation** (viết tắt **CV**: chia dữ liệu train thành nhiều phần gọi là **fold**, lần lượt giữ một fold ra chấm điểm, học trên các fold còn lại, rồi lấy trung bình).
- Hiểu **curse of dimensionality** (lời nguyền số chiều); làm hết 5 bài trong `exercises.py`.

## Cần biết trước

- NumPy: `axis`, broadcasting, lấy phần tử bằng mảng chỉ số (module 00, mục 6).
- Train/validation/test, overfit, bias–variance, chuẩn hoá, data leakage (module 00, mục 1).
- Vector, chuẩn, ma trận khoảng cách (module 00, mục 2); kỳ vọng, phương sai (module 00, mục 5).

## Bảng ký hiệu

| Ký hiệu | Nghĩa | Shape |
|---|---|---|
| `n`, `m`, `d` | số mẫu train, số điểm cần dự đoán (điểm truy vấn), số đặc trưng | số |
| `i`, `q`, `j` | chỉ số mẫu train, điểm truy vấn, đặc trưng (đếm từ 0) | |
| `X`, `y` | đặc trưng và nhãn train; `X[i]` là mẫu i, `y[i]` là nhãn của nó | `(n, d)`, `(n,)` |
| `x`, `X_new` | một điểm truy vấn; nhiều điểm truy vấn | `(d,)`, `(m, d)` |
| `ŷ` | dự đoán | số hoặc `(m,)` |
| `k` | số láng giềng được hỏi ý kiến (`self.k`) | số |
| `N_k(x)` | tập chỉ số của k mẫu train gần x nhất | k chỉ số |
| `distᵢ` | khoảng cách từ x tới mẫu train i | số |
| `D` | ma trận khoảng cách, `D[q, i]` từ truy vấn q tới mẫu train i | `(m, n)` |
| `C`, `c` | số lớp; một lớp (nhãn nguyên 0, 1, …) | số |
| `[điều kiện]` | bằng 1 nếu điều kiện đúng, 0 nếu sai | số |
| `wᵢ` | trọng số của láng giềng i (mục 5) | số |
| `μ̂ⱼ`, `σ̂ⱼ` | trung bình, độ lệch chuẩn của cột j, tính trên train | số |
| `F`, `f` | số fold, chỉ số fold | số |
| `s_f`, `s̄` | điểm của fold f; trung bình F điểm | số |

Chữ K trong tên "K-fold" là số fold. Để không lẫn với số láng giềng k, file này gọi số fold là **F**. Trong bài tập, tham số `k` của `k_fold_indices` và `cross_val_score` chính là F; `k` của `KNNClassifier`, `KNNRegressor` là số láng giềng.

## Mục lục

1. Trực giác: đoán theo hàng xóm
2. Khoảng cách
3. KNN phân loại
4. KNN hồi quy
5. Trọng số theo khoảng cách
6. Chuẩn hoá đặc trưng trước khi tính khoảng cách
7. K-fold cross-validation và cách chọn k
8. Curse of dimensionality
9. Độ phức tạp và tăng tốc
10. Khi nào dùng và không dùng
11. Lỗi hay gặp
12. scikit-learn

---

## 1. Trực giác: đoán theo hàng xóm

"Hãy cho tôi biết hàng xóm của bạn là ai." Muốn đoán giá một căn nhà, ta xem vài căn giống nó nhất đã bán bao nhiêu. Để dự đoán điểm mới x:

1. Tính khoảng cách từ x tới **mọi** điểm train.
2. Lấy k điểm gần nhất.
3. Phân loại: bỏ phiếu đa số. Hồi quy: trung bình nhãn.

Giả định đứng sau: **điểm gần nhau thì nhãn thường giống nhau**. "Gần" đo bằng gì (mục 2, 6) và hỏi mấy hàng xóm (mục 3.4, 7) quyết định chất lượng của KNN.

### 1.1. Ví dụ chạy suốt bài

Sáu điểm train có hai đặc trưng, nhãn 0 hoặc 1; điểm truy vấn là `x = [3, 3]`:

```
i:      0       1       2       3       4       5
X[i]:   [1, 1]  [2, 3]  [3, 1]  [6, 2]  [5, 4]  [1, 4]
y[i]:   0       0       1       1       1       0
```

Hình dưới: `o` là lớp 0, `x` là lớp 1, số đi kèm là chỉ số i, `?` là điểm truy vấn; trục ngang là đặc trưng thứ nhất (x1), trục đứng là đặc trưng thứ hai.

```
5 |
4 |     o5                  x4
3 |          o1   ?
2 |                              x3
1 |     o0        x2
  +-----+----+----+----+----+----+----> x1
   0    1    2    3    4    5    6
```

### 1.2. Lazy learner, phi tham số

- KNN là **lazy learner** (người học "lười"): `fit` chỉ lưu dữ liệu, mọi công việc dồn vào `predict`.
- KNN là mô hình **phi tham số**: không có bộ tham số cỡ cố định như w; "mô hình" chính là toàn bộ tập train, nên càng nhiều dữ liệu mô hình càng lớn và càng linh hoạt.
- k do người chọn trước, tức là **siêu tham số** (module 00, mục 1).

## 2. Khoảng cách

### 2.1. Euclid

**Khoảng cách Euclid** giữa hai vector a, b cùng d thành phần là độ dài đoạn thẳng nối chúng (định lý Pythagoras cho d chiều):

```
dist(a, b) = ‖a − b‖₂ = √( Σⱼ (aⱼ − bⱼ)² )
```

Mọi bài tập của module này dùng Euclid. Ví dụ từ `x = [3, 3]` tới `X[4] = [5, 4]`: hiệu `[−2, −1]`, khoảng cách `√(4 + 1) = √5 ≈ 2.236`.

Căn bậc hai là hàm tăng, nên xếp theo khoảng cách hay theo **bình phương** khoảng cách cho cùng thứ tự láng giềng. Giá trị thì khác: bài 1 đòi khoảng cách không bình phương.

### 2.2. Các khoảng cách khác

| Tên | Công thức | Khi dùng |
|---|---|---|
| Euclid (L2) | `√Σ(aⱼ−bⱼ)²` | Mặc định |
| Manhattan (L1) | `Σ\|aⱼ−bⱼ\|` | Dữ liệu dạng lưới; một đặc trưng lệch rất lớn ít chi phối hơn so với Euclid |
| Minkowski | `(Σ\|aⱼ−bⱼ\|^p)^{1/p}` với `p ≥ 1` | Tổng quát hoá L1 (p = 1), L2 (p = 2) |
| Cosine | `1 − a·b/(‖a‖‖b‖)`, a và b khác vector 0 | Văn bản, **embedding** (vector biểu diễn do một mô hình khác sinh ra) |
| Hamming | số vị trí khác nhau | Dữ liệu phân loại (màu, tỉnh, …) |

Đổi khoảng cách có thể đổi ai là láng giềng gần nhất. Từ gốc `[0, 0]`, xét `P = [4, 0]` và `Q = [2.5, 2.5]`:

```
Euclid:     P cách 4,   Q cách √12.5 ≈ 3.536    → gần nhất là Q
Manhattan:  P cách 4,   Q cách 2.5 + 2.5 = 5    → gần nhất là P
```

Có một test của bài 2 và 3 dựng tình huống kiểu này để kiểm bạn dùng Euclid. Cosine thì chỉ so **hướng**, bỏ qua độ dài.

### 2.3. Ma trận khoảng cách (bài 1)

Dự đoán cho m điểm truy vấn cần khoảng cách giữa mọi cặp (truy vấn, mẫu train): một ma trận `(m, n)`. Bài 1 viết tổng quát cho hai tập điểm A `(m, d)` và B `(n, d)`: hàng q, cột i của kết quả là khoảng cách từ `A[q]` tới `B[i]`. Ví dụ `A = [[0, 0], [1, 2]]`, `B = [[3, 4], [1, 0], [1, 2]]`:

```
D = [[5,     1, 2.236],        shape (2, 3): 2 hàng theo A, 3 cột theo B
     [2.828, 2, 0    ]]
```

> **Nhắc lại — vector hoá khoảng cách** (chi tiết: module 00, mục 2).
> - Đẳng thức: `‖a − b‖² = ‖a‖² + ‖b‖² − 2 a·b`.
> - Với cả ma trận: số hạng thứ nhất chỉ phụ thuộc hàng của A (đặt thành cột `(m, 1)`), số hạng thứ hai chỉ phụ thuộc hàng của B (đặt thành hàng `(1, n)`), số hạng thứ ba lấy từ tích ma trận `ABᵀ` shape `(m, n)`. Broadcasting ghép ba phần lại.
> - Do sai số làm tròn, đẳng thức có thể cho **số âm rất nhỏ** khi hai điểm trùng hoặc gần trùng, nên phải **kẹp** về ≥ 0.

Từ ma trận bình phương khoảng cách tới đáp án bài 1 còn hai việc, đúng thứ tự: **kẹp** các ô âm về 0, **rồi mới** lấy căn từng phần tử. Lấy căn trước thì đã muộn: căn của số âm là `nan` (not a number), chỉ kèm một cảnh báo. Khi sắp xếp, NumPy đẩy `nan` xuống **cuối**, nên điểm đáng lẽ gần nhất bị coi là xa nhất mà chương trình vẫn chạy:

```python
import numpy as np

print(np.argsort([3.0, np.nan, 1.0]))        # [2 0 1]: vị trí của nan đứng cuối cùng
```

Bẫy khác: **nhầm trục** khi tính bình phương chuẩn từng hàng. Nếu m = n = d thì gộp nhầm trục vẫn ra đúng shape nhưng sai số, nên hãy thử với m, n, d khác nhau.

## 3. KNN phân loại

### 3.1. Bỏ phiếu đa số

Mỗi láng giềng trong `N_k(x)` bỏ một phiếu cho nhãn của nó; lớp nhiều phiếu nhất thắng:

```
phiếu_c(x) = Σ_{i ∈ N_k(x)} [ y[i] = c ]          c = 0, …, C−1
ŷ          = argmax_c phiếu_c(x)                  (argmax: giá trị c làm phiếu lớn nhất)
```

Chất lượng phân loại ở đây đo bằng **accuracy**: tỉ lệ mẫu đoán đúng nhãn.

### 3.2. Thuật toán và ví dụ số

Với mỗi điểm truy vấn x:

1. Tính `distᵢ` tới mọi mẫu train.
2. Tìm chỉ số của k khoảng cách nhỏ nhất, đó là `N_k(x)`.
3. Đếm phiếu theo nhãn của các chỉ số đó, trả về lớp thắng.

Ở ví dụ mục 1.1, xếp sáu mẫu từ gần tới xa:

| Hạng | i | distᵢ | y[i] |
|---|---|---|---|
| 1 | 1 | 1.000 | 0 |
| 2 | 2 | 2.000 | 1 |
| 3 | 4 | 2.236 | 1 |
| 4 | 5 | 2.236 | 0 |
| 5 | 0 | 2.828 | 0 |
| 6 | 3 | 3.162 | 1 |

| k | N_k(x) | Phiếu (lớp 0, lớp 1) | ŷ |
|---|---|---|---|
| 1 | {1} | (1, 0) | 0 |
| 2 | {1, 2} | (1, 1) hoà | 0 |
| 3 | {1, 2, 4} | (1, 2) | 1 |
| 4 | {1, 2, 4, 5} | (2, 2) hoà | 0 |
| 5 | {1, 2, 4, 5, 0} | (3, 2) | 0 |
| 6 | cả sáu điểm | (3, 3) hoà | 0 |

Cùng một điểm, đổi k thì đáp án đổi.

**Lấy chỉ số của k giá trị nhỏ nhất** (docstring bài 2 gợi ý hai công cụ), minh hoạ trên một mảng khác:

```python
import numpy as np

values = np.array([7.0, 2.0, 9.0, 4.0, 2.0])
order = np.argsort(values, kind="stable")     # chỉ số theo giá trị tăng dần
print(order)                                  # [1 4 3 0 2]: hai số 2.0 giữ thứ tự gốc (1 trước 4)
print(order[:3])                              # chỉ số của 3 giá trị nhỏ nhất
part = np.argpartition(values, 2)[:3]         # cùng 3 chỉ số đó, thứ tự không được bảo đảm
print(sorted(part.tolist()))                  # [1, 3, 4]
```

`np.argpartition(values, k − 1)` không sắp trọn mảng nên nhanh hơn; cần `k − 1 < len(values)`. Với mảng hai chiều, cả hai hàm nhận đối số `axis` (module 00, mục 6): phải sắp dọc theo các mẫu train, không phải theo các điểm truy vấn.

### 3.3. Hoà phiếu và hoà khoảng cách

**Hoà phiếu**: từ hai lớp trở lên cùng nhiều phiếu nhất. Quy ước bài 2 (docstring): chọn **nhãn có giá trị nhỏ nhất**, và `np.bincount` + `argmax` làm sẵn điều này:

```python
import numpy as np

counts = np.bincount([2, 0, 2, 0])      # đếm số lần xuất hiện của 0, 1, 2
print(counts, counts.argmax())          # [2 0 2] 0: lớp 0 và 2 cùng 2 phiếu, argmax lấy vị trí đầu
```

Vị trí trong `counts` chính là nhãn. `np.bincount` chỉ nhận số nguyên không âm (nhãn float gây `TypeError`, nhãn âm gây `ValueError`); bài tập giả định đúng như vậy.

Phân loại **hai lớp**, mọi phiếu nặng như nhau, thì chọn **k lẻ** là hết hoà phiếu. Với ba lớp trở lên, k lẻ vẫn có thể hoà (k = 5 chia thành 2–2–1).

**Hoà khoảng cách**: nhiều mẫu train cách x đúng bằng nhau, và chỗ cắt "k điểm đầu" rơi vào giữa chúng. Ở bảng trên, hạng 3 và 4 cùng cách √5. Với k = 3 chỉ một điểm được vào:

```
lấy i = 4 (lớp 1):  phiếu (1, 2) → đoán 1
lấy i = 5 (lớp 0):  phiếu (2, 1) → đoán 0
```

Docstring không quy định chọn điểm nào, và k lẻ không giúp gì cho loại hoà này. Muốn kết quả xác định, một quy ước hay dùng là **ưu tiên mẫu train đứng trước** (hai bảng ở mục 3.2 dùng quy ước đó). Sắp xếp **ổn định** (stable: giá trị bằng nhau giữ thứ tự ban đầu) cho đúng hành vi này; `np.argpartition` và kiểu sắp xếp mặc định không hứa gì.

### 3.4. Số láng giềng k đổi ranh giới thế nào

**Ranh giới quyết định** là đường ngăn vùng được đoán lớp này với vùng được đoán lớp kia. Hình dưới dùng một bộ 13 điểm khác: `O`, `X` là mẫu lớp 0, lớp 1; `.`, `#` là chỗ được đoán lớp 0, lớp 1. Có một điểm lớp 1 lạc vào giữa vùng lớp 0.

```
      k = 1                         k = 5
  .............#############     .............#############
  .............#############     .............#############
  .......O....##########X###     .......O....##########X###
  .............###X#########     ............####X#########
  ....O........#############     ....O......###############
  .....##..O...#######X#####     .........O....######X#####
  ..###X##.....#############     .....X.......#############
  ..####......##############     ..............############
  ......O.....###X######X###     ......O.......#X######X###
  .............#############     ..............############
  ..O.......O...#####X######     ..O.......O....####X######
  ..............############     ...............###########
  ...............###########     ..............############
```

Với k = 1, điểm lạc tạo ra một "hòn đảo" lớp 1; với k = 5, bốn láng giềng khác bỏ phiếu át nó và đảo biến mất. Quy luật chung:

- **k nhỏ** (k = 1): ranh giới gồ ghề, variance cao, dễ overfit. Train accuracy luôn = 100% với k = 1 (trừ khi có điểm trùng toạ độ khác nhãn).
- **k lớn**: ranh giới mượt, bias cao. k = n (bỏ phiếu đều) → mọi x đều được đoán là lớp đa số của tập train.
- Giữa hai đầu có một k tốt, tìm bằng CV (mục 7). Dữ liệu có lớp hiếm cần chú ý: k càng lớn, lớp hiếm càng khó gom đủ phiếu.

### 3.5. Lớp KNNClassifier (bài 2)

Yêu cầu theo docstring và test:

- `fit(X, y)` lưu dữ liệu train. Không học gì thêm, và **không tự chuẩn hoá** bên trong lớp: một test so dự đoán với `KNeighborsClassifier` của scikit-learn trên dữ liệu thô của **iris** (bộ dữ liệu hoa, 3 lớp, có sẵn trong thư viện), đòi trùng ít nhất 98% và accuracy trên 90%.
- `fit` phải **`return self`**: test gọi nối chuỗi `KNNClassifier(k=3).fit(X, y).predict(...)`. Thiếu dòng này, `fit` trả về `None` và test báo `AttributeError`.
- `predict(X_new)` nhận mảng `(m, d)`, trả mảng `(m,)` các nhãn, kể cả khi m = 1.
- Cần `1 ≤ k ≤ n`. Bẫy: cắt "k phần tử đầu" của mảng chỉ có n < k phần tử **không báo lỗi**, bạn âm thầm dùng cả n điểm (scikit-learn thì báo `ValueError`). Bài tập không yêu cầu kiểm tra điều này.

Để lấy nhãn của nhiều láng giềng một lúc, xem lại cách lấy phần tử bằng mảng chỉ số (module 00, mục 6).

## 4. KNN hồi quy

### 4.1. Công thức

**Hồi quy**: nhãn là số thực. Cách tìm láng giềng giữ nguyên (kể cả chuyện hoà khoảng cách), chỉ đổi cách gộp:

```
ŷ(x) = (1/k) Σ_{i ∈ N_k(x)} y[i]
```

Vì sao trung bình? Chọn một số v đại diện cho k nhãn sao cho `Σ (y[i] − v)²` nhỏ nhất: đạo hàm theo v bằng 0 cho `−2 Σ (y[i] − v) = 0`, tức `Σ y[i] = k·v`, v là trung bình. Hàm này là parabol hướng lên nên đó là cực tiểu.

### 4.2. Ví dụ số

Một đặc trưng, năm mẫu train, truy vấn `x = 3.4`:

```
X[i]:    1     2     4     5     7
y[i]:    2     3     7     6     10
distᵢ:   2.4   1.4   0.6   1.6   3.6
```

Thứ tự gần dần: i = 2, 1, 3, 0, 4.

| k | Nhãn được lấy | ŷ |
|---|---|---|
| 1 | 7 | 7.000 |
| 2 | 7, 3 | 5.000 |
| 3 | 7, 3, 6 | 5.333 |
| 5 | cả năm | 5.600 (trung bình toàn bộ y) |

### 4.3. Đường dự đoán, bias–variance theo k

Dự đoán chỉ đổi khi tập `N_k(x)` đổi, nên đồ thị ŷ theo x là **hàm bậc thang**. Trên dữ liệu trên (`o` là điểm train, `-` là dự đoán):

```
k = 3
 11 |
 10 |                            o
  9 |
  8 |                   ----------------------
  7 |                o
  6 |                    o
  5 |             ------
  4 |-------------
  3 |        o
  2 |    o
  1 |
  0 |
    ++---+---+---+---+---+---+---+---+---+---+> x
     0   1   2   3   4   5   6   7   8   9   10
```

(Dự đoán 5.333 và 7.667 được vẽ ở hàng gần nhất.)

- Với k = 1, đường đi qua đúng mọi điểm train (khi không có hai mẫu cùng vị trí khác nhãn), kể cả nhiễu. k = 3 phẳng hơn; k = n là một đường nằm ngang.
- **Không ngoại suy**: mọi dự đoán nằm giữa min và max của y train. `x = 100` với k = 3 vẫn đoán `(10 + 6 + 7)/3 ≈ 7.667`, không đi theo xu hướng tăng.

Vai trò của k nhìn rõ từ công thức. Giả sử `y[i] = g(X[i]) + εᵢ`: g là hàm thật, các nhiễu εᵢ độc lập, trung bình 0, phương sai σ², các vị trí `X[i]` coi là cố định. Khi đó ŷ(x) là trung bình g trên các láng giềng cộng trung bình của k nhiễu, nên:

```
bias(x)     = (1/k) Σ_{i ∈ N_k(x)} g(X[i]) − g(x)
variance(x) = σ² / k                       (trung bình k biến độc lập cùng phương sai)
sai số bình phương kỳ vọng trên một nhãn mới tại x = σ² + bias² + σ²/k
```

(σ² đầu tiên là nhiễu của chính nhãn mới.) k tăng thì variance giảm theo `1/k`, nhưng phải lấy cả láng giềng xa hơn, nơi g khác `g(x)`, nên bias thường tăng.

Lớp `KNNRegressor` (bài 3): `fit` lưu dữ liệu và **phải `return self`**; `predict(X_new)` trả mảng `(m,)`. Ngoài test Euclid (mục 2.2), một test khác học hàm sin trên 300 điểm với k = 5 và đòi sai lệch lớn nhất dưới 0.1.

Bẫy shape: nếu y có shape `(n, 1)` thay vì `(n,)`, dự đoán thành `(m, 1)`; trừ nó với nhãn thật `(m,)` sẽ broadcast thành ma trận `(m, m)` mà không báo lỗi.

## 5. Trọng số theo khoảng cách

Với bỏ phiếu đều, láng giềng thứ k (có thể rất xa) có tiếng nói ngang láng giềng sát cạnh. **Weighted KNN** cho điểm gần nặng ký hơn, cách phổ biến là `wᵢ = 1/distᵢ`:

```
phân loại:  điểm_c = Σ_{i ∈ N_k(x)} wᵢ · [ y[i] = c ],      ŷ = argmax_c điểm_c
hồi quy:    ŷ = Σ_{i ∈ N_k(x)} wᵢ · y[i]  /  Σ_{i ∈ N_k(x)} wᵢ
```

**Phân loại** (ví dụ mục 3.2, k = 3): i = 1 (lớp 0, w = 1/1 = 1), i = 2 (lớp 1, w = 0.5), i = 4 (lớp 1, w = 1/√5 ≈ 0.447). Điểm lớp 0 là 1.000, lớp 1 là 0.947: đoán **0**, ngược với bỏ phiếu đều. Một láng giềng rất gần thắng hai láng giềng xa hơn.

**Hồi quy** (ví dụ mục 4.2, k = 3): `w = 1/0.6, 1/1.4, 1/1.6 ≈ 1.667, 0.714, 0.625` cho các nhãn 7, 3, 6:

```
ŷ = (1.667·7 + 0.714·3 + 0.625·6) / (1.667 + 0.714 + 0.625) ≈ 17.560 / 3.006 ≈ 5.842
```

So với 5.333 của trung bình đều, kết quả bị kéo về 7, nhãn của điểm gần nhất.

**Khi `distᵢ = 0`** (x trùng một mẫu train): `1/0` không xác định; NumPy cho `inf`, và `inf/inf` thành `nan`. Cách của scikit-learn: nếu có láng giềng ở khoảng cách 0 thì **chỉ** dùng các láng giềng đó, trọng số bằng nhau. Cách khác là `1/(distᵢ + δ)` với δ dương rất nhỏ; đây là xấp xỉ, kết quả phụ thuộc phần nào vào δ.

Trọng số làm giảm ảnh hưởng của k lớn và thường phá được hoà phiếu, nhưng không thay được việc chọn k. Bài tập **không** yêu cầu weighted KNN: cài bỏ phiếu đều và trung bình đều.

## 6. Chuẩn hoá đặc trưng trước khi tính khoảng cách

Khoảng cách Euclid cộng bình phương chênh lệch của mọi đặc trưng, nên đặc trưng có con số lớn sẽ lấn át: thu nhập sẽ át tuổi nếu không **scale** (đưa về cùng thang đo).

**Ví dụ.** Ba khách hàng An, Bình, Chi và một người cần dự đoán:

```
                 An            Bình          Chi           truy vấn
tuổi             25            58            27            26
thu nhập         12.0 triệu    12.1 triệu    12.9 triệu    12.1 triệu

thu nhập ghi bằng triệu:   dist = 1.005,    32,    1.281     → gần nhất: An (25 tuổi)
thu nhập ghi bằng nghìn:   dist = 100.0,    32,    800.0     → gần nhất: Bình (58 tuổi)
```

Chỉ đổi đơn vị đo mà láng giềng gần nhất đổi từ người cùng lứa sang người hơn 32 tuổi.

**Chuẩn hoá** (standardize, module 00, mục 1) sửa điều này: mỗi cột trừ trung bình rồi chia độ lệch chuẩn.

```
z[i, j] = (X[i, j] − μ̂ⱼ) / σ̂ⱼ          σ̂ⱼ chia cho n;  nếu σ̂ⱼ = 0 thì thay bằng 1
```

Tính từ ba khách (thu nhập đơn vị nghìn): tuổi μ̂ = 36.667, σ̂ = 15.107; thu nhập μ̂ = 12333.333, σ̂ = 402.768. Sau chuẩn hoá:

```
An = [−0.772, −0.828]   Bình = [1.412, −0.579]   Chi = [−0.640, 1.407]   truy vấn = [−0.706, −0.579]
dist:  An 0.257,   Bình 2.118,   Chi 1.987        → gần nhất: An, dù thu nhập ghi đơn vị nào
```

Ba quy tắc:

1. **μ̂, σ̂ chỉ tính trên tập train**, rồi dùng đúng hai bộ số đó để biến đổi cả train, validation, test và điểm mới. Tính trên toàn bộ dữ liệu là **data leakage**: thông tin của dữ liệu dùng để chấm lọt vào lúc học.
2. Trong CV, "train" là phần dùng để học **khi chấm từng fold**, không phải cả tập (mục 7.5).
3. Chuẩn hoá gần như bắt buộc khi các đặc trưng khác đơn vị. Nó không chữa được đặc trưng **vô ích**: đặc trưng nhiễu được trọng lượng ngang đặc trưng tốt.

## 7. K-fold cross-validation và cách chọn k

### 7.1. Vì sao cần

Train accuracy không dùng để chọn k được (mục 3.4). Một tập validation riêng thì được, nhưng khi dữ liệu ít, một lần chia cho điểm rất may rủi. CV xoay vòng để mẫu nào cũng được làm validation đúng một lần:

```
Chia dữ liệu thành F fold gần bằng nhau.
Với mỗi fold f: học trên F−1 fold kia, đánh giá trên fold f, được điểm s_f.
Điểm CV = s̄ = trung bình F điểm (báo thêm độ lệch chuẩn của chúng).
```

Mỗi lần "học rồi chấm" như vậy gọi là một **lượt**; có F lượt.

F = 5 hoặc 10 là phổ biến. F càng lớn, mỗi lượt học trên càng nhiều dữ liệu nhưng càng nhiều lượt phải chạy. F = n là **Leave-One-Out** (mỗi lượt chấm một mẫu).

### 7.2. Chia fold (bài 4)

Quy ước của docstring:

1. Xáo trộn các chỉ số `0 … n−1` bằng `np.random.default_rng(seed).permutation(n)` (seed: module 00, mục 1).
2. Cắt dãy đã xáo thành F phần liên tiếp bằng `np.array_split`.
3. Trả về **list F cặp** `(train_idx, val_idx)`: ở cặp thứ f, `val_idx` là phần thứ f, `train_idx` là **mọi chỉ số không thuộc phần đó**.

**Khi n không chia hết cho F.** Viết `n = F·t + r` với `0 ≤ r < F`: `np.array_split` cho r fold đầu `t + 1` mẫu, các fold còn lại t mẫu, không mẫu nào bị bỏ (`np.split` thì báo lỗi). Ví dụ n = 11, F = 3 cho kích thước 4, 4, 3; n = 23, F = 5 cho 5, 5, 5, 4, 4. Cần `2 ≤ F ≤ n`: F = 1 thì không còn gì để học, F > n thì có fold rỗng.

**Ví dụ** n = 7, F = 3, seed = 0:

```
sau khi xáo:   [2 4 3 | 6 5 | 0 1]
fold 0:  val = [2 4 3]     train = [6 5 0 1]
fold 1:  val = [6 5]       train = [2 4 3 0 1]
fold 2:  val = [0 1]       train = [2 4 3 6 5]
```

Công cụ nối nhiều mảng thành một là `np.concatenate`: `np.concatenate([np.array([8, 9]), np.array([1])])` cho `[8 9 1]`.

**Vì sao phải xáo.** iris được lưu theo thứ tự lớp (150 mẫu, mỗi lớp 50). Chia 3 fold không xáo thì mỗi fold là trọn một lớp, lớp đó vắng mặt trong train: accuracy 0 ở cả ba lượt, dù KNN phân loại iris rất tốt.

Test bài 4 kiểm: đủ F cặp, mỗi mẫu làm val đúng một lần, train là toàn bộ phần còn lại, có xáo trộn thật, cùng seed cùng kết quả, đổi seed thì cách chia đổi.

### 7.3. Tính điểm CV và model_factory (bài 5)

`cross_val_score(model_factory, X, y, k=5, seed=0)` chia fold theo mục 7.2 (ở đây `k` là F) và trả về `np.array` gồm F giá trị **accuracy**, mỗi lượt một giá trị: học trên train của lượt, dự đoán trên val, so với nhãn của **chính các mẫu val đó**.

**Ví dụ trọn vẹn** với 1-NN, một đặc trưng, cách chia ở mục 7.2:

```
i:      0  1  2  3  4  5  6
X[i]:   1  2  3  6  7  8  9
y[i]:   0  0  1  0  1  1  1
```

Mỗi ô dưới ghi: giá trị của điểm val → giá trị của láng giềng gần nhất trong train → nhãn đoán (✓ đúng, ✗ sai).

| Fold | Val (chỉ số i) | Từng điểm val | s_f |
|---|---|---|---|
| 0 | 2, 4, 3 | 3 → 2 → 0 ✗;  7 → 8 → 1 ✓;  6 → 8 → 1 ✗ | 1/3 |
| 1 | 6, 5 | 9 → 7 → 1 ✓;  8 → 7 → 1 ✓ | 1 |
| 2 | 0, 1 | 1 → 3 → 1 ✗;  2 → 3 → 1 ✗ | 0 |

```
s̄ = (1/3 + 1 + 0) / 3 = 4/9 ≈ 0.444          độ lệch chuẩn (np.std) ≈ 0.416
gộp mọi dự đoán: đúng 3/7 ≈ 0.429
```

Hai con số khác nhau vì các fold không cùng kích thước: `s̄` cho mỗi **fold** trọng số bằng nhau, còn cách gộp cho mỗi **mẫu** trọng số bằng nhau. Hàm của bài trả về từng `s_f`, người gọi tự lấy trung bình.

**Vì sao nhận `model_factory` mà không nhận một mô hình.** `model_factory` là hàm **không tham số**, mỗi lần gọi trả về một mô hình **mới** có `fit` và `predict`:

- Mỗi lượt phải bắt đầu từ trạng thái sạch. Ví dụ rừng cây của scikit-learn với `warm_start=True`: gọi `fit` lần hai mà không tăng số cây thì nó giữ nguyên các cây cũ, nên mô hình dùng ở lượt 1 vẫn là mô hình của lượt 0, đã học cả các mẫu val của lượt 1. Đó là leakage, và chỉ có một cảnh báo.
- Hàm CV không cần biết cách khởi tạo mô hình: siêu tham số nằm trong factory do người gọi viết, ví dụ `lambda: KNNClassifier(k=5)`.

Vì vậy gọi factory **một lần cho mỗi fold**. Một test dùng mô hình "gián điệp" kiểm điều này, cùng với việc không dự đoán mẫu đã dùng để học. Test còn lại chạy `KNNClassifier(k=5)` của bạn trên iris và đòi accuracy trung bình trên 0.93.

Bẫy Python khi tạo nhiều factory trong vòng lặp: `lambda` tra giá trị của biến lúc **được gọi**, không phải lúc được tạo.

```python
makers = [lambda: k for k in (1, 3, 5)]
print([make() for make in makers])             # [5, 5, 5]: cả ba đều thấy k cuối cùng
makers = [lambda k=k: k for k in (1, 3, 5)]    # k=k "đóng băng" giá trị lúc tạo
print([make() for make in makers])             # [1, 3, 5]
```

### 7.4. Chọn k

1. Tách tập **test** ra trước và không đụng tới trong lúc chọn.
2. Với mỗi k ứng viên: tính điểm CV trên phần train, dùng **cùng một cách chia fold** (cùng seed) để so cho công bằng.
3. Chọn k có `s̄` cao nhất; nếu vài k ngang nhau trong mức dao động giữa các fold, ưu tiên k lớn hơn (ranh giới mượt hơn).
4. `fit` mô hình với k đó trên toàn bộ phần train, rồi đo trên test **một lần**.

Điểm CV của k được chọn thường hơi lạc quan (đã lấy cái cao nhất trong nhiều cái), nên con số báo cáo cuối cùng là điểm test.

**Ví dụ số.** `make_moons(n_samples=200, noise=0.35, random_state=0)` của scikit-learn (hai lớp hình trăng lưỡi liềm lồng vào nhau, mỗi lớp 100 điểm); 5 fold chia như mục 7.2 với seed = 0:

| k | Train accuracy | CV trung bình | CV độ lệch chuẩn |
|---|---|---|---|
| 1 | 1.000 | 0.810 | 0.078 |
| 3 | 0.915 | 0.855 | 0.040 |
| 5 | 0.885 | 0.845 | 0.053 |
| 9 | 0.870 | 0.860 | 0.046 |
| 15 | 0.880 | 0.850 | 0.057 |
| 25 | 0.880 | 0.870 | 0.053 |
| 51 | 0.870 | 0.830 | 0.033 |
| 99 | 0.830 | 0.780 | 0.076 |
| 159 | 0.770 | 0.520 | 0.141 |

(Cột train accuracy: học và chấm trên cả 200 điểm.)

- k = 1: train 100% nhưng CV thấp hơn các k vừa: overfit.
- k từ 3 tới 25: CV trong khoảng 0.845–0.870. Chênh lệch nhỏ hơn độ lệch chuẩn giữa các fold, nên đừng tin "25 tốt hơn 9" quá mức.
- k = 99, 159: underfit. Mỗi lượt chỉ có 160 mẫu train, nên k = 159 gần như bỏ phiếu toàn tập và CV chỉ ngang đoán bừa. Cũng vì vậy k không được vượt số mẫu train của một lượt.

Độ lệch chuẩn giữa các fold chỉ là thước đo thô: tập train của các lượt chồng lên nhau nên các `s_f` không độc lập.

### 7.5. Biến thể và leakage

- **Stratified K-fold**: giữ tỉ lệ lớp trong mỗi fold gần bằng tỉ lệ chung (nên dùng cho phân loại, nhất là khi có lớp hiếm). Bài tập dùng K-fold thường, có xáo trộn.
- **Dữ liệu chuỗi thời gian**: dùng `TimeSeriesSplit` (luôn học trên quá khứ, chấm trên tương lai), không xáo trộn.
- **Mọi bước tiền xử lý học từ dữ liệu** (scaler, chọn đặc trưng) phải nằm **trong** vòng CV. Trong scikit-learn dùng **Pipeline**: chuỗi bước xử lý và mô hình đóng gói thành một mô hình, nên `fit` của nó học cả scaler trên đúng phần train của lượt đó. Pipeline có đủ `fit`/`predict`, nên factory cũng có thể trả về một Pipeline.

## 8. Curse of dimensionality

KNN cần hàng xóm thật sự gần. Khi số đặc trưng d lớn, điều đó rất khó, vì hai lý do.

**Muốn có đủ hàng xóm phải đi rất xa.** Giả sử dữ liệu rải đều trong hình lập phương cạnh 1, và ta lấy một hình lập phương con đủ chứa tỉ lệ τ của dữ liệu. Thể tích của nó là τ, nên cạnh là `τ^(1/d)`. Với τ = 1%: d = 2 cần cạnh 0.1, nhưng d = 100 cần cạnh 0.955, tức "vùng lân cận" trải gần hết miền giá trị của **mỗi** đặc trưng. Muốn giữ mật độ điểm như cũ, số mẫu phải tăng theo hàm mũ của d.

**Mọi điểm gần như cách đều.** Bình phương khoảng cách là tổng d số hạng. Nếu các đặc trưng độc lập, cùng phân phối, và điểm truy vấn q cũng lấy từ cùng phân phối đó (hoặc ít nhất các toạ độ của q đồng nhất giữa các chiều, để mọi số hạng như nhau; mỗi số hạng có trung bình dương và phương sai hữu hạn), thì trung bình của tổng tăng theo d còn độ lệch chuẩn chỉ tăng theo √d: dao động **tương đối** giảm theo `1/√d`, và với n cố định, điểm gần nhất tiến sát điểm xa nhất (theo tỉ lệ). Thí nghiệm: 1000 điểm train và một truy vấn rải đều ngẫu nhiên trong `[0, 1]^d` (`np.random.default_rng(0)`):

| d | Khoảng cách gần nhất | Xa nhất | Gần nhất / xa nhất |
|---|---|---|---|
| 1 | 0.000 | 0.986 | 0.000 |
| 2 | 0.010 | 1.334 | 0.007 |
| 10 | 0.393 | 1.756 | 0.224 |
| 100 | 3.394 | 4.775 | 0.711 |
| 1000 | 12.289 | 13.753 | 0.894 |

Ở d = 1000, láng giềng "gần nhất" đã cách bằng 89% điểm xa nhất: khác biệt giữa gần và xa còn rất ít.

Dữ liệu thật thường có đặc trưng tương quan và nằm gần một cấu trúc ít chiều hơn d, nên đỡ hơn. "KNN ổn khi d dưới khoảng 20" chỉ là mốc kinh nghiệm thô. Cách đối phó: bỏ đặc trưng vô ích, giảm chiều (PCA, module 09; không bảo đảm giữ thông tin liên quan tới nhãn), hoặc dùng embedding tốt.

## 9. Độ phức tạp và tăng tốc

Với cách vét cạn (so với mọi điểm train, cách của bài tập):

| Bước | Chi phí |
|---|---|
| `fit` | O(1) thời gian nếu chỉ giữ tham chiếu, O(n·d) nếu chép dữ liệu |
| Khoảng cách cho một truy vấn | O(n·d) |
| Chọn k điểm gần nhất | O(n log n) nếu sắp xếp trọn, O(n) nếu partition |
| Bộ nhớ mô hình | O(n·d): phải giữ cả tập train |

Ma trận `(m, n)` rất lớn (10⁹ số float64 là khoảng 8 GB) thì chia truy vấn thành từng lô.

Tăng tốc:

- **KD-Tree, Ball-Tree**: cây xây lúc `fit`, cho phép bỏ qua cả vùng điểm ở xa. Hiệu quả khi d nhỏ.
- **Approximate Nearest Neighbors (ANN)**, tìm láng giềng **xấp xỉ** (FAISS, HNSW): đổi một chút độ chính xác lấy tốc độ, cho d lớn và rất nhiều điểm; nền của **vector database**.

## 10. Khi nào dùng và không dùng

**Nên dùng khi:** dữ liệu vừa và nhỏ, ít chiều; ranh giới phức tạp; cần một mô hình mốc (baseline) nhanh để so sánh; cần giải thích kiểu "vì 5 trường hợp giống nhất đã như vậy".

**Không nên dùng khi:** cần dự đoán rất nhanh trên tập train lớn; bộ nhớ hạn chế; nhiều đặc trưng, nhất là đặc trưng nhiễu; cần ngoại suy; cần biết đặc trưng nào quan trọng (KNN không cho hệ số nào).

## 11. Lỗi hay gặp

| Lỗi | Hậu quả | Cách tránh |
|---|---|---|
| Quên chuẩn hoá | đặc trưng thang lớn quyết định tất cả | mục 6 |
| Chuẩn hoá trên toàn bộ dữ liệu rồi mới CV | leakage | Pipeline (mục 7.5) |
| Chọn k bằng train accuracy hoặc bằng test | chọn k = 1; điểm test mất ý nghĩa | CV trên train, test một lần |
| Lấy căn trước khi kẹp | `nan`, điểm gần nhất bị đẩy xuống cuối | mục 2.3 |
| Quên `return self` trong `fit` | `AttributeError` khi gọi nối chuỗi | mục 3.5 |
| Chia fold không xáo | fold toàn một lớp | mục 7.2 |

## 12. scikit-learn

`KNeighborsClassifier(n_neighbors=5, weights="uniform", p=2)` là KNN phân loại (p = 2 là Euclid); `weights="distance"` bật trọng số của mục 5; `KNeighborsRegressor` cho hồi quy. Đoạn dưới chạy được nguyên văn trên bộ **wine** có sẵn trong thư viện (178 mẫu, 13 đặc trưng rất khác thang đo, 3 loại rượu).

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

raw = KNeighborsClassifier(n_neighbors=5)
pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
print("không chuẩn hoá:", round(cross_val_score(raw, X_train, y_train, cv=folds).mean(), 3))   # 0.742
print("có chuẩn hoá:   ", round(cross_val_score(pipe, X_train, y_train, cv=folds).mean(), 3))  # 0.951

grid = GridSearchCV(pipe, {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 15]}, cv=folds)
grid.fit(X_train, y_train)                       # chỉ dùng phần train để chọn k
print(grid.best_params_, round(grid.best_score_, 3))      # k = 5, CV 0.951
print("test:", round(grid.score(X_test, y_test), 3))      # 0.963, đo một lần
```

Giải thích:

- `cross_val_score` **của scikit-learn** trùng tên nhưng khác chữ ký với bài 5: nó nhận thẳng một mô hình và tự tạo bản sao chưa học cho từng fold.
- Cú pháp `kneighborsclassifier__n_neighbors`: `make_pipeline` đặt tên mỗi bước bằng tên lớp viết thường; **hai dấu gạch dưới** `__` ngăn tên bước với tên siêu tham số. Xem mọi tên hợp lệ bằng `pipe.get_params().keys()`.
- `GridSearchCV` mặc định học lại mô hình tốt nhất trên toàn bộ `X_train`; `grid.score` dùng mô hình đó.
- Sáu giá trị k cho điểm CV từ 0.919 tới 0.951, chênh nhau cỡ vài mẫu trong 124: đừng coi k = 5 là đáp án đúng duy nhất.

---

## Câu hỏi ôn tập

1. Vì sao train accuracy của 1-NN luôn 100%? Điều này có ý nghĩa gì?
2. Dữ liệu có 2 đặc trưng: tuổi (18–70) và lương (5–200 triệu). Điều gì xảy ra nếu không chuẩn hoá?
3. KNN có phù hợp với 1 triệu mẫu, 1000 chiều, cần dự đoán thời gian thực không?
4. Vì sao fit StandardScaler trên toàn bộ dữ liệu trước khi cross-validation là sai?

<details><summary>Đáp án</summary>

1. Mỗi điểm train có láng giềng gần nhất là chính nó (khoảng cách 0), nên train accuracy = 100% (trừ khi có điểm trùng toạ độ khác nhãn: lúc đó hai điểm cùng khoảng cách 0 và có thể chọn nhầm nhãn). Train accuracy vô nghĩa với KNN — phải dùng validation/CV.
2. Khoảng cách gần như chỉ phụ thuộc lương; tuổi bị bỏ qua.
3. Không phù hợp nguyên bản: predict O(n·d) quá chậm, d lớn gây curse of dimensionality. Cần giảm chiều + ANN index, hoặc chọn mô hình khác.
4. Mean/std chứa thông tin của fold validation → điểm CV lạc quan. Đưa scaler vào Pipeline để nó được fit lại trên từng fold train.
</details>

(Chú thích cho đáp án 4: "lạc quan" là xu hướng; riêng với scaler mức lệch thường nhỏ, còn với bước dùng cả nhãn như chọn đặc trưng thì có thể rất lớn.)

## Bài tính tay

Train: A(1,1) lớp 0, B(2,1) lớp 0, C(4,3) lớp 1, D(5,4) lớp 1, E(3,2) lớp 1. Điểm mới x = (2, 2).

**B1.** Tính khoảng cách Euclid từ x tới mọi điểm. Dự đoán với k = 1 và k = 3.

<details><summary>Đáp án</summary>

d(A) = √2 ≈ 1.414, d(B) = 1, d(C) = √5 ≈ 2.236, d(D) = √13 ≈ 3.606, d(E) = 1.
k = 1: hoà khoảng cách giữa B (0) và E (1) — kết quả phụ thuộc thứ tự dữ liệu / thuật toán tìm kiếm, không được đảm bảo (sklearn không cam kết chọn điểm nào).
k = 3: B, E, A → lớp 0, 1, 0 → dự đoán lớp 0.
</details>

(Chú thích: ở đáp án này `d(A)` là khoảng cách từ x tới A, không phải số đặc trưng d. Theo quy ước ưu tiên mẫu đứng trước ở mục 3.3 thì k = 1 chọn B.)

**B2.** KNN hồi quy, một đặc trưng. Train: X = [0, 2, 3, 7], y = [1, 5, 6, 10]; truy vấn x = 4. Tính ŷ với k = 3, một lần lấy trung bình đều và một lần dùng trọng số 1/dist.

**B3.** n = 10, F = 4. Các fold validation lần lượt có bao nhiêu mẫu? Nếu accuracy của bốn fold là 1, 2/3, 1/2, 1 thì điểm CV là bao nhiêu, và tỉ lệ đúng gộp trên 10 mẫu là bao nhiêu?

<details><summary>Đáp án B2–B3</summary>

**B2.** Khoảng cách: 4, 2, 1, 3. Ba láng giềng: X = 3 (y = 6), X = 2 (y = 5), X = 7 (y = 10). Đều: (6 + 5 + 10)/3 = 7. Có trọng số: w = 1, 1/2, 1/3; ŷ = (6 + 2.5 + 10/3) / (1 + 1/2 + 1/3) = 71/11 ≈ 6.455.

**B3.** 10 = 4·2 + 2 nên kích thước là 3, 3, 2, 2. Điểm CV = (1 + 2/3 + 1/2 + 1)/4 = 19/24 ≈ 0.792. Số mẫu đúng: 3 + 2 + 1 + 2 = 8, tỉ lệ gộp 0.8.
</details>

## Bài tập lập trình (`exercises.py`)

| Bài | Hàm/Lớp | Ý chính | Đọc mục |
|---|---|---|---|
| 1 | `euclidean_distances(A, B)` | vectorize, `(m, n)`, kẹp ≥ 0 rồi mới lấy căn | 2.1, 2.3 (và module 00, mục 2, 6) |
| 2 | `KNNClassifier` | bỏ phiếu đa số, hoà → nhãn nhỏ nhất, `fit` trả về `self` | 2.3, 3.1, 3.2, 3.3, 3.5 |
| 3 | `KNNRegressor` | trung bình nhãn k láng giềng, `fit` trả về `self` | 2.3, 3.2, 3.3, 4.1, 4.2, 4.3 |
| 4 | `k_fold_indices(n, k, seed)` | xáo, `array_split`, list cặp (train, val); `k` là số fold | 7.1, 7.2 |
| 5 | `cross_val_score(model_factory, X, y, k, seed)` | mỗi fold một mô hình mới, trả về F (tham số k) giá trị accuracy | 3.1, 7.2, 7.3 |

Chấm bài: `python run.py 03`. Làm theo thứ tự: bài 2 và 3 cần bài 1; bài 5 cần bài 4, và một test của nó dùng `KNNClassifier` (bài 2).
