# 00 — Nền tảng: NumPy, đại số tuyến tính, giải tích, xác suất

## Học xong module này bạn làm được gì

- Chia dữ liệu train/validation/test và chuẩn hoá đặc trưng mà không rò rỉ thông tin từ tập test.
- Đọc và kiểm shape các công thức ma trận của các module sau.
- Tính gradient, dùng quy tắc chuỗi, lấy đạo hàm theo ma trận bằng cách "khớp shape", hiểu vì sao hàm lồi dễ tối ưu.
- Chạy gradient descent bằng tay, chọn learning rate, kiểm đạo hàm bằng gradient số.
- Dùng kỳ vọng, phương sai, định lý Bayes, phân phối Gauss, MLE, softmax và log-sum-exp.
- Viết NumPy không vòng lặp; làm hết 7 bài trong `exercises.py`.

## Cần biết trước

- Python cơ bản; biết tạo mảng NumPy và phép toán theo phần tử (`+`, `*`, `**` trên cả mảng).
- Toán phổ thông: hàm số, đạo hàm của đa thức, lũy thừa, logarit, hệ phương trình bậc nhất hai ẩn.
- Mọi khái niệm khác được định nghĩa trong file này. Các module 01–10 trỏ về đây theo mục lớn, ví dụ "module 00, mục 3".

## Bảng ký hiệu

| Ký hiệu | Nghĩa | Shape | Trong code |
|---|---|---|---|
| `n`, `d` | số mẫu (hàng), số đặc trưng (cột); ở mục 3–4, d cũng là số chiều của biến x | số | `X.shape` |
| `i`, `j` | chỉ số mẫu; chỉ số đặc trưng hoặc chỉ số thành phần của một vector | | |
| `X` | ma trận dữ liệu, hàng i là mẫu i; `Xᵢⱼ` là ô hàng i cột j | `(n, d)` | `X[i, j]` |
| `y`, `ŷ` | nhãn, dự đoán | `(n,)` | `y`, `y_pred` |
| `x` | một vector đầu vào: một mẫu, hoặc biến của một hàm f; thành phần `x₁, …, x_d` | `(d,)` hoặc số | `x` |
| `θ` | mọi tham số của mô hình; `θ_t` là giá trị sau t bước lặp | | |
| `w`, `w₀` | vector trọng số; hệ số chặn (bias) | `(d,)`, số | `w` |
| `a`, `b`, `u` | vector bất kỳ cùng số thành phần (mục 2) | `(d,)` | |
| `‖u‖₂²` | tổng bình phương các thành phần `Σⱼ uⱼ²` | số | `np.sum(u**2)` |
| `A`, `B`, `M` | ma trận bất kỳ; ở bài 7, A có m hàng, B có n hàng | | |
| `I` | ma trận đơn vị: đường chéo bằng 1, ô khác bằng 0 | `(d, d)` | `np.eye(d)` |
| `λ`, `u` | trị riêng, vector riêng (mục 2.5). Module khác dùng λ cho regularization; ở file này λ chỉ là trị riêng | | |
| `e` | số Euler ≈ 2.71828; `exp(x) = eˣ`; `log` là logarit tự nhiên | số | `np.exp`, `np.log` |
| `ε`, `η` | bước nhỏ của gradient số; learning rate | số | `eps`, `lr` |
| `μ`, `σ`, `σ²` | trung bình, độ lệch chuẩn, phương sai; `μ̂`, `σ̂` là ước lượng từ dữ liệu | số | `mean`, `std` |
| `σ(z)` | hàm sigmoid (σ **có đối số**); σ đứng một mình là độ lệch chuẩn | số | |
| `C` | ma trận hiệp phương sai (module 08 viết là C_k; một số sách viết Σ) | `(d, d)` | |
| `K`, `k` | số lớp, chỉ số lớp `k ∈ {0, …, K−1}` (docstring bài 4 gọi số cột là k) | | `n_classes` |
| `z`, `Z`, `Y`, `P` | điểm số (logit) của một mẫu; của n mẫu; nhãn one-hot; xác suất (mỗi hàng một phân phối) | `(K,)`, `(n, K)` | `Z`, `P` |

---

## 1. Bài toán học máy là gì

### 1.1. Dữ liệu, mô hình, hàm mất mát, tối ưu

Cho dữ liệu `X` (ma trận `n × d`: n mẫu, d đặc trưng) và nhãn `y`. Ta chọn một **mô hình** `f(x; θ)` có tham số `θ`, một **hàm mất mát** `L(θ)` đo độ sai, rồi **tối ưu** `θ* = argmin L(θ)`.

`argmin L(θ)` là giá trị θ làm L nhỏ nhất (còn `min L(θ)` là chính giá trị nhỏ nhất); `argmax` tương tự cho lớn nhất. Ví dụ: nhà có d = 3 đặc trưng, nhãn là giá; mô hình tuyến tính đoán `ŷ = w₀ + w₁x₁ + w₂x₂ + w₃x₃`, `θ = (w₀, w₁, w₂, w₃)`.

Ba thành phần lặp lại ở mọi thuật toán:

| Thành phần | Ví dụ |
|---|---|
| Mô hình (hypothesis) | `ŷ = w₀ + w₁x₁ + … + w_d·x_d`, cây quyết định, mạng nơ-ron |
| Hàm mất mát | MSE, cross-entropy, hinge |
| Thuật toán tối ưu | Công thức đóng, gradient descent, tìm kiếm tham lam, EM |

MSE (trung bình bình phương sai số) ở module 01, cross-entropy ở mục 5.4. **Hồi quy**: nhãn là số thực; **phân loại**: nhãn là một trong K lớp, đo đơn giản nhất bằng **accuracy** (tỉ lệ mẫu đoán đúng lớp).

### 1.2. Train, validation, test và cách chia dữ liệu (bài 2)

- **Train / validation / test**: train để học, validation để chọn siêu tham số, test chỉ dùng một lần cuối cùng.
- **Siêu tham số** (hyperparameter): do người chọn trước khi học (k trong KNN, độ sâu cây, learning rate). **Tham số**: do mô hình học (trọng số w và hệ số chặn w₀).

Tập dùng để ra quyết định cho điểm lạc quan hơn thực tế, nên tập test không tham gia quyết định nào. Khi dữ liệu ít, dùng **cross-validation**: chia train thành K phần, lần lượt lấy mỗi phần làm validation, rồi lấy trung bình (module 03).

**Xáo trộn trước khi chia.** Dữ liệu thường được lưu theo thứ tự (theo ngày, theo lớp); cắt 20% cuối mà không xáo thì tập test có thể toàn một lớp. Cách làm: tạo một **hoán vị ngẫu nhiên** của chỉ số `0…n−1` rồi cắt hoán vị thành hai phần.

**Seed.** Bộ sinh số "ngẫu nhiên" bắt đầu từ một **seed**; cùng seed thì cùng dãy số. `rng = np.random.default_rng(seed)` tạo bộ sinh số, `rng.permutation(n)` trả về một hoán vị của `0…n−1`.

```python
import numpy as np

rng = np.random.default_rng(0)
order = rng.permutation(10)
print(order)                                   # [4 6 2 7 3 5 9 0 8 1]

names = np.array(["An", "Bình", "Chi", "Dũng", "Hà", "Khoa", "Lan", "Minh", "Nga", "Phúc"])
scores = np.array([7.5, 6.0, 8.0, 5.5, 9.0, 7.0, 6.5, 8.5, 4.0, 7.0])
first3 = order[:3]                             # [4 6 2]
print(names[first3], scores[first3])           # ['Hà' 'Lan' 'Chi'] [9.  6.5 8. ]
print(round(2.5), round(3.5), round(4.5))      # 2 4 4
```

`names[first3]` lấy nhiều phần tử bằng một mảng chỉ số (fancy indexing, mục 6.3). Tên và điểm được lấy bằng **cùng một** mảng chỉ số nên vẫn khớp nhau; bài 2 cần đúng điều này cho X và y. Test bài 2 kiểm điều đó, cùng với: không mất hay trùng mẫu, cùng seed cùng kết quả, có xáo trộn thật.

Quy ước bài 2 (docstring): số mẫu test là `int(round(n * test_size))`, chỉ số test là phần **đầu** của hoán vị, phần còn lại là train; trả về `(X_train, X_test, y_train, y_test)` như scikit-learn.

**Bẫy làm tròn.** `round` của Python làm tròn số **đúng nửa** về số **chẵn** gần nhất (dòng cuối khối trên). Với n = 10: `test_size = 0.25` cho 2.5 → 2 mẫu; `test_size = 0.35` cho 3.5 → 4 mẫu; n = 30, `test_size = 0.15` cho 4.5 → 4 mẫu. Dùng `int(n * test_size)` (cắt phần lẻ) hay `math.ceil` có thể lệch một mẫu so với quy ước.

### 1.3. Overfitting, underfitting, bias–variance

- **Overfitting**: train tốt, test tệ (mô hình học thuộc nhiễu). **Underfitting**: cả hai đều tệ.
- **Bias–variance**: lỗi kỳ vọng = bias² + variance + nhiễu không giảm được. Mô hình đơn giản → bias cao; phức tạp → variance cao.

**Nhiễu** là phần của nhãn không đoán được từ đặc trưng. Tưởng tượng lặp lại nhiều lần việc lấy một bộ dữ liệu mới rồi huấn luyện lại: **bias** là mức dự đoán **trung bình** lệch khỏi sự thật, **variance** là mức dự đoán **dao động** giữa các lần. Đẳng thức trên đúng khi đo sai số bằng **bình phương** (chấp nhận, không chứng minh); module 01 mục 7 có mô phỏng bằng số.

Cách chữa overfitting hay gặp: **thêm dữ liệu**, hoặc **data augmentation** (tạo mẫu mới bằng biến đổi không đổi nhãn, như lật ảnh); **giảm độ phức tạp** (ít đặc trưng, cây nông hơn); **regularization**, tức cộng vào hàm mất mát khoản phạt khi tham số lớn (**L2** phạt `‖w‖₂²`, **L1** phạt `‖w‖₁`, xem mục 2.1 và module 01 mục 8; **dropout** của mạng nơ-ron tắt ngẫu nhiên một phần nơ-ron khi học, module 10); **early stopping**, tức dừng gradient descent khi sai số validation bắt đầu tăng.

### 1.4. Chuẩn hoá đặc trưng và data leakage (bài 1)

Đặc trưng khác thang đo (diện tích cỡ 100, số phòng cỡ 3) làm gradient descent chậm (mục 4.2) và để đặc trưng lớn lấn át khoảng cách (module 03). **Chuẩn hoá** (standardize) đưa mỗi cột về trung bình 0, độ lệch chuẩn 1:

```
X_scaled[i, j] = (X[i, j] − μ̂ⱼ) / σ̂ⱼ          (module 01 viết gọn: z = (x − mean)/std)
μ̂ⱼ = (1/n) Σᵢ X[i, j]                          trung bình cột j
σ̂ⱼ = √( (1/n) Σᵢ (X[i, j] − μ̂ⱼ)² )             độ lệch chuẩn cột j, chia cho n
```

Trừ μ̂ⱼ làm trung bình về 0; chia σ̂ⱼ làm độ lệch chuẩn về 1 (mục 5.1). Độ lệch chuẩn ở đây **chia cho n**, như `np.std` mặc định (`ddof=0`) và `StandardScaler`; pandas mặc định chia n − 1 (mục 6.4). Test bài 1 so với `std` của NumPy với tham số mặc định.

**Data leakage**: thông tin từ tập test lọt vào lúc huấn luyện (ví dụ chuẩn hoá bằng mean của toàn bộ dữ liệu). Đây là một trong những lỗi nghiêm trọng và phổ biến nhất. Quy tắc: **tính μ̂ⱼ, σ̂ⱼ trên X_train**, dùng lại **đúng hai số đó** cho mọi tập.

**Cột hằng số.** Mọi giá trị của cột j trong train bằng nhau thì σ̂ⱼ = 0, chia ra `nan` hoặc `inf`. Quy ước bài 1: thay σ̂ⱼ = 0 bằng 1. Cột train thành toàn số 0 (đằng nào cũng không mang thông tin), cột test thành `X_test[i, j] − μ̂ⱼ`. Cách thay có điều kiện là `np.where` (mục 6.4).

**Ví dụ.** X_train có 8 hàng: cột 0 là `[2, 4, 4, 4, 5, 5, 7, 9]`, cột 1 toàn số 3.

```
Cột 0: μ̂₀ = 40/8 = 5;  độ lệch [−3, −1, −1, −1, 0, 0, 2, 4], tổng bình phương 32
       σ̂₀ = √(32/8) = 2;  sau chuẩn hoá: [−1.5, −0.5, −0.5, −0.5, 0, 0, 1, 2]
Cột 1: μ̂₁ = 3, σ̂₁ = 0 → thay bằng 1;  sau chuẩn hoá: toàn số 0
X_test = [[11, 3], [1, 4]]  →  [[(11 − 5)/2, (3 − 3)/1], [(1 − 5)/2, (4 − 3)/1]] = [[3, 0], [−2, 1]]
```

Tập test không cần có trung bình 0, độ lệch chuẩn 1. Bài 1 trả về `(X_train_scaled, X_test_scaled)`.

## 2. Đại số tuyến tính tối thiểu

### 2.1. Vector, tích vô hướng, chuẩn

- Tích vô hướng: `a·b = Σⱼ aⱼbⱼ = ‖a‖₂‖b‖₂ cos φ`, với φ là góc giữa hai vector. Trong NumPy: `a @ b`.
- Chuẩn (độ dài): `‖a‖₂ = √(Σⱼ aⱼ²)`, `‖a‖₁ = Σⱼ|aⱼ|`. Bình phương chuẩn `‖a‖₂² = Σⱼ aⱼ² = a·a`. Không ghi chỉ số thì `‖a‖` là `‖a‖₂`.

Ví dụ `a = [1, 2, 2]`, `b = [2, 0, 1]`:

```
a·b = 1·2 + 2·0 + 2·1 = 4
‖a‖₂² = 9, ‖a‖₂ = 3, ‖a‖₁ = 5;   ‖b‖₂² = 5, ‖b‖₂ = √5 ≈ 2.236;   cos φ = 4/(3·√5) ≈ 0.596
```

Tích vô hướng bằng 0 khi hai vector **vuông góc** (trực giao). Vì `|cos φ| ≤ 1` nên `|a·b| ≤ ‖a‖‖b‖` (bất đẳng thức Cauchy–Schwarz). `w·x = Σⱼ wⱼxⱼ` là tổng có trọng số của các đặc trưng.

### 2.2. Ma trận và phép nhân ma trận

Nhân ma trận `(n×d)(d×p) = (n×p)`. Luôn kiểm tra shape trước khi viết code. Hai chiều bên trong phải bằng nhau, kết quả lấy hai chiều bên ngoài. Với k là một chỉ số cột bất kỳ (từ 1 tới p), ô `(i, k)` của tích là tích vô hướng **hàng i** của ma trận trái với **cột k** của ma trận phải: `(AB)ᵢₖ = Σⱼ AᵢⱼBⱼₖ`.

```
A = [[1, 2, 0],    B = [[1, 0],      AB = [[1·1 + 2·2 + 0·0,  1·0 + 2·1 + 0·4],   = [[5,  2],
     [0, 1, 3]]         [2, 1],            [0·1 + 1·2 + 3·0,  0·0 + 1·1 + 3·4]]      [2, 13]]
                        [0, 4]]       shape: (2, 3) @ (3, 2) = (2, 2)
```

- **Không giao hoán**: nói chung `AB ≠ BA`; ở đây `BA` còn có shape `(3, 3)`.
- **Ma trận nhân vector**: `(n×d) @ (d,) = (n,)`. `Xw` cho n dự đoán cùng lúc, phần tử i là `Σⱼ Xᵢⱼwⱼ`. Cũng có thể nhìn `Xw = w₁·(cột 1) + … + w_d·(cột d)`: một **tổ hợp tuyến tính** các cột (tổng các cột, mỗi cột nhân một hằng số).
- **Ma trận đơn vị** đóng vai số 1: `IA = AI = A`.
- Trong NumPy, `@` là nhân ma trận, còn `*` là nhân **theo phần tử**. Nhầm hai phép này là lỗi rất hay gặp.

### 2.3. Chuyển vị

**Chuyển vị** `Aᵀ` đổi hàng thành cột, `(Aᵀ)ᵢⱼ = Aⱼᵢ`; trong NumPy là `A.T`.

- Chuyển vị: `(AB)ᵀ = BᵀAᵀ`. Kiểm bằng phần tử: `((AB)ᵀ)ₖᵢ = Σⱼ AᵢⱼBⱼₖ = Σⱼ (Bᵀ)ₖⱼ(Aᵀ)ⱼᵢ = (BᵀAᵀ)ₖᵢ`. Kiểm bằng shape: với `A (n×d)`, `B (d×p)`, `BᵀAᵀ` là `(p×d)(d×n) = (p×n)`, đúng shape của `(AB)ᵀ`.
- Coi vector u là một cột `(d×1)`, thì `uᵀ` là một hàng, `aᵀb = a·b` và `uᵀu = Σⱼ uⱼ² = ‖u‖₂²`.
- Ma trận **đối xứng**: `Mᵀ = M`. `XᵀX` luôn vuông `(d×d)` và đối xứng, vì `(XᵀX)ᵀ = XᵀX`; ô `(j, r)` của nó là tích vô hướng của cột j và cột r của X.

Trong NumPy, mảng `(d,)` không phân biệt hàng hay cột; cần cột thật thì dùng shape `(d, 1)` (mục 6.1).

### 2.4. Độc lập tuyến tính, hạng, khả nghịch

Các cột của X **phụ thuộc tuyến tính** khi một cột là tổ hợp tuyến tính của các cột còn lại, ví dụ cột 3 = 2 × cột 1 + cột 2. Tương đương: có `u ≠ 0` với `Xu = 0` (ở ví dụ này `u = [2, 1, −1]`). Ngược lại, các cột **độc lập tuyến tính**.

**Hạng** (rank) là số cột độc lập tối đa, cũng bằng số hàng độc lập tối đa (chấp nhận), nên không quá `min(n, d)`. X **đủ hạng cột** khi hạng bằng d. Một đặc trưng là tổ hợp của các đặc trưng khác (diện tích m² và diện tích chục m²) không thêm thông tin, làm hạng nhỏ hơn số cột; khi n < d, X chắc chắn không đủ hạng cột.

Ma trận vuông `M (d×d)` **khả nghịch** khi có `M⁻¹` với `M⁻¹M = MM⁻¹ = I`; khi đó hệ `Mw = c` có đúng một nghiệm `w = M⁻¹c`. Các điều sau tương đương (chấp nhận): M khả nghịch; chỉ có `u = 0` thoả `Mu = 0`; M có hạng d; **định thức** `det(M) ≠ 0`. Với 2×2, `det([[m₁₁, m₁₂], [m₂₁, m₂₂]]) = m₁₁m₂₂ − m₁₂m₂₁` và nghịch đảo là `(1/det)·[[m₂₂, −m₁₂], [−m₂₁, m₁₁]]`. Ma trận vuông không khả nghịch gọi là **suy biến**.

```
M = [[2, 1], [1, 3]]:   det = 6 − 1 = 5,   M⁻¹ = (1/5)·[[3, −1], [−1, 2]],   M⁻¹M = I
N = [[1, 2], [2, 4]]:   det = 4 − 4 = 0,   cột 2 = 2 × cột 1, hạng 1;   N·[2, −1] = [0, 0]
```

**XᵀX khả nghịch khi và chỉ khi X đủ hạng cột** (hệ `XᵀXw = Xᵀy` của module 01 cần điều này). Nếu `XᵀXu = 0` thì `uᵀXᵀXu = ‖Xu‖₂² = 0`, nên `Xu = 0`, và đủ hạng cột buộc `u = 0`. Ngược lại, có `u ≠ 0` với `Xu = 0` thì `XᵀXu = 0`, suy biến. Ma trận **gần suy biến** (dữ liệu đổi ít mà nghiệm đổi nhiều) được bàn ở module 01 mục 4.2.

Trong code: giải `Mw = c` bằng `np.linalg.solve(M, c)`, không dùng `np.linalg.inv(M) @ c` (tốn hơn, kém chính xác hơn).

### 2.5. Trị riêng và vector riêng

Nhân ma trận vuông M với một vector thường vừa kéo giãn vừa xoay nó. Những hướng mà M chỉ kéo giãn thoả:

```
M u = λ u,     u ≠ 0
```

u là **vector riêng**, λ là **trị riêng**: M nhân vector u với số λ, tức co giãn độ dài |λ| lần, đảo chiều nếu λ < 0, và biến u thành vector 0 nếu λ = 0. Vector riêng chỉ xác định tới một hằng số nhân (u, 2u, −u đều được); thường chọn `‖u‖₂ = 1`.

**Ví dụ.** `M = [[2, 1], [1, 2]]`. `Mu = λu` nghĩa là `(M − λI)u = 0` với `u ≠ 0`, tức `M − λI` suy biến, tức `det(M − λI) = 0`:

```
(2 − λ)² − 1 = 0   ⇒   λ = 3 hoặc λ = 1
λ = 3:  [[−1, 1], [1, −1]] u = 0  ⇒  u = [1, 1]/√2;     kiểm: M·[1, 1] = [3, 3]
λ = 1:  [[1, 1], [1, 1]] u = 0    ⇒  u = [1, −1]/√2;    kiểm: M·[1, −1] = [1, −1]
```

Ma trận hiệp phương sai đối xứng → có trị riêng thực và vector riêng trực giao (nền của PCA). PCA (module 09) lấy vector riêng của trị riêng lớn nhất của ma trận hiệp phương sai (mục 5.1) làm hướng dữ liệu trải rộng nhất.

Ma trận đối xứng M **nửa xác định dương** khi `uᵀMu ≥ 0` với mọi u, **xác định dương** khi `uᵀMu > 0` với mọi `u ≠ 0`; tương đương mọi trị riêng ≥ 0 (tương ứng > 0). Định thức bằng tích các trị riêng (chấp nhận), nên xác định dương thì det > 0, khả nghịch. `XᵀX` nửa xác định dương vì `uᵀXᵀXu = ‖Xu‖₂² ≥ 0`, và xác định dương khi X đủ hạng cột; mục 3.5 dùng điều này.

```python
import numpy as np

A = np.array([[1, 2, 0], [0, 1, 3]])
B = np.array([[1, 0], [2, 1], [0, 4]])
print(A @ B, np.array_equal((A @ B).T, B.T @ A.T))     # [[ 5  2] [ 2 13]] True
print(np.linalg.matrix_rank(np.array([[1.0, 2.0], [2.0, 4.0]])))   # 1
vals, vecs = np.linalg.eigh(np.array([[2.0, 1.0], [1.0, 2.0]]))
print(vals, vecs[:, 1])                                # [1. 3.], ± [0.707 0.707]
```

Bẫy của `np.linalg.eigh` (dành cho ma trận đối xứng): trị riêng theo thứ tự **tăng dần**, vector riêng là các **cột** của `vecs`, và dấu tuỳ thư viện (module 09 có quy ước dấu riêng).

### 2.6. Khoảng cách Euclid và ma trận khoảng cách (bài 7)

Khoảng cách Euclid giữa hai vector là `‖a − b‖₂`. KNN (module 03), K-Means (module 08), kernel RBF (module 07) cần khoảng cách giữa **mọi cặp** điểm, thường chỉ cần **bình phương** (bỏ được phép căn).

- Khoảng cách Euclid bình phương vectorize: `‖a − b‖² = ‖a‖² + ‖b‖² − 2a·b`.

Dẫn bằng khai triển như `(p − q)² = p² + q² − 2pq`:

```
‖a − b‖² = (a − b)·(a − b) = a·a − a·b − b·a + b·b = ‖a‖² + ‖b‖² − 2 a·b
```

Kiểm với `a = [1, 2, 2]`, `b = [2, 0, 1]`: tính thẳng `1 + 4 + 1 = 6`; theo đẳng thức `9 + 5 − 2·4 = 6`.

**Ý tưởng vector hoá.** Bài 7 có A `(m, d)` và B `(n, d)`, cần D `(m, n)` với `D[i, k] = ‖A[i] − B[k]‖²` (`A[i]` là hàng i của A). Viết đẳng thức cho một ô:

```
D[i, k] = ‖A[i]‖²  +  ‖B[k]‖²  −  2·A[i]·B[k]
          chỉ theo i   chỉ theo k   theo cả hai
```

- Số hạng đầu là m số (bình phương chuẩn từng hàng của A); đặt thành **cột** `(m, 1)` thì nó lặp lại dọc n cột.
- Số hạng thứ hai là n số; đặt thành **hàng** `(1, n)`.
- Số hạng thứ ba là ma trận tích vô hướng: theo mục 2.2, ô `(i, k)` của `ABᵀ` là tích vô hướng hàng i của A với hàng k của B, shape `(m, d) @ (d, n) = (m, n)`.

`(m, 1) + (1, n)` cho `(m, n)` nhờ broadcasting (mục 6.2); phần nặng nhất chỉ là một phép nhân ma trận. Cách "thẳng" là tạo mảng hiệu `(m, n, d)`: chính xác hơn nhưng tốn bộ nhớ gấp d lần; test bài 7 dùng nó trên dữ liệu nhỏ để có đáp án chuẩn.

**Bẫy: số âm rất nhỏ.** Kiểu `float64` giữ khoảng 16 chữ số có nghĩa. Khi a, b rất gần nhau, `‖a‖² + ‖b‖²` và `2a·b` là hai số gần bằng nhau; trừ nhau mất gần hết chữ số đúng, kết quả có thể **âm**:

```python
import numpy as np

a = np.array([10.1, 2.0])
b = np.array([10.100000001, 2.0])
direct = np.sum((a - b) ** 2)                     # tính thẳng: ≈ 1e-18, đúng
via_identity = a @ a + b @ b - 2 * (a @ b)        # theo đẳng thức
print(direct, via_identity)                       # 1.0000001654807488e-18 -2.842170943040401e-14
print(np.sqrt(via_identity))                      # nan (kèm RuntimeWarning): căn của số âm
```

Khoảng cách bình phương không bao giờ âm, nên docstring bài 7 yêu cầu **kẹp** kết quả về ≥ 0: mọi ô âm thay bằng 0. `np.maximum(mảng, 0.0)` giữ số lớn hơn giữa từng phần tử và 0. Việc này quan trọng nhất khi bước sau lấy căn (module 03).

## 3. Giải tích tối thiểu

### 3.1. Đạo hàm một biến

**Đạo hàm** đo tốc độ thay đổi của f: `f′(x) = lim_{h→0} (f(x + h) − f(x))/h`, là độ dốc tiếp tuyến tại x. Gần x, `f(x + h) ≈ f(x) + f′(x)·h` (xấp xỉ bậc nhất); gradient descent dựa trên xấp xỉ này.

| f(x) | f′(x) |
|---|---|
| c (hằng số) | 0 |
| xʳ (r là số thực) | r·xʳ⁻¹ |
| eˣ | eˣ |
| log x (x > 0) | 1/x |
| g(x) + q(x) | g′(x) + q′(x) |
| g(x)·q(x) | g′(x)q(x) + g(x)q′(x) |
| g(x)/q(x) (q(x) ≠ 0) | (g′(x)q(x) − g(x)q′(x)) / q(x)² |

Tại cực trị bên trong miền của hàm khả vi, `f′(x) = 0` (điều ngược lại không đúng: `x³` tại 0). Thêm `f″(x) > 0` (đạo hàm bậc hai, độ cong) thì x là cực tiểu địa phương.

### 3.2. Đạo hàm riêng và gradient

Với hàm nhiều biến, **đạo hàm riêng** `∂f/∂xⱼ` là đạo hàm theo xⱼ, coi các biến khác là hằng số. **Gradient** gom chúng lại, cùng shape với x:

- Đạo hàm riêng, gradient `∇f = [∂f/∂x₁, …, ∂f/∂x_d]` — hướng tăng nhanh nhất của f.

Ví dụ `f(x₁, x₂) = x₁²x₂ + 3x₂` tại `(2, 1)`: `∂f/∂x₁ = 2x₁x₂ = 4`, `∂f/∂x₂ = x₁² + 3 = 7`, nên `∇f(2, 1) = [4, 7]`.

**Vì sao là hướng tăng nhanh nhất.** Đi một bước nhỏ h theo hướng u (`‖u‖ = 1`), f đổi xấp xỉ `h·(∇f·u) = h·‖∇f‖·cos φ` (mục 2.1). Khi `∇f ≠ 0`, đại lượng này lớn nhất khi u cùng hướng ∇f, nhỏ nhất (âm nhất) khi u ngược hướng: đi theo `−∇f` thì f giảm nhanh nhất. Tại cực trị bên trong miền của hàm khả vi, `∇f = 0`.

### 3.3. Quy tắc chuỗi

- Quy tắc chuỗi: `d/dx f(g(x)) = f'(g(x))·g'(x)` — đây là toàn bộ backpropagation.

Ví dụ: `d/dx (3x + 1)² = 2(3x + 1)·3`.

**Sigmoid** `σ(z) = 1/(1 + e^{−z})` biến số thực bất kỳ thành số trong (0, 1), dùng cho xác suất ở module 02, 10; `σ(0) = 0.5`. Đạo hàm (hàm ngoài `t⁻¹`, hàm trong `1 + e^{−z}`):

```
σ′(z) = −(1 + e^{−z})⁻² · (−e^{−z}) = [1/(1 + e^{−z})] · [e^{−z}/(1 + e^{−z})] = σ(z)·(1 − σ(z))
```

Ví dụ `σ(2) ≈ 0.881`, `σ′(2) ≈ 0.881 × 0.119 ≈ 0.105`; `σ′(0) = 0.25` là giá trị lớn nhất.

**Nhiều biến.** Nếu f phụ thuộc x qua một số trung gian `s = g(x)` thì `∇f = f′(s)·∇g(x)`. Ví dụ `f(w) = (wᵀx − y)²`: đặt `s = wᵀx − y`, `f = s²`, `∇_w s = x` (mục 3.4), nên `∇_w f = 2(wᵀx − y)·x`. **Backpropagation** (module 10) áp dụng quy tắc chuỗi lặp lại qua nhiều tầng.

### 3.4. Đạo hàm theo vector và ma trận

**Quy tắc vàng: gradient có cùng shape với biến.** Đạo hàm của loss (một số) theo w `(d,)` là vector `(d,)`, theo một ma trận trọng số W `(d, K)` (như ở (c) bên dưới) là ma trận `(d, K)`. Kiểm shape là cách nhanh nhất phát hiện công thức sai.

Gradient hay gặp:

- `∇_w (wᵀx) = x`
- `∇_w ‖Xw − y‖² = 2Xᵀ(Xw − y)`
- `σ'(z) = σ(z)(1 − σ(z))` với sigmoid `σ(z) = 1/(1+e^{−z})`

**(a) Hàm tuyến tính.** `wᵀx = Σⱼ wⱼxⱼ`, đạo hàm theo wⱼ là xⱼ, gom lại được x.

**(b) Dạng toàn phương.** `wᵀMw = Σⱼ Σᵣ wⱼMⱼᵣwᵣ`. Đạo hàm theo w_q: số hạng có `j = q` cho `(Mw)_q`, số hạng có `r = q` cho `(Mᵀw)_q`. Vậy `∇_w(wᵀMw) = (M + Mᵀ)w`, bằng `2Mw` khi M đối xứng (d = 1: đạo hàm của `M·w²` là `2Mw`).

**(c) Tích ma trận: quy tắc "khớp shape".** Cho `Z = XW` với X `(n×d)`, W `(d×K)`, và loss L (một số) phụ thuộc Z. Biết `G = ∂L/∂Z` (shape `(n×K)`, ô `(i, k)` là `∂L/∂Zᵢₖ`), thì:

```
∂L/∂W = Xᵀ G          (d, n) @ (n, K) = (d, K)   ✓ cùng shape với W
∂L/∂X = G Wᵀ          (n, K) @ (K, d) = (n, d)   ✓ cùng shape với X
```

Dẫn ra: `Zᵢₖ = Σᵣ XᵢᵣWᵣₖ` (r là chỉ số chạy trong tổng), nên một ô cố định Wⱼₖ có mặt trong mọi ô Zᵢₖ của cột k, ứng với số hạng r = j, với hệ số Xᵢⱼ. Cộng đóng góp của các ô đó theo quy tắc chuỗi:

```
∂L/∂Wⱼₖ = Σᵢ (∂L/∂Zᵢₖ)·(∂Zᵢₖ/∂Wⱼₖ) = Σᵢ Gᵢₖ Xᵢⱼ = (XᵀG)ⱼₖ
```

Mẹo nhớ: chỉ một cách ghép X (hoặc Xᵀ) với G cho ra shape của W.

**(d) Bình phương tối thiểu.** Áp dụng (c) với K = 1: `z = Xw`, `L = Σᵢ (zᵢ − yᵢ)²`, `G = 2(z − y)`, nên `∇_w L = XᵀG = 2Xᵀ(Xw − y)`, shape `(d,)`. Cách dẫn bằng khai triển có ở module 01 mục 4.

Khối dưới kiểm (c) bằng số: với `L = ½ Σ (Z − Y)²` (Y là ma trận đích cố định) thì `G = Z − Y`; nhích một ô của W lên và xuống một chút (gradient số, mục 3.6) rồi so với ô tương ứng của `XᵀG`.

```python
import numpy as np

rng = np.random.default_rng(1)
Xs, W, Y = rng.normal(size=(5, 3)), rng.normal(size=(3, 2)), rng.normal(size=(5, 2))

def loss(Wm):
    return 0.5 * np.sum((Xs @ Wm - Y) ** 2)

grad_W = Xs.T @ (Xs @ W - Y)            # công thức (c), shape (3, 2)
h = 1e-6
bump = np.zeros_like(W)
bump[2, 1] = h                          # chỉ nhích ô (2, 1)
approx = (loss(W + bump) - loss(W - bump)) / (2 * h)
print(grad_W.shape, abs(approx - grad_W[2, 1]) < 1e-6)   # (3, 2) True
```

### 3.5. Tính lồi

f **lồi** khi đoạn thẳng nối hai điểm bất kỳ trên đồ thị nằm trên hoặc trùng đồ thị (hình cái bát):

```
f(t·x + (1 − t)·x′) ≤ t·f(x) + (1 − t)·f(x′)      với mọi x, x′ và mọi t ∈ [0, 1]
```

Bất đẳng thức ngặt (`<`) với mọi `x ≠ x′`, `t ∈ (0, 1)` thì f **lồi ngặt**. Cách kiểm (chấp nhận): hàm một biến có đạo hàm bậc hai lồi khi và chỉ khi `f″ ≥ 0` khắp nơi (`x²`, `eˣ`, `−log x`); hàm nhiều biến lồi khi và chỉ khi ma trận đạo hàm riêng bậc hai (ô `(j, r)` là `∂²f/∂xⱼ∂xᵣ`) nửa xác định dương tại mọi điểm. Tổng các hàm lồi và hàm lồi nhân số dương vẫn lồi; `|x|` lồi dù không có đạo hàm tại 0.

**Vì sao quan trọng.** Với hàm lồi khả vi, **mọi điểm có gradient bằng 0 là cực tiểu toàn cục**; hàm lồi ngặt có nhiều nhất một cực tiểu. `L(w) = ‖Xw − y‖²` có ma trận đạo hàm bậc hai `2XᵀX`, nửa xác định dương (mục 2.5), nên L lồi; X đủ hạng cột thì lồi ngặt, nghiệm duy nhất, còn không thì đáy bát phẳng, vô số nghiệm (module 01 mục 4.2).

**Hàm không lồi.** Loss của mạng nơ-ron (module 10) và K-Means (module 08) không lồi: nhiều cực tiểu địa phương, kết quả phụ thuộc điểm khởi tạo. Ví dụ `f(x) = x⁴ − 2x²`: `f′(x) = 4x³ − 4x = 0` tại x = −1, 0, 1; hai đáy `*` tại x = ±1 (f = −1), còn x = 0 (`o`, f = 0) là đỉnh dù gradient cũng bằng 0:

```
  1.5 |.                                                               .
      |
  1.0 | .                                                             .
      |
  0.5 |  .                                                           .
      |   .                                                         .
  0.0 |    .                      .....o.....                      .
      |     .                 ....           ....                 .
 -0.5 |      .             ...                   ...             .
      |       ..       ....                         ....       ..
 -1.0 |         ...*...                                 ...*...
      +--+---------+---------+---------+---------+---------+---------+----> x
        -1.5       -1       -0.5       0        0.5        1        1.5
```

Với η đủ nhỏ và điểm đầu không quá xa đáy, gradient descent bắt đầu từ x > 0 xuống đáy x = 1, từ x < 0 xuống đáy x = −1. Thiếu điều kiện đó thì không chắc: bắt đầu từ x = 2 với η = 0.1 thì `f′(2) = 24`, bước đầu đưa x tới `2 − 2.4 = −0.4`, rồi về đáy x = −1; bắt đầu từ x = 10 với η = 0.01 thì phân kỳ.

### 3.6. Gradient số: kiểm đạo hàm bằng sai phân (bài 5)

Gradient tính tay (module 02, 10) rất dễ sai một dấu hay một hệ số. **Gradient số** xấp xỉ đạo hàm chỉ bằng cách gọi f, dùng để kiểm. Một biến, **sai phân trung tâm**:

```
f′(x) ≈ (f(x + ε) − f(x − ε)) / (2ε)
```

Chia cho **cả** `2ε`: trong code là `/ (2 * eps)`; viết `/ 2 * eps` thì Python hiểu là `(… / 2) * eps`, sai hoàn toàn.

Nhiều biến: để lấy `∂f/∂xⱼ`, chỉ nhích thành phần j. Dùng **vector cơ sở** `eⱼ` (cùng shape với x, toàn 0, riêng thành phần j bằng 1; d = 3 thì `e₂ = [0, 1, 0]`), khi đó `x + εeⱼ` là x với thành phần j cộng thêm ε:

- **Gradient số** (kiểm tra đạo hàm): `∂f/∂xⱼ ≈ (f(x + εeⱼ) − f(x − εeⱼ)) / (2ε)`, với ε ≈ 1e-5. Sai số O(ε²).

Làm cho j = 1, …, d được vector `(d,)` cùng shape với x, tốn 2d lần gọi f. Với `f = x₁²x₂ + 3x₂` tại `(2, 1)` (mục 3.2), ε = 10⁻⁵ cho ≈ `[4.00000000003, 7.0000000000014]`, khớp `[4, 7]`.

**Sai số O(ε²).** Sai phân tiến `(f(x + ε) − f(x))/ε` có sai số tỉ lệ với ε, viết O(ε); sai phân trung tâm có sai số tỉ lệ với ε² vì phần sai bậc nhất hai phía triệt tiêu (chấp nhận, dẫn bằng khai triển Taylor). Ví dụ `f = x³` tại 1 (đạo hàm đúng 3), ε = 0.1: tiến `(1.331 − 1)/0.1 = 3.31` (sai 0.31); trung tâm `(1.331 − 0.729)/0.2 = 3.01` (sai 0.01).

**Không chọn ε quá nhỏ.** `f(x + ε)` và `f(x − ε)` gần bằng nhau, trừ nhau mất chữ số đúng (như mục 2.6), rồi chia cho số rất nhỏ. Sai số với `f = sin` tại x = 1:

| ε | sai số sai phân tiến | sai số sai phân trung tâm |
|---|---|---|
| 1e-01 | 4.3e-02 | 9.0e-04 |
| 1e-03 | 4.2e-04 | 9.0e-08 |
| 1e-05 | 4.2e-06 | 1.1e-11 |
| 1e-08 | 1.4e-08 | 3.0e-09 |
| 1e-11 | 1.2e-06 | 1.2e-06 |

ε quanh 10⁻⁵ là điểm cân bằng tốt cho sai phân trung tâm (mặc định của bài 5).

**Hai bẫy khi cài.** Thứ nhất, gán số thực vào phần tử của mảng **số nguyên** bị cắt: `arr = np.array([1, 2]); arr[0] = 1.00001` cho `arr[0] == 1`, mọi phép nhích kiểu đó mất tác dụng; làm trên bản sao kiểu `float`. Thứ hai, nhích trực tiếp trên x người gọi truyền vào mà quên trả lại thì x của họ bị đổi (mục 6.6).

## 4. Gradient Descent

### 4.1. Ý tưởng và công thức cập nhật

Khi không giải được `∇L = 0` bằng công thức, ta đi từng bước nhỏ theo `−∇L`, hướng L giảm nhanh nhất (mục 3.2):

```
khởi tạo θ
lặp:
    θ ← θ − η · ∇L(θ)
```

Với chỉ số bước: `θ_{t+1} = θ_t − η·∇L(θ_t)`; `η > 0` là **learning rate**. Theo xấp xỉ bậc nhất, `L(θ − η∇L) ≈ L(θ) − η‖∇L‖²`: khi `∇L ≠ 0` và η **đủ nhỏ**, L giảm; η lớn thì xấp xỉ sai và L có thể tăng. GD đứng yên ở điểm có `∇L = 0`, là cực tiểu toàn cục nếu L lồi (mục 3.5), còn không thì có thể chỉ là cực tiểu địa phương.

Ví dụ: `L(θ) = θ²`, `L′(θ) = 2θ`, `θ₀ = 1`, `η = 0.25`: `θ₁ = 1 − 0.25·2 = 0.5`, `θ₂ = 0.5 − 0.25·1 = 0.25`; mỗi bước nhân θ với `1 − 2η = 0.5`.

### 4.2. Learning rate và vì sao cần chuẩn hoá

- `η` (learning rate) quá lớn → phân kỳ; quá nhỏ → chậm.

Module 01 mục 5.2 minh hoạ điều này với một biến. Ở đây xét hai biến có **độ cong khác nhau**, mô phỏng hai đặc trưng khác thang đo:

```
f(x) = x₁² + 10·x₂²,     ∇f = [2x₁, 20x₂],     cực tiểu tại (0, 0)
Một bước GD:   x₁ ← (1 − 2η)·x₁,     x₂ ← (1 − 20η)·x₂
```

Mỗi thành phần hội tụ khi hệ số nhân có trị tuyệt đối nhỏ hơn 1, nên cần `0 < η < 0.1`. Hướng **cong nhất** (x₂) giới hạn η, hướng **phẳng nhất** (x₁) quyết định tốc độ. Từ `x₀ = (1, 1)`, f(x₀) = 11:

| η | hệ số của x₁ (1 − 2η) | hệ số của x₂ (1 − 20η) | f sau 10 bước | số bước tới f < 10⁻⁶ |
|---|---|---|---|---|
| 0.01 | 0.98 | 0.8 | 0.7829 | 342 |
| 0.05 | 0.9 | 0 | 0.1216 | 66 |
| 0.09 | 0.82 | -0.8 | 0.1342 | 38 |
| 0.11 | 0.78 | -1.2 | 383.4 | phân kỳ |

η = 0.09 làm x₂ đổi dấu mỗi bước (**zíc-zắc** hai bên thung lũng) nhưng ít bước nhất; η = 0.11 phân kỳ.

Nếu hai hướng có **cùng** độ cong, `f = x₁² + x₂²`, thì η = 0.5 tới đáy sau đúng một bước. Tỉ số độ cong lớn nhất trên nhỏ nhất (ở trên là 10, chính là số điều kiện của ma trận đạo hàm bậc hai) càng lớn thì GD càng chậm. Đặt `x₂ = x₂'/√10` thì f thành `x₁² + x₂'²`: **đổi thang đo làm thung lũng tròn lại**. Với dữ liệu, trọng số nhân với đặc trưng, nên đặc trưng lệch thang đo tạo ra thung lũng dẹt như trên:

- Chuẩn hoá đặc trưng (standardize) giúp GD hội tụ nhanh hơn nhiều vì mặt mất mát bớt "dẹt".

Thực hành: thử η = 1, 0.3, 0.1, 0.03…; loss tăng hoặc ra `nan` thì giảm η. Bài 6 dừng sau số bước cố định `n_iters`.

### 4.3. Quy ước bài 6: history gồm x₀ và phải lưu bản sao

Bài 6 nhận `grad` (hàm trả về gradient tại x), `x0`, `lr` (chính là η), `n_iters`, và trả về `(x_cuối, history)`. Ở mục này, theo tên `x0` của docstring, chỉ số dưới của x là **số bước** (x₁ là vị trí sau bước 1), không phải thành phần. Theo docstring và test:

- `history` là **list** các vị trí qua mỗi bước, **gồm cả x₀**: `[x₀, x₁, …, x_{n_iters}]`, tức `n_iters + 1` phần tử. Test gọi `n_iters = 200` và đòi đúng 201 phần tử.
- `x_cuối` là `x_{n_iters}`, cũng là phần tử cuối của history.

Ví dụ: `grad(x) = 2(x − c)` với `c = (1, 2)`, `x₀ = (0, 0)`, `lr = 0.25`, `n_iters = 2`:

```
x₁ = (0, 0) − 0.25·2·((0, 0) − (1, 2))     = (0.5, 1.0)
x₂ = (0.5, 1.0) − 0.25·2·((0.5, 1.0) − (1, 2)) = (0.75, 1.5)
history = [(0, 0), (0.5, 1.0), (0.75, 1.5)],   x_cuối = (0.75, 1.5)
```

**Bẫy bí danh (aliasing).** List chỉ lưu **tham chiếu** tới mảng. Nếu mỗi bước sửa **tại chỗ** cùng một mảng rồi thêm chính mảng đó vào list, mọi phần tử của list là một mảng và cuối cùng đều bằng vị trí cuối:

```python
import numpy as np

pos = np.zeros(2)
snapshots = [pos]
for step in range(3):
    pos += 1.0                       # sửa tại chỗ: vẫn là cùng một mảng
    snapshots.append(pos)
print(snapshots)                     # 4 lần [3. 3.]

pos = np.zeros(2)
snapshots = [pos.copy()]
for step in range(3):
    pos += 1.0
    snapshots.append(pos.copy())     # chép ra mảng mới ở mỗi bước
print(snapshots)                     # [0. 0.], [1. 1.], [2. 2.], [3. 3.]
```

Cũng không nên sửa tại chỗ `x0` người gọi truyền vào (mục 6.6); nếu x₀ là mảng số nguyên thì `-=` với số thực còn báo lỗi kiểu. Làm trên bản sao kiểu `float` tránh cả hai.

### 4.4. Batch, SGD và mini-batch

Loss thường là trung bình trên n mẫu, `L = (1/n) Σᵢ ℓᵢ` (ℓᵢ là mất mát của mẫu i), nên gradient cũng là trung bình của n gradient.

- **Batch GD** dùng cả tập; **SGD** dùng 1 mẫu; **mini-batch** dùng 32–256 mẫu (chuẩn trong thực tế).

SGD rẻ hơn n lần mỗi bước nhưng hướng đi "nhiễu"; mini-batch đủ ổn định mà vẫn rẻ. Một lượt qua toàn bộ n mẫu là một **epoch**.

### 4.5. Momentum và Adam (khái niệm)

Ở mức khái niệm (công thức đầy đủ và bài tập ở module 10):

- **Momentum**: `v ← βv + ∇L`, `θ ← θ − ηv` — đi nhanh hơn trong thung lũng hẹp.
- **Adam**: kết hợp momentum + chia cho căn bậc hai trung bình gradient² — mặc định tốt cho mạng nơ-ron.

Trong Momentum, `v` ("vận tốc") tích luỹ các gradient gần đây, `β ∈ [0, 1)` (thường 0.9) là mức nhớ quá khứ: thành phần zíc-zắc triệt tiêu, thành phần dọc thung lũng cộng dồn. Adam chia bước của từng tham số cho căn trung bình bình phương gradient của nó, giống tự chuẩn hoá thang đo cho từng hướng.

## 5. Xác suất & thống kê tối thiểu

### 5.1. Kỳ vọng, phương sai, hiệp phương sai

**Biến ngẫu nhiên** U là đại lượng có giá trị phụ thuộc may rủi (số chấm xúc xắc). Nếu U nhận giá trị `uᵣ` với xác suất `P(U = uᵣ)`:

```
E[U] = Σᵣ uᵣ·P(U = uᵣ)                      kỳ vọng (trung bình dài hạn)
Var(U) = E[(U − E[U])²] = E[U²] − E[U]²     phương sai; √Var(U) là độ lệch chuẩn
```

- Kỳ vọng, phương sai: `Var(X) = E[X²] − E[X]²`.

(Dòng trên viết tên biến X như nhiều sách; trong file này X là ma trận dữ liệu nên biến ngẫu nhiên gọi là U.) Với hằng số c₁, c₀: `E[c₁U + c₀] = c₁·E[U] + c₀`, `Var(c₁U + c₀) = c₁²·Var(U)`; cộng hằng số chỉ dời, nhân c₁ thì độ lệch chuẩn nhân |c₁| (cơ sở của chuẩn hoá, mục 1.4).

**Ước lượng từ dữ liệu** `u₁, …, u_n`: trung bình mẫu `μ̂ = (1/n) Σᵢ uᵢ`; phương sai có hai cách chia:

```
chia n      (ddof = 0):  σ̂² = (1/n) Σᵢ (uᵢ − μ̂)²        MLE (mục 5.4); np.var, np.std mặc định
chia n − 1  (ddof = 1):  s² = (1/(n−1)) Σᵢ (uᵢ − μ̂)²    "không chệch"; pandas .var(), .std() mặc định
```

`ddof` là số bị trừ khỏi n ở mẫu số. Với `[2, 4, 4, 4, 5, 5, 7, 9]`: tổng bình phương độ lệch 32, chia 8 được 4 (độ lệch chuẩn 2), chia 7 được ≈ 4.571 (độ lệch chuẩn ≈ 2.138).

**Hiệp phương sai** của hai cột a, b: `cov(a, b) = (1/n) Σᵢ (aᵢ − ā)(bᵢ − b̄)`, dương khi cùng tăng giảm, âm khi ngược chiều; **hệ số tương quan** `cov(a, b)/(σ̂_a·σ̂_b)` nằm trong [−1, 1]. **Ma trận hiệp phương sai** `C (d×d)` có `C[j, r] = cov(cột j, cột r)`; nếu X_c là X đã trừ trung bình từng cột thì `C = (1/n)·X_cᵀX_c`. C đối xứng, nửa xác định dương (mục 2.5). Ví dụ `a = [1, 2, 3, 4]`, `b = [2, 3, 5, 6]` (ví dụ nhà của module 01):

```
var(a) = 1.25,  var(b) = 2.5,  cov(a, b) = (3 + 0.5 + 0.5 + 3)/4 = 1.75
C = [[1.25, 1.75], [1.75, 2.5]],   tương quan = 1.75/√(1.25·2.5) ≈ 0.99
```

### 5.2. Xác suất có điều kiện và định lý Bayes

Với hai sự kiện H, T, `P(H | T)` là xác suất của H khi biết T đã xảy ra: `P(H | T) = P(H và T)/P(T)`, với `P(T) > 0`. H và T **độc lập** khi `P(H và T) = P(H)·P(T)`.

- Định lý Bayes: `P(H|T) = P(T|H)P(H) / P(T)`.

Niềm tin vào giả thuyết H sau khi thấy bằng chứng T (**hậu nghiệm**) tỉ lệ với **likelihood** `P(T | H)` nhân **tiên nghiệm** `P(H)`. Mẫu số theo công thức xác suất toàn phần: `P(T) = P(T | H)P(H) + P(T | không H)P(không H)`.

**Ví dụ.** Bệnh có ở 1% dân số; xét nghiệm dương tính ở 90% người bệnh và ở 5% người không bệnh. Người có kết quả dương tính thì xác suất bị bệnh là:

```
P(dương) = 0.9·0.01 + 0.05·0.99 = 0.009 + 0.0495 = 0.0585
P(bệnh | dương) = 0.009 / 0.0585 ≈ 0.154
```

Chỉ khoảng 15%, vì người không bệnh đông hơn nhiều nên dương tính giả lấn át. Naive Bayes (module 04) dùng công thức này, thêm giả định các đặc trưng **độc lập có điều kiện** khi biết lớp.

### 5.3. Các phân phối hay gặp

- Phân phối Bernoulli, Categorical, Gaussian `N(μ, σ²)`.

**Bernoulli** (nhãn 0/1): `P(y = 1) = p`, gộp lại `P(y) = pʸ(1 − p)^{1−y}`; kỳ vọng p, phương sai `p(1 − p)`. **Categorical** (K lớp): `P(y = k) = pₖ`, `pₖ ≥ 0`, `Σₖ pₖ = 1`; softmax (mục 5.5) tạo ra bộ pₖ như vậy.

**One-hot (bài 3).** Thay nhãn k bằng vector K thành phần toàn 0, riêng vị trí k bằng 1. n nhãn cho ma trận Y `(n, K)`, hàng i có số 1 ở cột `y[i]`. Ví dụ K = 4, `y = [1, 3, 0]` cho các hàng `[0, 1, 0, 0]`, `[0, 0, 0, 1]`, `[1, 0, 0, 0]`. Nhãn phải là số nguyên 0…K−1; `n_classes` quyết định số cột, lớp không xuất hiện có cột toàn 0. Với hàng one-hot, `P(yᵢ) = Πₖ pₖ^{Yᵢₖ}` (chỉ thừa số của lớp đúng khác 1). Cách điền số 1 vào đúng ô không cần vòng lặp là fancy indexing (mục 6.3).

**Gauss một chiều** `N(μ, σ²)`, `σ > 0`, có **mật độ**:

```
N(x; μ, σ²) = (1/√(2πσ²)) · exp(−(x − μ)²/(2σ²))
log N(x; μ, σ²) = −½ log(2πσ²) − (x − μ)²/(2σ²)
```

Hình chuông đỉnh tại μ. Mật độ **không phải** xác suất (xác suất là diện tích dưới đường cong) và có thể lớn hơn 1: `N(0; 0, 1) ≈ 0.399`, `N(1; 0, 1) ≈ 0.242`, nhưng `N(0; 0, 0.01) ≈ 3.989`. Gaussian Naive Bayes (module 04) dùng mật độ này cho từng đặc trưng.

**Gauss nhiều chiều** `N(μ, C)` cho x `(d,)`, trung bình μ `(d,)`, C `(d×d)` đối xứng **xác định dương** (để C khả nghịch, `det(C) > 0`):

```
N(x; μ, C) = (2π)^{−d/2} · det(C)^{−1/2} · exp(−½ (x − μ)ᵀ C⁻¹ (x − μ))
log N(x; μ, C) = −(d/2) log(2π) − ½ log det(C) − ½ (x − μ)ᵀ C⁻¹ (x − μ)
```

`(x − μ)ᵀC⁻¹(x − μ)` là bình phương **khoảng cách Mahalanobis**, khoảng cách có tính tới hướng dữ liệu trải rộng. C đường chéo (các thành phần độc lập) thì mật độ là tích d mật độ một chiều, đúng giả định của Gaussian Naive Bayes. Ví dụ `μ = (0, 0)`, `C = [[2, 0], [0, 0.5]]` (det = 1), `x = (1, 1)`:

```
(x − μ)ᵀ C⁻¹ (x − μ) = 1/2 + 1/0.5 = 2.5
N(x; μ, C) = (1/(2π))·exp(−1.25) ≈ 0.1592 · 0.2865 ≈ 0.0456  =  N(1; 0, 2)·N(1; 0, 0.5)
```

Trong code (module 08) không tính `C⁻¹`, `det(C)` trực tiếp: dùng `np.linalg.solve` (mục 2.4) và `np.linalg.slogdet` (log det, tránh tràn số), và làm việc với log-mật độ.

### 5.4. Ước lượng hợp lý cực đại (MLE)

- **Maximum Likelihood (MLE)**: chọn θ làm dữ liệu quan sát "có khả năng nhất". Lấy log để biến tích thành tổng.

Dữ liệu `u₁, …, u_n` độc lập, mỗi giá trị có xác suất (hoặc mật độ) `f(uᵢ; θ)`. **Likelihood** `Lik(θ) = Πᵢ f(uᵢ; θ)` (tích vì độc lập), MLE là `θ̂ = argmax Lik(θ)`. Log **đồng biến nghiêm ngặt** (a > b ⇔ log a > log b), nên θ làm Lik lớn nhất cũng làm `ℓ(θ) = Σᵢ log f(uᵢ; θ)` lớn nhất. Tổng dễ lấy đạo hàm hơn tích, và tránh **underflow** (tích hàng nghìn số nhỏ bị làm tròn về 0). Học máy thường **tối thiểu** `−ℓ(θ)` (negative log-likelihood).

**Ví dụ: MLE của Gauss.**

```
ℓ(μ, σ²) = −(n/2) log(2πσ²) − (1/(2σ²)) Σᵢ (uᵢ − μ)²
∂ℓ/∂μ  = (1/σ²) Σᵢ (uᵢ − μ) = 0                          ⇒  μ̂ = (1/n) Σᵢ uᵢ
∂ℓ/∂σ² = −n/(2σ²) + (1/(2σ⁴)) Σᵢ (uᵢ − μ̂)² = 0          ⇒  σ̂² = (1/n) Σᵢ (uᵢ − μ̂)²
```

(Coi σ² là một biến; đạo hàm của `log σ²` theo nó là `1/σ²`, của `1/σ²` là `−1/σ⁴`.) MLE của phương sai **chia n**: lý do NumPy, `StandardScaler`, Gaussian Naive Bayes dùng `ddof=0`. Với `[2, 4, 4, 4, 5, 5, 7, 9]`: μ̂ = 5, σ̂² = 4.

- MLE với nhiễu Gaussian ⇒ tối thiểu MSE (linear regression).
- MLE với Bernoulli ⇒ tối thiểu cross-entropy (logistic regression).

Dòng đầu được dẫn ở module 01 mục 2. Dòng sau: mô hình đoán `pᵢ = P(yᵢ = 1)`; theo mục 5.3, `log P(yᵢ) = yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ)`; đổi dấu, lấy trung bình được **binary cross-entropy**:

```
BCE = −(1/n) Σᵢ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ]
```

Với K lớp và nhãn one-hot: **cross-entropy** `−(1/n) Σᵢ Σₖ Yᵢₖ log Pᵢₖ`, mỗi mẫu chỉ còn `−log` xác suất của lớp đúng. Đạo hàm của chúng thuộc module 02 và 10.

### 5.5. Softmax (bài 4)

Mô hình K lớp cho ra vector **điểm số** (logit) `z = (z₀, …, z_{K−1})`, âm dương tuỳ ý. **Softmax** biến nó thành phân phối xác suất:

```
softmax(z)ₖ = exp(zₖ) / Σⱼ exp(zⱼ)          (j chạy qua K lớp)
```

Mọi thành phần dương, tổng bằng 1, giữ thứ tự. Ví dụ `z = [0, 1, 3]`: `exp(z) = [1, 2.718, 20.086]`, tổng 23.804, softmax ≈ `[0.042, 0.114, 0.844]`.

**Cộng cùng một hằng số c không đổi kết quả**, vì tử và mẫu cùng nhân `e^{−c}`: `exp(zₖ − c)/Σⱼ exp(zⱼ − c) = softmax(z)ₖ`.

**Tràn số.** `exp(x)` vượt giới hạn của `float64` (khoảng 1.8·10³⁰⁸) khi x lớn hơn khoảng 709: `np.exp(1000.0)` cho `inf` (**overflow**), rồi `inf/inf` cho `nan`. Ngược lại `exp(−1000)` làm tròn về 0 (**underflow**); mọi exp về 0 thì mẫu số bằng 0.

- **Softmax ổn định số**: `softmax(z) = softmax(z − max z)` — trừ max trước khi `exp` để tránh tràn số.

Sau khi trừ max, exp lớn nhất bằng 1 và mẫu số ≥ 1. Ví dụ `z = [1000, 1001]`: tính thẳng ra `nan`; trừ max được `[−1, 0]`, softmax ≈ `[0.269, 0.731]`.

**Theo từng hàng.** Bài 4 nhận Z `(n, K)`, áp softmax riêng cho từng hàng: mỗi hàng kết quả có tổng 1, và phải trừ **max của chính hàng đó** (test có hàng `[1000, 1000, 1000]`, kết quả `[1/3, 1/3, 1/3]`). Max và tổng theo hàng cần `axis=1, keepdims=True` để có shape `(n, 1)` và broadcast đúng với `(n, K)` (mục 6.1, 6.2); quên `keepdims` thì `(n,)` bị ghép với trục cuối, sai hoặc báo lỗi.

Với hai lớp: `softmax([z, 0])₀ = eᶻ/(eᶻ + 1) = σ(z)`. Sigmoid là softmax hai lớp.

### 5.6. Log-sum-exp

**Log-sum-exp** `LSE(z) = log Σⱼ exp(zⱼ)` xuất hiện khi làm việc với log-xác suất (module 04, 08, 10). Cùng mẹo trừ max, đặt `z_max = maxⱼ zⱼ`:

```
LSE(z) = z_max + log Σⱼ exp(zⱼ − z_max)
```

(Vì `Σⱼ exp(zⱼ) = exp(z_max)·Σⱼ exp(zⱼ − z_max)`.) Tổng mới ≥ 1 nên log an toàn. Ví dụ:

```
z = [1000, 1001]:    tính thẳng log(inf) = inf;     ổn định: 1001 + log(1 + e^{−1}) ≈ 1001.3133
z = [−1000, −1001]:  tính thẳng log(0) = −inf;      ổn định: −1000 + log(1 + e^{−1}) ≈ −999.6867
```

Liên hệ: `log softmax(z)ₖ = zₖ − LSE(z)`, ổn định hơn lấy log của softmax.

## 6. NumPy cần thuộc

### 6.1. Mảng, shape, axis, keepdims

Các phép rút gọn (`sum`, `mean`, `std`, `max`, `argmax`) nhận `axis` là trục **bị gộp lại**. Với X `(n, d)`: `axis=0` cho mỗi **cột** một kết quả, shape `(d,)` (ví dụ trung bình từng đặc trưng); `axis=1` cho mỗi **hàng** một kết quả, shape `(n,)`; không ghi `axis` thì gộp hết thành một số. `keepdims=True` giữ trục bị gộp với độ dài 1: `X.max(axis=1, keepdims=True)` có shape `(n, 1)`, broadcast đúng với `(n, d)`.

```python
import numpy as np

M = np.array([[1.0, 2.0, 3.0],
              [4.0, 5.0, 9.0]])                # shape (2, 3)
print(M.sum(axis=0), M.sum(axis=1))            # [ 5.  7. 12.] [ 6. 18.]
print(M.max(axis=1, keepdims=True).shape)      # (2, 1)
print(M - M.max(axis=1, keepdims=True))        # [[-2. -1.  0.] [-5. -4.  0.]]
print(np.argmax(M, axis=1))                    # [2 2]: vị trí lớn nhất của từng hàng
```

`u[:, None]` (hoặc `u.reshape(-1, 1)`) biến `(d,)` thành cột `(d, 1)`; `u[None, :]` thành hàng `(1, d)`; `.ravel()` trải phẳng về 1 chiều.

### 6.2. Broadcasting

**Broadcasting** là quy tắc NumPy dùng khi làm phép toán theo phần tử trên hai mảng khác shape: trục độ dài 1 được "giãn" (lặp lại ảo, không tốn bộ nhớ) cho khớp.

1. Xếp hai shape thẳng hàng **từ bên phải**; mảng ít chiều hơn coi như có thêm trục độ dài 1 bên trái.
2. Từng cặp trục phải **bằng nhau** hoặc một bên bằng **1**; nếu không thì báo lỗi.
3. Kết quả lấy độ dài lớn hơn ở mỗi trục.

| Mảng 1 | Mảng 2 | Kết quả | Dùng khi |
|---|---|---|---|
| `(n, d)` | `(d,)` | `(n, d)` | trừ trung bình từng cột |
| `(n, K)` | `(n, 1)` | `(n, K)` | trừ max, chia tổng từng hàng |
| `(m, 1)` | `(1, n)` | `(m, n)` | mọi cặp (i, k), ma trận khoảng cách |
| `(n, K)` | `(n,)` | lỗi nếu n ≠ K; sai âm thầm nếu n = K | quên `keepdims` |
| `(n, 1)` | `(n,)` | `(n, n)` | lỗi im lặng: y `(n, 1)` trừ ŷ `(n,)` |

Dòng cuối nguy hiểm nhất: không báo lỗi mà ra ma trận `(n, n)`. Giữ nhãn và dự đoán ở shape `(n,)`.

```python
import numpy as np

X = np.array([[1.0, 10.0], [3.0, 30.0], [5.0, 50.0]])   # (3, 2)
print(X - X.mean(axis=0))                  # (3, 2) - (2,): [[-2. -20.] [0. 0.] [2. 20.]]
col = np.array([[0.0], [10.0], [20.0]])    # (3, 1)
row = np.array([[1.0, 2.0]])               # (1, 2)
print(col + row)                           # (3, 2): [[1. 2.] [11. 12.] [21. 22.]]
y = np.array([1.0, 2.0, 3.0])
print((y.reshape(-1, 1) - y).shape)        # (3, 3): bẫy, không báo lỗi
```

### 6.3. Indexing: slice, mặt nạ boolean, fancy indexing

- **Slice** (`X[1:3]`, `X[:, 0]`) lấy vùng liên tục; kết quả là view (mục 6.6).
- **Mặt nạ boolean**: `X[y == 1]` lấy các hàng có nhãn 1; `np.where(cond, a, b)` lấy a ở chỗ cond đúng, b ở chỗ sai.
- **Fancy indexing**, một mảng chỉ số: `X[[2, 0, 2]]` lấy hàng 2, 0, 2 theo đúng thứ tự (cách lấy train/test theo hoán vị, mục 1.2).
- **Fancy indexing, hai mảng chỉ số cùng độ dài**: `M[rows, cols]` chọn **từng cặp** ô `(rows[t], cols[t])`, không phải cả khối hàng × cột. Có thể **gán** qua cách này: `M[rows, cols] = giá trị`.

Ví dụ: nhiệt độ T của 3 ngày (hàng) ở 4 thành phố (cột), mỗi ngày một phóng viên ở một thành phố.

```python
import numpy as np

T = np.array([[30, 25, 28, 33],
              [31, 24, 27, 35],
              [29, 26, 30, 32]])
days = np.array([0, 1, 2])
cities = np.array([3, 0, 2])          # ngày 0 ở TP 3, ngày 1 ở TP 0, ngày 2 ở TP 2
print(T[days, cities])                # [33 31 30]: ba ô (0,3), (1,0), (2,2)
print(T[days][:, cities].shape)       # (3, 3): khối hàng × cột, KHÁC hẳn

board = np.zeros((3, 4), dtype=int)
board[[0, 2, 2], [1, 0, 3]] = 7       # ghi 7 vào ba ô (0,1), (2,0), (2,3)
print(board)                          # [[0 7 0 0] [0 0 0 0] [7 0 0 7]]

labels = np.array([2, 0, 2, 1, 2])
print(np.bincount(labels), np.arange(4))   # [1 1 3] [0 1 2 3]
```

`np.bincount` đếm số lần xuất hiện của 0, 1, 2…; `np.arange(n)` là dãy `0…n−1`. Khi gán qua fancy indexing mà một ô bị chỉ tới nhiều lần, chỉ lần cuối có hiệu lực (không cộng dồn).

### 6.4. Chia cho 0 và `ddof`: NumPy khác pandas

**Tránh chia cho 0 bằng `np.where`**: thay số 0 ở mẫu số bằng giá trị an toàn **trước** khi chia; chia trước rồi sửa sau thì đã sinh `nan`/`inf` và cảnh báo. Bài 1 thay độ lệch chuẩn 0 bằng 1 theo ý này (mục 1.4).

**Cột "gần hằng số".** Cột toàn 0.1 có std tính ra khoảng 10⁻¹⁷ chứ không đúng 0 (0.1 không biểu diễn chính xác trong hệ nhị phân); `== 0` không bắt được, và phép chia biến nhiễu làm tròn thành ±1. Test bài 1 dùng cột toàn 7.0 (std đúng bằng 0) nên quy ước `== 0` của docstring là đủ; `StandardScaler` của scikit-learn coi độ lệch chuẩn rất gần 0 cũng là 0.

**`ddof`.** `np.std`, `np.var` mặc định chia n (`ddof=0`); `pandas.Series.std`, `DataFrame.std`, `describe()` mặc định chia n − 1; `StandardScaler` chia n (mục 5.1).

```python
import numpy as np
import pandas as pd

col = np.array([2.0, 4, 4, 4, 5, 5, 7, 9])
print(col.std(), np.std(col, ddof=1), pd.Series(col).std())   # 2.0 2.138... 2.138...

near_const = np.full(3, 0.1)
s = near_const.std()
print(s, s == 0)                                   # 1.3877787807814457e-17 False
print((near_const - near_const.mean()) / s)        # [-1. -1. -1.]

total = np.array([4.0, 0.0, 2.0])
count = np.array([2.0, 0.0, 1.0])
safe = np.where(count == 0, 1.0, count)            # thay mẫu số 0 bằng 1 trước khi chia
print(total / safe)                                # [2. 0. 2.], không cảnh báo
```

### 6.5. Vector hoá

Phép toán NumPy trên cả mảng thường nhanh hơn vòng lặp Python hàng chục tới hàng trăm lần.

- Quy tắc: tránh vòng lặp Python trên từng mẫu khi có thể vectorize.

Cách làm: (1) viết công thức cho **một ô** của kết quả (`ŷᵢ = Σⱼ Xᵢⱼwⱼ`, hay `D[i, k]` ở mục 2.6); (2) tổng theo một chỉ số chung là nhân ma trận, phần chỉ phụ thuộc một chỉ số là vector đặt thành cột `(m, 1)` hoặc hàng `(1, n)` để broadcast; (3) viết shape từng mảng trung gian ra giấy. Vòng lặp ít vòng, mỗi vòng làm trên cả mảng (các bước GD, d thành phần của gradient số) vẫn ổn; cần tránh lặp qua **từng mẫu** hay **từng cặp mẫu**.

### 6.6. View, bản sao và sửa tại chỗ

- `b = a` **không chép**: hai tên cho cùng một mảng.
- Slice `a[1:3]` là **view**, chung bộ nhớ với a; fancy indexing và mặt nạ boolean luôn tạo **bản sao**.
- `a = a - 1` tạo mảng mới; `a -= 1` hoặc `a[0] = 5` **sửa tại chỗ**, mọi tên trỏ tới mảng đó đều thấy.
- `a.copy()` tạo bản sao độc lập; `np.asarray(a)` **không** chép nếu a đã là mảng cùng kiểu. Muốn một bản sao kiểu float (mục 3.6, 4.3), dùng `np.array(a, dtype=float)`: luôn tạo mảng mới, nhận cả list lẫn mảng số nguyên.

```python
import numpy as np

a = np.array([1.0, 2.0, 3.0, 4.0])
alias, view, picked = a, a[1:3], a[[1, 2]]
a[1] = 99.0
print(alias[1], view[0], picked[0])    # 99.0 99.0 2.0

def shift_in_place(arr):
    arr -= 1.0                         # sửa mảng của người gọi
def shift_new(arr):
    return arr - 1.0                   # mảng mới, mảng gốc nguyên vẹn

c = np.array([5.0, 6.0])
shift_new(c);       print(c)           # [5. 6.]
shift_in_place(c);  print(c)           # [4. 5.]
```

Hệ quả: không sửa tại chỗ mảng đầu vào; lưu "ảnh chụp" của mảng đang thay đổi (bài 6, mục 4.3) thì lưu bản sao.

### 6.7. Bảng tóm tắt

```python
import numpy as np

rng = np.random.default_rng(0); n = 6
X = rng.normal(size=(n, 3)); w = np.array([1.0, -2.0, 0.5])
y = np.array([0, 1, 1, 0, 2, 1]); labels = y
P = rng.random((n, 3)); Z = rng.normal(size=(n, 3))
mask = y == 1; idx = np.array([0, 2, 4]); cond = X[:, 0] > 0
a, b = np.ones(n), np.zeros(n)

X.shape, X.T, X @ w, X.mean(axis=0), X.std(axis=0)
np.argmax(P, axis=1), np.bincount(labels), np.unique(y, return_counts=True)
X[mask], X[idx], np.where(cond, a, b)
X - X.mean(axis=0)                     # broadcasting: (n,d) - (d,)
Z - Z.max(axis=1, keepdims=True)       # keepdims=True để giữ chiều
rng = np.random.default_rng(0); rng.permutation(n)
```

---

## Lỗi hay gặp

| Lỗi | Vì sao sai | Cách tránh |
|---|---|---|
| Chuẩn hoá bằng mean/std của toàn bộ dữ liệu | thông tin test lọt vào train (leakage) | tính trên train, dùng lại cho test (mục 1.4) |
| Dùng `pandas .std()` khi cần std của NumPy | pandas chia n − 1, NumPy chia n | ghi rõ `ddof` (mục 6.4) |
| Viết `/ 2 * eps` | thành `(…/2)·eps` | viết `/ (2 * eps)` (mục 3.6) |
| Quên `keepdims=True` khi xử lý theo hàng | broadcast sai trục hoặc báo lỗi | giữ shape `(n, 1)` (mục 6.1, 6.2) |
| Tính `exp` thẳng trên điểm số lớn | `inf`, `nan` | trừ max trước (mục 5.5, 5.6) |
| Thêm cùng một mảng đang sửa tại chỗ vào list | mọi phần tử của list giống hệt nhau | lưu `.copy()` (mục 4.3, 6.6) |
| Lấy căn khoảng cách bình phương chưa kẹp | căn số âm nhỏ ra `nan` | kẹp ≥ 0 trước (mục 2.6) |

---

## Câu hỏi ôn tập

1. Vì sao không được dùng tập test để chọn siêu tham số?
2. Mô hình có train accuracy 99%, test accuracy 70%. Chẩn đoán và nêu 3 cách khắc phục.
3. Vì sao phải tính mean/std chuẩn hoá chỉ trên tập train?
4. Tính gradient của `f(w) = (wᵀx − y)²` theo `w`.
5. Vì sao lấy log của likelihood không làm thay đổi nghiệm tối ưu?

<details><summary>Đáp án</summary>

1. Khi chọn theo test, ta đã "học" trên test — điểm test sẽ lạc quan hơn thực tế. Dùng tập validation hoặc cross-validation.
2. Overfitting. Khắc phục: thêm dữ liệu, giảm độ phức tạp mô hình (ít đặc trưng, cây nông hơn), thêm regularization (L1/L2, dropout), early stopping, data augmentation.
3. Nếu tính trên toàn bộ, thông tin phân phối của test lọt vào train (data leakage). Tính trên train, rồi áp cùng mean/std cho validation/test.
4. `∇f = 2(wᵀx − y)·x`.
5. log là hàm đồng biến nghiêm ngặt: `a > b ⇔ log a > log b`, nên argmax không đổi. Lợi ích: tích → tổng, tránh underflow, đạo hàm dễ hơn.
</details>

**Câu hỏi thêm**

6. `XᵀX` có luôn khả nghịch không? Cho một ví dụ cột dữ liệu làm nó suy biến.
7. Vì sao ma trận khoảng cách tính bằng `‖a‖² + ‖b‖² − 2a·b` có thể chứa số âm rất nhỏ, và nếu không kẹp về 0 rồi lấy căn thì sao?

<details><summary>Đáp án câu hỏi thêm</summary>

6. Không. `XᵀX` khả nghịch khi và chỉ khi X đủ hạng cột (mục 2.4). Có cả cột "diện tích m²" và "diện tích chục m²" thì cột đầu bằng 10 lần cột sau, có `u ≠ 0` với `Xu = 0`, nên `XᵀXu = 0`, suy biến. Ít mẫu hơn số đặc trưng (n < d) cũng luôn làm XᵀX suy biến.
7. Khi hai điểm rất gần nhau, `‖a‖² + ‖b‖²` và `2a·b` là hai số gần bằng nhau; sai số làm tròn ở chữ số cuối còn lại sau phép trừ và có thể làm kết quả âm (cỡ 10⁻¹⁴ ở mục 2.6). Căn của số âm là `nan`, và `nan` lan sang mọi phép tính sau.
</details>

## Bài tính tay

**B1.** Cho `f(x, y) = x² + 3xy + y²`. Tính `∇f` tại (1, 2). Một bước GD với η = 0.1 từ (1, 2) cho điểm nào?

**B2.** Tung đồng xu 10 lần được 7 ngửa. Ước lượng MLE của p (xác suất ngửa) là bao nhiêu? Chứng minh.

**B3.** Tính `softmax([1, 2, 3])` (làm tròn 3 chữ số).

<details><summary>Đáp án</summary>

**B1.** `∂f/∂x = 2x + 3y = 8`, `∂f/∂y = 3x + 2y = 7`. ∇f = (8, 7). Điểm mới = (1 − 0.8, 2 − 0.7) = (0.2, 1.3).

**B2.** `log L(p) = 7 log p + 3 log(1−p)`. Đạo hàm: `7/p − 3/(1−p) = 0 ⇒ p = 0.7`.

**B3.** `e¹, e², e³ ≈ 2.718, 7.389, 20.086`, tổng 30.193 → (0.090, 0.245, 0.665).
</details>

(Ở B1, x và y là hai biến của hàm f, không phải dữ liệu và nhãn; ở B2, L(p) là likelihood, tức Lik ở mục 5.4.)

**B4.** Cột train của một đặc trưng là `[1, 3, 5, 7]`. Tính trung bình và độ lệch chuẩn (chia n). Mẫu test có giá trị 9 sau chuẩn hoá thành bao nhiêu? Nếu lỡ dùng độ lệch chuẩn chia n − 1 thì ra bao nhiêu?

**B5.** `A = [[0, 0], [1, 1]]`, `B = [[1, 0], [2, 2], [0, 1]]`. Tính D `(2, 3)` các khoảng cách Euclid bình phương bằng đẳng thức ở mục 2.6 (bình phương chuẩn từng hàng của A, của B, ma trận `ABᵀ`), rồi kiểm một ô bằng cách tính thẳng.

<details><summary>Đáp án B4–B5</summary>

**B4.** Trung bình 4; độ lệch `[−3, −1, 1, 3]`, tổng bình phương 20. Chia n: phương sai 5, độ lệch chuẩn `√5 ≈ 2.236`, giá trị chuẩn hoá `(9 − 4)/√5 ≈ 2.236`. Chia n − 1: độ lệch chuẩn `√(20/3) ≈ 2.582`, giá trị `5/2.582 ≈ 1.936`.

**B5.** Bình phương chuẩn các hàng: A `[0, 2]`, B `[1, 8, 1]`. `ABᵀ = [[0, 0, 0], [1, 4, 1]]`. Ghép:

```
D = [[0 + 1 − 0,  0 + 8 − 0,  0 + 1 − 0],     = [[1, 8, 1],
     [2 + 1 − 2,  2 + 8 − 8,  2 + 1 − 2]]        [1, 2, 1]]
```

Kiểm ô `(1, 1)`: `[1, 1] − [2, 2] = [−1, −1]`, bình phương chuẩn 2. Khớp.
</details>

## Bài tập lập trình (`exercises.py`)

| Bài | Hàm | Kỹ năng | Đọc mục |
|---|---|---|---|
| 1 | `standardize(X_train, X_test)` | broadcasting, tránh leakage | 1.4, 5.1, 6.1, 6.2, 6.4 |
| 2 | `train_test_split(X, y, test_size, seed)` | hoán vị chỉ số | 1.2, 6.3 |
| 3 | `one_hot(y, n_classes)` | fancy indexing | 5.3, 6.3 |
| 4 | `softmax(Z)` | ổn định số, keepdims | 5.5, 6.1, 6.2 |
| 5 | `numerical_gradient(f, x)` | sai phân trung tâm | 3.2, 3.6, 6.6 |
| 6 | `gradient_descent(grad, x0, lr, n_iters)` | vòng lặp tối ưu | 4.1, 4.2, 4.3, 6.6 |
| 7 | `pairwise_sq_distances(A, B)` | vectorize khoảng cách | 2.1, 2.6, 6.1, 6.2, 6.5 |

Chấm bài: `python run.py 00`. Các bài độc lập; trước khi chạy test, tự tính tay một ví dụ nhỏ (B4, B5, ví dụ ở mục 4.3) rồi so với kết quả hàm của bạn.
