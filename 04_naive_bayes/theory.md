# 04 — Naive Bayes

## Học xong module này bạn làm được gì

- Dùng định lý Bayes để phân loại bằng cách so điểm của từng lớp, tính trong log-space.
- Giải thích giả định "độc lập có điều kiện": nó sai ở đâu, vì sao mô hình vẫn dùng được.
- Cài Gaussian Naive Bayes (số thực) và Multinomial Naive Bayes (đếm từ, Laplace smoothing).
- So sánh với logistic regression; làm hết 2 bài trong `exercises.py`.

## Cần biết trước

- NumPy: `shape`, `axis`, broadcasting, mặt nạ boolean (module 00, mục 6).
- Định lý Bayes, phân phối Gauss, MLE, log-sum-exp (module 00, mục 5); phần dùng tới được nhắc lại trong bài.

## Bảng ký hiệu

| Ký hiệu | Nghĩa | Shape | Trong code |
|---|---|---|---|
| `n` | số mẫu (số hàng) của ma trận đang xét; với văn bản là số văn bản | số | `X.shape[0]` |
| `d` | số đặc trưng (số cột); với văn bản là số từ trong từ vựng | số | `X.shape[1]` |
| `i`, `j` | chỉ số mẫu (hàng), chỉ số đặc trưng (cột) | | |
| `X` | ma trận đặc trưng; `X[i, j]` là ô hàng i cột j | `(n, d)` | `X` |
| `x`, `x_j` | một mẫu (một hàng của X) và đặc trưng thứ j của nó | `(d,)`, số | |
| `y` | nhãn, có thể là số hoặc chuỗi | `(n,)` | `y` |
| `ŷ` | nhãn dự đoán | `(n,)` | |
| `c` | một lớp, tức một giá trị nhãn (ví dụ `"rác"`) | | |
| `K`, `k` | số lớp; vị trí của một lớp trong `classes_`, từ 0 đến K−1 | số | `len(classes_)` |
| `P(y = c)` | xác suất tiên nghiệm (prior) của lớp c | `(K,)` | `exp(log_prior_)` |
| `n_c` | số mẫu thuộc lớp c | số | |
| `μ_cj`, `σ²_cj` | trung bình, phương sai của đặc trưng j trong lớp c | `(K, d)` | `theta_`, `var_` (đã cộng ε) |
| `ε` | lượng nhỏ cộng thêm vào phương sai (mục 4.3) | số | |
| `N(x; μ, σ²)` | mật độ Gauss một chiều tại x (chữ N đi kèm ngoặc) | số | |
| `N_cj`, `N_c` | số đếm từ trong lớp c (mục 5.3; chữ N đi kèm chỉ số dưới) | `(K, d)`, `(K,)` | |
| `α` | hệ số Laplace smoothing. Ở module này α **không** phải hệ số regularization như module 01 | số | `alpha` |
| `θ_cj` | trong Multinomial NB: xác suất một từ lấy từ văn bản lớp c là từ j | `(K, d)` | `exp(feature_log_prob_)` |
| `s_c(x)` | điểm của lớp c cho mẫu x (joint log-likelihood, mục 3.1) | số | |
| `S` | ma trận điểm, `S[i, k]` là điểm lớp ở vị trí k cho mẫu i | `(n, K)` | `joint_log_likelihood(X)` |
| `log`, `Σ`, `Π` | logarit tự nhiên; tổng; tích | | |

## Mục lục

1. Bài toán phân loại và định lý Bayes
2. Giả định "ngây thơ": độc lập có điều kiện
3. Quy tắc quyết định trong log-space
4. Gaussian Naive Bayes
5. Multinomial Naive Bayes
6. Bernoulli NB và Complement NB
7. Naive Bayes so với logistic regression
8. Khi nào dùng, khi nào không
9. Lỗi hay gặp
10. scikit-learn

Cuối file: câu hỏi ôn tập, bài tính tay, bảng bài tập lập trình.

---

## 1. Bài toán phân loại và định lý Bayes

**Phân loại** (classification) là đoán nhãn của một mẫu từ các đặc trưng của nó, ví dụ đoán một email là "rác" hay "thường". Cách làm theo xác suất: với mỗi lớp c, tính `P(y = c | x)`, đọc là "xác suất nhãn bằng c khi đã biết đặc trưng x", rồi chọn lớp có xác suất lớn nhất.

**Ví dụ đếm bằng tay.** Có 100 email, 40 rác và 60 thường. Từ "quà" xuất hiện trong 20 email rác và 6 email thường.

```
100 email
├── 40 rác     ──  20 có "quà",  20 không
└── 60 thường  ──   6 có "quà",  54 không

Có 26 email chứa "quà", trong đó 20 là rác  →  P(rác | có "quà") = 20/26 ≈ 0.769
```

**Định lý Bayes** (module 00, mục 5) viết đúng phép đếm đó thành công thức:

```
P(y = c | x) = P(x | y = c) · P(y = c) / P(x)
```

- `P(y = c)`: **tiên nghiệm** (prior), lớp c phổ biến cỡ nào khi chưa nhìn x. Ở đây P(rác) = 0.4.
- `P(x | y = c)`: **likelihood**, trong lớp c gặp được x dễ cỡ nào: P(có "quà" | rác) = 20/40 = 0.5.
- `P(y = c | x)`: **hậu nghiệm** (posterior), điều ta muốn.
- `P(x)`: xác suất gặp x nói chung, bằng tổng `P(x | y = c)·P(y = c)` theo mọi lớp c.

Thay số: `0.5 × 0.4 / (0.5 × 0.4 + 0.1 × 0.6) = 0.2 / 0.26 ≈ 0.769`, khớp phép đếm.

Naive Bayes là mô hình **sinh** (generative: mô hình hoá `P(x, y)`, xác suất x và y cùng xảy ra, bằng `P(y)·P(x | y)`), khác logistic regression là mô hình **phân biệt** (discriminative: mô hình hoá trực tiếp `P(y | x)`). Hệ quả nằm ở mục 7.

## 2. Giả định "ngây thơ": độc lập có điều kiện

**Vấn đề.** `P(x | y = c)` là xác suất của **cả bộ** d đặc trưng cùng lúc. Chỉ với d đặc trưng nhị phân (có/không) đã có `2^d` tổ hợp, mỗi lớp cần `2^d − 1` con số. Với d = 30 là hơn một tỷ số, và phần lớn tổ hợp không bao giờ xuất hiện trong tập train.

**Giả định "ngây thơ" (naive):** các đặc trưng **độc lập có điều kiện** khi biết lớp:

```
P(x | y = c) = P(x_1 | y = c) · P(x_2 | y = c) · … · P(x_d | y = c) = Π_j P(x_j | y = c)
```

Với đặc trưng nhị phân, mỗi lớp giờ chỉ cần d con số.

"Độc lập có điều kiện" nghĩa là: **trong cùng một lớp**, biết đặc trưng này không giúp đoán thêm đặc trưng kia. Gộp các lớp lại thì chúng vẫn có thể liên hệ. Ví dụ hai lớp mỗi lớp chiếm một nửa; hai từ A và B, mỗi từ xuất hiện với xác suất 0.8 trong rác, 0.2 trong thường, độc lập trong từng lớp:

```
P(có A) = P(có B) = 0.5·0.8 + 0.5·0.2 = 0.5
P(có A và B)      = 0.5·(0.8·0.8) + 0.5·(0.2·0.2) = 0.34      ≠  0.5·0.5 = 0.25
```

Sơ đồ của giả định: lớp "sinh ra" từng đặc trưng riêng rẽ.

```
               y  (lớp)
       ┌───────┼───────┐
       ▼       ▼       ▼
      x_1     x_2  …  x_d        giữa các x_j không có mũi tên nào
```

Thực tế giả định này thường sai: trong thư rác, "trúng" và "thưởng" gần như luôn đi đôi. Mô hình khi đó đếm cùng một bằng chứng hai lần và trở nên quá tự tin (mục 7).

**Các biến thể** khác nhau ở cách mô tả đặc trưng khi biết lớp (thuật ngữ trong bảng giải thích ở mục tương ứng):

| Biến thể | Mô hình khi biết lớp c | Dữ liệu | Học ở đâu |
|---|---|---|---|
| Gaussian NB | mỗi `x_j` theo phân phối Gauss `N(μ_cj, σ²_cj)` | số thực liên tục | mục 4, bài 1 |
| Multinomial NB | cả vector đếm x theo phân phối đa thức, `P(x \| y = c)` tỉ lệ với `Π_j θ_cj^{x_j}` | đếm từ (bag-of-words), TF-IDF | mục 5, bài 2 |
| Bernoulli NB | mỗi `x_j` chỉ là 0 hoặc 1 | đặc trưng nhị phân (từ có/không xuất hiện) | mục 6 (lý thuyết) |
| Complement NB | biến thể của Multinomial | văn bản mất cân bằng lớp | mục 6 (lý thuyết) |

## 3. Quy tắc quyết định trong log-space

### 3.1. Bỏ P(x) và lấy log

**argmax** `argmax_c f(c)` là giá trị c làm f lớn nhất (không phải giá trị lớn nhất của f). Ta muốn `ŷ = argmax_c P(y = c | x)`. Mẫu số `P(x)` trong định lý Bayes **như nhau cho mọi lớp** (và dương), nên bỏ đi không đổi lớp thắng:

```
ŷ = argmax_c  P(y = c) · Π_j P(x_j | y = c)
```

`log` tăng nghiêm ngặt (a > b > 0 thì log a > log b), nên lấy log không đổi argmax, và log biến tích thành tổng:

```
s_c(x) = log P(y = c) + Σ_j log P(x_j | y = c)
ŷ      = argmax_c s_c(x)
```

`s_c(x)` gọi là **joint log-likelihood** (log của xác suất đồng thời `P(x, y = c)` theo mô hình), tức log-xác suất **chưa chuẩn hoá** vì chưa chia cho `P(x)`. Với đặc trưng liên tục, `P(x_j | y = c)` được thay bằng **mật độ**; mật độ có thể lớn hơn 1, nên đừng giả định `s_c` luôn âm.

### 3.2. Vì sao bắt buộc dùng log: underflow

Số thực `float64` dương nhỏ nhất khoảng `4.9·10⁻³²⁴`. Tích nhỏ hơn mức đó bị làm tròn thành 0, gọi là **underflow**: 200 thừa số bằng 0.01 cho `10⁻⁴⁰⁰`, máy ghi thành 0.0, trong khi tổng log của chúng chỉ là −921.03. Khi mọi lớp cùng ra 0 thì không còn gì để so sánh. **Luôn làm việc trong log-space**: tích của hàng nghìn xác suất nhỏ sẽ underflow về 0.

### 3.3. Từ điểm số về nhãn

Hai lớp trong `exercises.py` dùng chung khung sau.

- `classes_`: các nhãn **khác nhau** có trong `y`, đã **sắp xếp** (docstring dùng `np.unique`). Dấu gạch dưới cuối tên là quy ước của scikit-learn cho "thuộc tính học được từ dữ liệu".
- Mọi mảng theo lớp (`log_prior_`, `theta_`, `var_`, `feature_log_prob_`) xếp **cùng thứ tự** đó: hàng (hoặc phần tử) k ứng với `classes_[k]`.
- `joint_log_likelihood(X)` trả về `S` shape `(n, K)`: `S[i, k]` là điểm `s_c` của mẫu i với `c = classes_[k]`.
- `predict(X)` trả về **nhãn**, không phải vị trí cột: với mỗi hàng tìm cột k có điểm lớn nhất, rồi lấy `classes_[k]`. Kết quả shape `(n,)` và mọi giá trị đều nằm trong `classes_`.

Nhãn có thể là chuỗi (`"a"`, `"b"`) và test kiểm đúng trường hợp đó. Ví dụ với ba nhãn:

```python
import numpy as np

labels = np.array(["xoài", "cam", "xoài", "táo"])
names = np.unique(labels)
print(names)                                  # ['cam' 'táo' 'xoài']: đã sắp xếp
points = np.array([[-3.0, -1.0, -2.0],
                   [-5.0, -9.0, -4.0]])       # 2 mẫu, 3 cột = 3 lớp
best = np.argmax(points, axis=1)
print(best)                                   # [1 2]: vị trí cột, chưa phải nhãn
print(names[best])                            # ['táo' 'xoài']: dùng mảng chỉ số để tra nhãn
```

Nếu hai lớp hoà điểm, `np.argmax` lấy cột đứng trước, tức nhãn đứng trước trong thứ tự sắp xếp.

**`fit` phải `return self`.** Ở cả hai lớp, `fit(X, y)` lưu các thuộc tính vào `self` rồi trả về chính `self`. Test gọi nối chuỗi như `GaussianNB().fit(X, y).predict(X)`; thiếu `return self` thì `fit` trả về `None` và bạn nhận `AttributeError`.

### 3.4. Từ điểm số về xác suất

Bài tập chỉ cần argmax. Muốn có xác suất thì lấy **softmax** của vector điểm, vì `exp(s_c)` bằng `P(x, y = c)` (tới một hằng số chung cho mọi lớp):

```
P(y = c | x) = exp(s_c) / Σ_{c'} exp(s_{c'})          (c' chạy qua mọi lớp)
```

Phải trừ điểm lớn nhất trước khi `exp` (**log-sum-exp**, module 00, mục 5): với điểm `[−1000, −1002]`, tính thẳng ra `0/0 = nan`, còn trừ max thành `[0, −2]` cho `[0.881, 0.119]`.

### 3.5. Công cụ NumPy cho hai bài

Chi tiết ở module 00, mục 6: mặt nạ boolean để lấy các hàng thuộc một nhóm (`M[g == "u"]`, với `g` là mảng tên nhóm); `axis=0` cho mỗi cột một số, `axis=1` cho mỗi hàng một số. Lặp `for` qua K lớp là chấp nhận được vì K nhỏ.

## 4. Gaussian Naive Bayes (bài 1)

### 4.1. Trực giác

Dùng khi đặc trưng là số đo liên tục. Mỗi lớp, mỗi đặc trưng được mô tả bằng một **đường hình chuông** (phân phối Gauss) khớp với train. Mẫu mới được hỏi: hợp với bộ chuông của lớp nào hơn, và lớp đó phổ biến cỡ nào?

> **Nhắc lại — Gauss một chiều** (module 00, mục 5). Với `σ² > 0`:
> `N(x; μ, σ²) = (1/√(2πσ²)) · exp(−(x − μ)²/(2σ²))`, và `log N(x; μ, σ²) = −½ log(2πσ²) − (x − μ)²/(2σ²)`.
> Ở đây π là hằng số 3.14159…; giá trị tính ra là mật độ, không phải xác suất.

Thay vào công thức điểm của mục 3.1:

```
s_c(x) = log P(y = c) + Σ_j [ −½ log(2π σ²_cj) − (x_j − μ_cj)² / (2 σ²_cj) ]
```

Số hạng `(x_j − μ_cj)²/(2σ²_cj)` bằng nửa bình phương của "x cách trung bình bao nhiêu **độ lệch chuẩn**". Số hạng `−½ log(2πσ²_cj)` làm chuông rộng được ít điểm hơn chuông hẹp: chuông càng rộng thì đỉnh càng thấp.

### 4.2. Ước lượng tham số

Mọi thứ đều đếm và tính trung bình, không cần vòng lặp tối ưu:

```
P(y = c) = n_c / n                                         (log_prior_[k] là log của số này)
μ_cj     = (1/n_c) Σ_{i: y_i = c} X[i, j]                  (theta_[k, j])
σ²_cj    = (1/n_c) Σ_{i: y_i = c} (X[i, j] − μ_cj)²        (var_[k, j] = σ²_cj + ε)
```

`Σ_{i: y_i = c}` là tổng chỉ trên các mẫu thuộc lớp c.

Hai điều dễ sai:

- Phương sai **chia cho `n_c`** (`ddof = 0`) như `np.var` mặc định, không chia `n_c − 1` như pandas (module 00, mục 6).
- `theta_` chứa **trung bình μ**, không liên quan tới xác suất θ của Multinomial NB (tên kế thừa từ scikit-learn).

**Vì sao là các công thức này?** Đó là ước lượng hợp lý cực đại (**MLE**, module 00, mục 5): chọn tham số làm dữ liệu train "dễ xảy ra nhất". Log-likelihood `ℓ` của cả tập train tách thành các nhóm không dính nhau:

```
ℓ = Σ_c n_c log P(y = c)  +  Σ_c Σ_j Σ_{i: y_i = c} log N(X[i, j]; μ_cj, σ²_cj)
```

Mỗi cặp `(μ_cj, σ²_cj)` chỉ nằm trong một nhóm, nên mỗi nhóm là bài toán MLE Gauss một chiều trên `n_c` giá trị: ra trung bình và phương sai chia `n_c` (cần các giá trị đó không bằng nhau hết, nếu không thì xem mục 4.3). Còn prior là các `P(y = c)` có tổng bằng 1 làm `Σ_c n_c log P(y = c)` lớn nhất; đáp án là `n_c / n`.

<details><summary>Chứng minh: đáp án là tỉ lệ đếm (dùng cho cả prior và θ ở mục 5.3)</summary>

Cho các số đếm `u_r ≥ 0` với tổng `U = Σ_r u_r > 0`. Cần chọn `p_r ≥ 0`, `Σ_r p_r = 1`, để `Σ_r u_r log p_r` lớn nhất. Khẳng định: đáp án là `p̂_r = u_r / U`.

Số hạng có `u_r = 0` coi bằng 0, nên chỉ xét các r có `u_r > 0`; nếu một r như vậy có `p_r = 0` thì tổng là `−∞`. Còn lại dùng `log t ≤ t − 1` (mọi `t > 0`, dấu bằng chỉ khi `t = 1`) với `t = p_r / p̂_r`:

```
Σ u_r log p_r − Σ u_r log p̂_r = Σ u_r log(p_r / p̂_r)
                              ≤ Σ u_r (p_r / p̂_r − 1)
                              = U · Σ p_r − U  ≤  0          (mọi tổng chỉ trên các r có u_r > 0)
```

Vậy không bộ p nào hơn được `p̂`, và dấu bằng chỉ xảy ra khi `p = p̂`.
</details>

### 4.3. var_smoothing: tránh chia cho 0

Nếu trong lớp c mọi mẫu có cùng giá trị ở đặc trưng j (ví dụ lớp chỉ có một mẫu) thì `σ²_cj = 0`: công thức log mật độ gặp `log 0` và phép chia cho 0, ra `inf` hoặc `nan`.

Cách chữa theo docstring (giống scikit-learn) là cộng cùng một lượng ε vào **mọi** phương sai:

```
ε = var_smoothing × max_j Var_j
var_[k, j] = σ²_cj + ε
```

`Var_j` là phương sai (chia n) của **cột j trên toàn bộ X**, mọi lớp gộp lại. Vậy ε **không** bằng `var_smoothing`: nhân với phương sai lớn nhất để ε co giãn theo thang đo của dữ liệu. Mặc định `var_smoothing = 1e-9`.

- ε > 0 khi `var_smoothing > 0` **và** có ít nhất một cột không phải hằng số. Mọi cột đều hằng số thì ε = 0, vẫn chia cho 0.
- ε tránh được `nan` nhưng không làm lớp "dễ tính": với ε = 4·10⁻⁹, đặc trưng hằng trong lớp c mà mẫu mới lệch 0.5 bị trừ `0.5²/(2ε) ≈ 3.1·10⁷` điểm.
- `var_smoothing` là siêu tham số (mục 10): càng lớn thì chuông càng phẳng; ε → ∞ thì mật độ các lớp gần như bằng nhau và (nếu prior khác nhau) prior quyết định.
- ε do cột có phương sai lớn nhất quyết định. Cột lớn có phương sai 10⁴ thì ε = 10⁻⁵, lấn át một cột có phương sai 10⁻⁶. Khi đó hãy chuẩn hoá các cột (module 00, mục 1).

Test so `var_` với scikit-learn trên bộ wine: chỉ cộng `var_smoothing`, hay chia `n_c − 1`, đều FAIL.

### 4.4. Ví dụ số trọn vẹn

Phân loại quả từ khối lượng x₁ (đơn vị chục gam) và đường kính x₂ (cm). Chú ý thứ tự dòng: chanh đứng trước trong dữ liệu.

| i | x₁ | x₂ | nhãn |
|---|---|---|---|
| 1 | 6 | 5 | chanh |
| 2 | 8 | 7 | chanh |
| 3 | 13 | 7 | cam |
| 4 | 17 | 7 | cam |
| 5 | 13 | 9 | cam |
| 6 | 17 | 9 | cam |

**Huấn luyện.** `classes_ = ["cam", "chanh"]` (sắp theo chữ cái, không theo thứ tự xuất hiện), nên cam là k = 0.

```
cam   (k = 0): n_c = 4, prior 4/6;  μ = (15, 8);  x₁ lệch ±2 → σ²₁ = 4;  x₂ lệch ±1 → σ²₂ = 1
chanh (k = 1): n_c = 2, prior 2/6;  μ = (7, 6);   x₁ lệch ±1 → σ²₁ = 1;  x₂ lệch ±1 → σ²₂ = 1
phương sai cả cột (6 mẫu): x₁: 155/9 ≈ 17.22;  x₂: 17/9 ≈ 1.89
ε = 1e-9 × 155/9 ≈ 1.72·10⁻⁸   (quá nhỏ để thấy trong các số làm tròn dưới đây)

theta_ = [[15, 8],      var_ ≈ [[4, 1],      log_prior_ ≈ [−0.405, −1.099]
          [ 7, 6]]              [1, 1]]
```

**Dự đoán** quả mới `x = (10, 6.5)`:

| Số hạng | cam (k = 0) | chanh (k = 1) | cam − chanh |
|---|---|---|---|
| log prior | −0.405 | −1.099 | +0.693 |
| log N(x₁; μ, σ²) | −4.737 | −5.419 | +0.682 |
| log N(x₂; μ, σ²) | −2.044 | −1.044 | −1.000 |
| điểm s_c(x) | −7.186 | −7.561 | +0.375 |

(Tổng cộng từ số chưa làm tròn nên có thể lệch 0.001.)

Cam có điểm cao hơn → **cam**. Xác suất: với hai lớp, softmax chỉ phụ thuộc hiệu điểm, `P(cam | x) = 1/(1 + exp(−0.375)) ≈ 0.593`.

Đọc cột cuối như một cuộc "cộng bằng chứng":

- Khối lượng 10 cách trung bình chanh 3 đơn vị, cách trung bình cam 5 đơn vị, vậy mà nghiêng về cam: 5 đơn vị của cam là 2.5σ (σ = 2), còn 3 đơn vị của chanh là 3σ (σ = 1). Lợi thế này đủ bù phần cam bị trừ vì chuông rộng.
- Đường kính nghiêng về chanh.
- Bỏ prior thì tổng là `0.682 − 1.000 = −0.318`, kết quả đổi thành chanh.

### 4.5. Viết dạng ma trận

```
theta_ (K, d)     var_ (K, d)     log_prior_ (K,)     X (n, d)     S (n, K)

S[i, k] = log_prior_[k] + Σ_j [ −½ log(2π · var_[k, j]) − (X[i, j] − theta_[k, j])² / (2 · var_[k, j]) ]
```

- Tổng chạy theo đặc trưng j và bao **cả hai** số hạng.
- Giữ đủ `2π` trong `log(2π · var_)`. Bỏ nó thì mọi lớp cùng lệch một hằng số nên lớp dự đoán không đổi, nhưng `joint_log_likelihood` không còn là log `P(y = c) · Π_j N(x_j; μ_cj, σ²_cj)` như công thức trên và docstring ghi. Test của `GaussianNB` không so trực tiếp giá trị `joint_log_likelihood` nên không bắt lỗi này; nó lộ ra khi bạn so với `predict_joint_log_proba` của scikit-learn.
- Đừng bỏ `−½ log var_`: nó khác nhau giữa các lớp. Bỏ nó trong ví dụ trên thì hiệu điểm thành 1.068 thay vì 0.375.
- Hai ý tưởng vector hoá đều được: lặp qua K lớp, mỗi lượt tính một cột của S từ phép trừ `(n, d) − (d,)`; hoặc thêm một trục độ dài 1 để broadcasting tạo mảng ba chiều `n × K × d` (module 00, mục 6). Cả hai đều kết thúc bằng việc cộng theo trục đặc trưng.

**Bẫy shape.** Lấy `(n, d)` trừ thẳng `(K, d)` không phải là "mọi mẫu với mọi lớp". NumPy báo lỗi khi n khác K (và cả hai khác 1), nhưng khi `n = K` nó chạy **im lặng**: mẫu 0 chỉ được ghép với lớp 0, mẫu 1 chỉ với lớp 1, và kết quả sai. Khi tự thử, hãy dùng n khác K.

### 4.6. Hình và bẫy

Hình dưới vẽ `prior × mật độ` theo riêng khối lượng x₁: `h` là chanh (`N(7, 1)` nhân 1/3), `m` là cam (`N(15, 4)` nhân 2/3).

```
      |           hhh         |                  mmmmm
0.120 +          h   h        |                mm     mm
      |                       |               m         m
      |         h     h       |             mm           mm
      |        h       h      |            m               m
      |                       |           m                 m
0.060 +       h         h     |          m                   m
      |      h           h    |        mm                     mm
      |                       |       m                         m
      |     h             h   |     mm                           mm
      |   hh               hh | mmmm                               mmmm
0.000 +                       |
      ++-------+-------+-------+-------+-------+-------+-------+-------+> x1
       4       6       8       10      12      14      16      18      20
                              ^ ngưỡng 29/3 ≈ 9.667
```

Chỉ xét x₁, đường nào cao hơn thì lớp đó thắng. Cho hai biểu thức `log(prior × mật độ)` bằng nhau, rút gọn được `(x₁ − 15)² = 4(x₁ − 7)²`, nghiệm `x₁ = 29/3` hoặc `x₁ = −1`. Chanh thắng khi `−1 < x₁ < 29/3`, cam thắng bên ngoài. Có **hai** ngưỡng vì chuông cam rộng hơn nên đuôi trái cuối cùng cũng vượt chuông chanh (khối lượng âm vô nghĩa, nhưng toán là vậy).

Thêm hai bẫy của bài 1:

- Nếu `X` là số nguyên và bạn tạo trước mảng kết quả cùng kiểu rồi gán trung bình vào, phần lẻ bị cắt mất mà không báo lỗi. Mảng chứa trung bình, phương sai phải kiểu float.
- Đặc trưng lệch mạnh (thu nhập, số lượt truy cập) không giống hình chuông; thử `log(1 + x)` với x ≥ 0, hoặc dùng mô hình khác.

## 5. Multinomial Naive Bayes (bài 2)

### 5.1. Bag-of-words: biến văn bản thành số đếm

**Bag-of-words** ("túi từ"): lập **từ vựng** gồm d từ khác nhau xuất hiện trong tập train, rồi biểu diễn mỗi văn bản bằng vector `x` độ dài d, trong đó `x_j` là số lần từ j xuất hiện. Thứ tự từ bị bỏ đi: với từ vựng [họp, lịch, quà, trúng], văn bản "quà quà trúng" thành `x = [0, 0, 2, 1]`.

n văn bản cho ma trận đếm `X (n, d)`. Từ chưa từng gặp lúc train bị bỏ qua khi dự đoán. Trong scikit-learn, `CountVectorizer` làm việc này; mặc định nó đổi chữ hoa thành chữ thường, **bỏ các từ chỉ có một ký tự** (như "ở"), và sắp cột theo mã Unicode ("đ" đứng sau "z").

**TF-IDF** cân lại số đếm: từ xuất hiện ở nhiều văn bản bị giảm trọng số. Đưa vào Multinomial NB vẫn chạy và thường tốt, nhưng cách giải thích xác suất bên dưới chỉ còn gần đúng.

### 5.2. Mô hình đa thức

Mỗi lớp c có một "xúc xắc d mặt": `θ_cj ≥ 0` là xác suất một vị trí trong văn bản lớp c là từ j, với `Σ_j θ_cj = 1`. Giả định: các vị trí **độc lập** với nhau khi biết lớp, và dùng cùng một xúc xắc. Văn bản dài `m = Σ_j x_j` từ được tạo bằng cách gieo m lần. Xác suất nhận đúng bộ số đếm x là **phân phối đa thức** (multinomial):

```
P(x | y = c, độ dài m) = [ m! / (x_1! · x_2! · … · x_d!) ] · Π_j θ_cj^{x_j}
```

Thừa số đầu đếm số cách sắp thứ tự các từ; nó **không phụ thuộc lớp**. Ta cũng giả định phân bố độ dài m giống nhau ở mọi lớp. Cả hai vì thế không đổi argmax, bỏ đi được:

```
log P(x | y = c) = hằng số + Σ_j x_j log θ_cj
s_c(x)           = log P(y = c) + Σ_j x_j log θ_cj
```

Từ không xuất hiện (`x_j = 0`) không đóng góp gì. Lưu ý `θ_cj^{x_j}` là phần đóng góp của từ j vào tích, **không phải** `P(x_j | y = c)`: các số đếm có tổng bằng m nên không độc lập với nhau. "Độc lập" ở đây là giữa các vị trí trong văn bản.

### 5.3. Ước lượng θ và Laplace smoothing

```
N_cj = Σ_{i: y_i = c} X[i, j]          tổng số lần từ j xuất hiện trong các văn bản lớp c
N_c  = Σ_j N_cj                        tổng số lượt từ của lớp c
```

**Đừng nhầm `n_c` với `N_c`:**

| | Đếm cái gì | Dùng cho | Lớp "rác" ở mục 5.4 |
|---|---|---|---|
| `n_c` | số **văn bản** (số hàng) của lớp c | prior `n_c / n` | 2 |
| `N_c` | số **lượt từ** của lớp c | mẫu số của θ | 6 |

MLE chọn θ làm `Σ_j N_cj log θ_cj` lớn nhất với `Σ_j θ_cj = 1`. Theo chứng minh ở mục 4.2 (đặt `u_r` là `N_cj`), đáp án là `θ_cj = N_cj / N_c` (cần `N_c > 0`).

**Vì sao cần smoothing?** Nếu từ "khuyến mãi" chưa từng xuất hiện trong lớp "không spam" ở tập train, θ = 0 → log = −∞ → một từ duy nhất phủ quyết mọi bằng chứng khác. (Phủ quyết xảy ra khi văn bản mới **có chứa** từ đó.)

**Laplace (additive) smoothing** với hệ số α: giả vờ mỗi từ đã được thấy thêm α lần trong mỗi lớp.

```
θ_cj = (N_cj + α) / (N_c + α·d)
```

Mẫu số cộng `α·d` vì có d từ, mỗi từ thêm α; nhờ vậy `Σ_j θ_cj` vẫn bằng 1. α = 1 gọi là Laplace smoothing, `0 < α < 1` gọi là Lidstone smoothing.

- α > 0: mọi θ đều dương, kể cả lớp không có lượt từ nào (khi đó `θ = 1/d`).
- α = 0: trở về MLE, gặp `log 0` với từ chưa thấy.
- α → ∞: mọi θ tiến về `1/d` ở mọi lớp, nội dung không còn phân biệt được lớp, chỉ còn prior.
- α chỉ đi vào θ, prior vẫn là `n_c / n`. Chọn α trên dữ liệu giữ riêng từ train (mục 10).

### 5.4. Ví dụ số trọn vẹn

Năm văn bản, từ vựng d = 4:

| Văn bản | Nội dung | họp | lịch | quà | trúng | nhãn |
|---|---|---|---|---|---|---|
| 1 | quà quà trúng | 0 | 0 | 2 | 1 | rác |
| 2 | trúng quà lịch | 0 | 1 | 1 | 1 | rác |
| 3 | họp lịch | 1 | 1 | 0 | 0 | thường |
| 4 | họp họp lịch quà | 2 | 1 | 1 | 0 | thường |
| 5 | lịch họp | 1 | 1 | 0 | 0 | thường |

**Huấn luyện** với α = 1. `classes_ = ["rác", "thường"]`.

```
prior:    rác 2/5 = 0.4                      thường 3/5 = 0.6
N_cj:     rác    [0, 1, 3, 2],  N_c = 6      thường [4, 3, 1, 0],  N_c = 8
θ rác    = [1/10, 2/10, 4/10, 3/10]          (mẫu số 6 + 1·4 = 10)
θ thường = [5/12, 4/12, 2/12, 1/12]          (mẫu số 8 + 1·4 = 12)
feature_log_prob_ = log của hai hàng θ trên, shape (2, 4)
```

**Dự đoán** văn bản "họp quà trúng", `x = [1, 0, 1, 1]`:

```
s_rác    = log 0.4 + log(1/10) + log(4/10) + log(3/10)  ≈ −0.916 − 2.303 − 0.916 − 1.204 = −5.339
s_thường = log 0.6 + log(5/12) + log(2/12) + log(1/12)  ≈ −0.511 − 0.875 − 1.792 − 2.485 = −5.663
```

→ **rác**, với `P(rác | x) = 1/(1 + exp(−0.324)) ≈ 0.580`.

**Cùng văn bản đó với các α khác:**

| α | θ của "họp" trong lớp rác | P(rác \| x) | Dự đoán |
|---|---|---|---|
| 0 | 0 | không xác định (cả hai điểm bằng −∞) | vô nghĩa |
| 0.01 | 0.0017 | 0.701 | rác |
| 1 | 0.1 | 0.580 | rác |
| 100 | 0.2463 | 0.404 | thường |

Với α = 0, "họp" chưa từng có trong rác, "trúng" chưa từng có trong thường: cả hai lớp bị phủ quyết, `argmax` trả cột 0 chỉ do quy tắc hoà. Với α = 100, xác suất đã gần prior 0.4 và nhãn đổi thành "thường".

Tệ hơn, trong code `0 × (−∞)` cho `nan` chứ không phải 0: nhân ma trận với `log θ` có phần tử `−∞` thì một từ **không có** trong văn bản cũng làm hỏng điểm.

### 5.5. Viết dạng ma trận và bẫy

Vì `s_c` là tổng `x_j × log θ_cj`, mọi điểm tính được bằng một phép nhân ma trận (đúng như docstring):

```
feature_log_prob_ (K, d)  lưu log θ_cj      (không phải θ)
S = log_prior_ + X @ feature_log_prob_.T
shape: (K,) + (n, d) @ (d, K) = (n, K)      log_prior_ được broadcast vào từng hàng
```

- Quên `.T`: `(n, d) @ (K, d)` báo lỗi khi `d ≠ K`, nhưng chạy im lặng và sai khi `d = K`.
- Không cộng hệ số `m!/(x_1!…x_d!)` và không chuẩn hoá thành xác suất: test so `joint_log_likelihood` trực tiếp với giá trị chưa chuẩn hoá của scikit-learn (α = 0.5).
- Tự kiểm sau `fit`: mỗi hàng của `np.exp(feature_log_prob_)` có tổng bằng 1.

Hai bẫy về dữ liệu:

- Đặc trưng phải **không âm**: chuẩn hoá z-score tạo số âm, mô hình đa thức mất nghĩa (scikit-learn báo lỗi). `CountVectorizer` trả ma trận thưa (chỉ lưu ô khác 0), còn bài 2 nhận mảng NumPy thường.
- Khi các lớp lệch nhau nhiều, lớp nhỏ có `N_c` nhỏ nên từ chưa thấy nhận `α/(N_c + α·d)` lớn hơn so với ở lớp lớn. Complement NB (mục 6) giảm thiên lệch này.

## 6. Bernoulli NB và Complement NB (chỉ lý thuyết)

**Bernoulli NB** chỉ quan tâm từ **có hay không** xuất hiện, `x_j ∈ {0, 1}`. Với `q_cj = P(x_j = 1 | y = c)`:

```
P(x | y = c) = Π_j q_cj^{x_j} · (1 − q_cj)^{1 − x_j}
q_cj = (số văn bản lớp c có từ j + α) / (n_c + 2α)
```

Mẫu số dùng `n_c`, cộng `2α` vì mỗi đặc trưng có hai giá trị. Khác Multinomial, **vắng mặt** một từ cũng là bằng chứng (thừa số `1 − q_cj`).

**Complement NB** ước lượng θ cho lớp c từ các văn bản **không** thuộc lớp c, rồi chọn lớp mà "phần bù" của nó giải thích văn bản kém nhất. Mỗi ước lượng nhờ đó dùng nhiều dữ liệu hơn, đỡ thiệt cho lớp hiếm.

## 7. Naive Bayes so với logistic regression

**Cùng một dạng ranh giới.** Với hai lớp, gọi là 0 và 1, softmax của hai điểm rút gọn thành sigmoid của hiệu:

```
P(y = 1 | x) = exp(s_1) / (exp(s_0) + exp(s_1)) = 1 / (1 + exp(−(s_1 − s_0))) = σ(s_1 − s_0)
```

(`σ(z) = 1/(1 + e^{−z})` là hàm sigmoid, σ có đối số.) Với Multinomial NB:

```
s_1 − s_0 = b + wᵀx,     b = log[ P(y = 1) / P(y = 0) ],     w_j = log( θ_1j / θ_0j )
```

Đây đúng dạng `P(y = 1 | x) = σ(wᵀx + b)` của logistic regression (module 02, mục 2.1, 2.3): ranh giới là siêu phẳng. Với Gaussian NB, hiệu điểm còn số hạng `x_j²` với hệ số `1/(2σ²_0j) − 1/(2σ²_1j)`; hệ số này bằng 0 ở mọi j khi hai lớp có cùng phương sai (ranh giới thẳng), nếu không thì ranh giới bậc hai. Cả hai trường hợp đều không có số hạng tích giữa hai đặc trưng khác nhau.

**Khác ở cách tìm w.** Naive Bayes chỉ đếm và tính trung bình trong một lượt, mỗi đặc trưng tính riêng. Logistic regression tối ưu lặp (module 02, mục 4–5) và chỉnh các trọng số **cùng nhau**, nên hai đặc trưng trùng nhau sẽ chia bớt trọng số. Theo kinh nghiệm, khi ít dữ liệu Naive Bayes thường tốt hơn (logistic dễ overfit nếu không regularization); khi nhiều dữ liệu, logistic thường chính xác hơn vì Naive Bayes bị chặn bởi giả định sai.

**Cộng trùng bằng chứng.** Trong ví dụ quả ở mục 4.4, giả sử khối lượng được ghi thành hai cột (chục gam và gam). Đổi đơn vị chỉ cộng cùng một hằng số vào log mật độ của mọi lớp, nên mỗi cột đóng góp đúng `+0.682` (bỏ qua ε). Không có thông tin mới nhưng hiệu điểm thành `0.693 + 2×0.682 − 1.000 = 1.057`, `P(cam | x)` tăng từ 0.593 lên 0.742; ghi năm cột thì lên 0.957.

Vì vậy xác suất của Naive Bayes thường **hiệu chỉnh kém** (calibration kém: trong các mẫu được đoán 0.95, tỉ lệ đúng thật có thể thấp hơn nhiều), dù nhãn chọn ra vẫn có thể đúng. Văn bản dài, lặp từ cũng đẩy xác suất sát 0 hoặc 1.

## 8. Khi nào dùng, khi nào không

**Nên dùng khi** cần baseline nhanh cho phân loại văn bản (lọc spam, phân loại chủ đề); ít dữ liệu so với số đặc trưng (số chiều cao không thành vấn đề); cần huấn luyện cực nhanh (một lượt qua dữ liệu) hoặc cập nhật dần, vì chỉ việc cộng thêm số đếm, tổng (scikit-learn có `partial_fit`).

**Không nên dùng khi:**

- Cần xác suất đáng tin (ví dụ để chọn ngưỡng theo chi phí) mà đặc trưng tương quan mạnh.
- Nhãn phụ thuộc vào **tương tác** giữa đặc trưng. Ví dụ XOR: lớp 0 là hai điểm (0,0), (1,1); lớp 1 là (0,1), (1,0). Xét riêng từng đặc trưng, hai lớp giống hệt nhau, nên Naive Bayes cho hai lớp điểm bằng nhau ở mọi mẫu.

## 9. Lỗi hay gặp

| Lỗi | Hậu quả | Cách tránh |
|---|---|---|
| `predict` trả vị trí cột | sai khi nhãn là chuỗi hoặc không phải 0…K−1 | tra `classes_` (mục 3.3) |
| `fit` quên `return self` | nhận `None`, `AttributeError` | `return self` |
| Phương sai chia `n_c − 1`, hoặc ε sai | `var_` lệch scikit-learn | mục 4.2, 4.3 |
| Nhầm `n_c` với `N_c` | prior hoặc θ sai | `n_c` đếm văn bản, `N_c` đếm từ |
| α = 0 | điểm `−∞` hoặc `nan` | α > 0 |
| Có `NaN` trong X | điểm thành `nan` (scikit-learn báo lỗi) | điền khuyết trước (module 00b) |
| Lập từ vựng trên cả train lẫn test | rò rỉ thông tin từ test | đặt `CountVectorizer` trong `Pipeline` |

## 10. scikit-learn

Tên thuộc tính không hoàn toàn giống bài tập: `GaussianNB` của scikit-learn có `theta_`, `var_`, `epsilon_` và `class_prior_` (prior, chưa lấy log); `MultinomialNB` có `feature_log_prob_` và `class_log_prior_`.

**Cross-validation (CV):** chia train thành vài phần bằng nhau (mỗi phần là một **fold**), ví dụ 5; lần lượt fit trên 4 fold, chấm trên fold còn lại, lấy điểm trung bình. `GridSearchCV` làm vậy cho từng giá trị siêu tham số, chọn giá trị tốt nhất rồi fit lại trên toàn bộ train. Tập test chỉ dùng một lần ở cuối.

Gaussian NB gần như không đổi dự đoán khi đổi đơn vị đo (chỉ ε bị ảnh hưởng), nên ở đây không cần chuẩn hoá:

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB

features, species = load_iris(return_X_y=True)
F_train, F_test, s_train, s_test = train_test_split(
    features, species, test_size=0.25, stratify=species, random_state=0)
search = GridSearchCV(GaussianNB(), {"var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}, cv=5)
search.fit(F_train, s_train)                       # chọn var_smoothing chỉ bằng train
print(search.best_params_, "accuracy test:", round(search.score(F_test, s_test), 3))
```

Multinomial NB cho văn bản tự sinh. `CountVectorizer` nằm trong pipeline nên từ vựng chỉ học từ phần đang train:

```python
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
ads = ["quà", "trúng", "miễn", "phí", "khuyến", "mãi"]
work = ["họp", "lịch", "báo", "cáo", "dự", "án"]
common = ["bạn", "hôm", "nay", "vui", "lòng", "xem"]

def make_doc(topic):
    words = list(rng.choice(topic, 3)) + list(rng.choice(common, 4)) + list(rng.choice(ads + work, 2))
    return " ".join(words)

texts = [make_doc(ads) for _ in range(100)] + [make_doc(work) for _ in range(100)]
labels = ["rác"] * 100 + ["thường"] * 100
t_train, t_test, l_train, l_test = train_test_split(
    texts, labels, test_size=0.25, stratify=labels, random_state=0)

spam = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
grid = GridSearchCV(spam, {"multinomialnb__alpha": [0.01, 0.1, 0.5, 1.0, 2.0]}, cv=5)
grid.fit(t_train, l_train)                         # α > 0 để không gặp log 0
print(grid.best_params_, "accuracy test:", round(grid.score(t_test, l_test), 3))
new_mail = ["bạn trúng quà miễn phí"]
print(grid.best_estimator_.classes_, grid.predict_proba(new_mail).round(3), grid.predict(new_mail))
```

`multinomialnb__alpha` nghĩa là tham số `alpha` của bước tên `multinomialnb` trong pipeline (hai dấu gạch dưới).

---

## Câu hỏi ôn tập

1. Vì sao gọi là "naive"? Giả định đó sai thì mô hình còn dùng được không?
2. Vì sao cộng log thay vì nhân xác suất?
3. α = 0 trong Multinomial NB gây ra vấn đề gì?
4. Naive Bayes là generative hay discriminative? Hệ quả thực tế?

<details><summary>Đáp án</summary>

1. Vì giả định đặc trưng độc lập có điều kiện theo lớp. Thực tế thường sai (các từ tương quan), nhưng argmax vẫn thường đúng vì chỉ cần lớp đúng có điểm cao nhất, không cần xác suất chính xác.
2. Tránh underflow số thực và biến tích thành tổng (nhanh, ổn định).
3. Từ chưa thấy trong lớp c ở train cho θ = 0 → log P = −∞ → lớp c bị loại hoàn toàn bất kể bằng chứng khác.
4. Generative. Có thể sinh dữ liệu, xử lý thiếu đặc trưng tự nhiên, học tốt với ít dữ liệu; nhưng khi dữ liệu nhiều, mô hình discriminative (logistic) thường chính xác hơn.
</details>

<details><summary>Chú thích cho đáp án 3 và 4 (đọc sau khi đã tự trả lời)</summary>

- Câu 3: lớp c bị loại khi văn bản mới chứa từ đó; trong code còn có thể ra `nan` (mục 5.4).
- Câu 4: xử lý thiếu đặc trưng là tính chất của mô hình xác suất (bỏ thừa số bị thiếu, vì `P(x_j | y = c)` cộng hay tích phân theo `x_j` bằng 1). Code bài tập và scikit-learn không tự làm khi gặp `NaN`.
</details>

## Bài tính tay

Dữ liệu email (đếm từ "free", "money", "meeting"):

| Email | free | money | meeting | Lớp |
|---|---|---|---|---|
| 1 | 2 | 1 | 0 | spam |
| 2 | 1 | 2 | 0 | spam |
| 3 | 0 | 0 | 2 | ham |
| 4 | 0 | 1 | 1 | ham |

**B1.** Với α = 1, tính θ cho từng lớp.

**B2.** Email mới: free=1, money=0, meeting=1. Phân loại (prior đều 0.5).

<details><summary>Đáp án</summary>

**B1.** Spam: N = [3, 3, 0], tổng 6 → θ = [(3+1)/9, (3+1)/9, (0+1)/9] = [4/9, 4/9, 1/9].
Ham: N = [0, 1, 3], tổng 4 → θ = [1/7, 2/7, 4/7].

**B2.** Spam: log 0.5 + log(4/9) + log(1/9) = −0.693 − 0.811 − 2.197 = −3.701.
Ham: log 0.5 + log(1/7) + log(4/7) = −0.693 − 1.946 − 0.560 = −3.199.
Ham lớn hơn → **ham**.
</details>

**B3.** Một đặc trưng. Lớp "a" có x = 1, 3; lớp "b" có x = 6, 10. Dùng Gaussian NB với prior lấy từ dữ liệu và `var_smoothing = 0`: tính μ, σ² mỗi lớp, phân loại x = 4 và tính `P(a | x = 4)`.

<details><summary>Đáp án B3</summary>

**B3.** Prior mỗi lớp 0.5. Lớp a: μ = 2, σ² = 1. Lớp b: μ = 8, σ² = 4.
s_a = log 0.5 − ½ log(2π·1) − (4−2)²/2 ≈ −0.693 − 0.919 − 2 = −3.612.
s_b = log 0.5 − ½ log(2π·4) − (4−8)²/8 ≈ −0.693 − 1.612 − 2 = −4.305.
→ **a**. Hiệu `s_a − s_b = log 2`, nên P(a) = 2/(2+1) = 2/3. Điểm x = 4 cách cả hai trung bình đúng 2 độ lệch chuẩn; toàn bộ khác biệt đến từ độ rộng của chuông.</details>

## Bài tập lập trình (`exercises.py`)

| Bài | Hàm/Lớp | Ý chính | Đọc mục |
|---|---|---|---|
| 1 | `GaussianNB.fit` | `classes_`, `log_prior_`, `theta_` là trung bình, `var_` chia n_c rồi cộng ε; trả về `self` | 3.3, 3.5, 4.2, 4.3, 4.6 |
| 1 | `GaussianNB.joint_log_likelihood` | `(n, K)` = log prior + tổng log mật độ Gauss | 3.1, 3.3, 4.1, 4.5 |
| 1 | `GaussianNB.predict` | trả nhãn trong `classes_`, kể cả nhãn chuỗi | 3.3 |
| 2 | `MultinomialNB.fit` | `classes_`, `log_prior_`, `feature_log_prob_` `(K, d)` với Laplace smoothing; trả về `self` | 3.3, 3.5, 5.3, 5.4, 5.5 |
| 2 | `MultinomialNB.joint_log_likelihood` | `log_prior_ + X @ feature_log_prob_.T`, không chuẩn hoá | 3.3, 5.2, 5.5 |
| 2 | `MultinomialNB.predict` | như bài 1 | 3.3 |

Chấm bài: `python run.py 04`.
