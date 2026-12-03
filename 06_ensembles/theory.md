# 06 — Ensemble: Bagging, Random Forest, AdaBoost, Gradient Boosting

## Học xong module này bạn làm được gì

- Giải thích vì sao ghép nhiều mô hình lại tốt hơn một mô hình, dẫn được công thức phương sai của trung bình `ρσ² + (1−ρ)σ²/B` và đọc được hai số hạng của nó.
- Lấy mẫu bootstrap, giải thích con số 63.2% và dùng các mẫu out-of-bag để đánh giá mô hình mà không cần tập validation.
- Cài Random Forest phân loại trên cây của scikit-learn: chọn ngẫu nhiên đặc trưng, trung bình xác suất đủ K cột, tính `oob_score_`.
- Chạy tay AdaBoost vài vòng (lỗi có trọng số, hệ số α, cập nhật trọng số) và Gradient Boosting cho hồi quy (F₀, phần dư, learning rate).
- Biết khi nào dùng Random Forest, khi nào dùng boosting; làm hết 4 bài trong `exercises.py`.

## Cần biết trước

- Cây quyết định ở module 05: cách cây chọn phép chia, độ sâu, overfit (mục 7), cây hồi quy và trọng số mẫu (mục 8). Module này **không** dạy lại cây; bài tập dùng thẳng cây của scikit-learn.
- NumPy: `shape`, mặt nạ boolean, fancy indexing, `axis` (module 00, mục 6).
- Xác suất: kỳ vọng, phương sai, hiệp phương sai (module 00, mục 5); bias–variance (module 00, mục 1).
- Toán phổ thông: luỹ thừa, logarit tự nhiên `ln`, đạo hàm của hàm một biến.

## Bảng ký hiệu

| Ký hiệu | Nghĩa | Shape | Trong code |
|---|---|---|---|
| `n`, `d` | số mẫu, số đặc trưng | số | `len(X)`, `X.shape[1]` |
| `i`, `j` | chỉ số mẫu (hàng), chỉ số đặc trưng (cột); code đếm từ 0, mỗi ví dụ tính tay ghi rõ đếm mẫu từ 0 hay từ 1 | số | |
| `X`, `y` | ma trận đặc trưng; nhãn | `(n, d)`; `(n,)` | `X`, `y` |
| `x`, `xᵢ` | một mẫu bất kỳ; mẫu thứ i (hàng i của X) | `(d,)` | `X[i]` |
| `K`, `k` | số lớp; chỉ số một lớp (Random Forest dùng nhãn `0, 1, …, K−1`) | số | |
| `B`, `s` | số mô hình trong bagging/Random Forest; chỉ số một mô hình `s = 1..B` | số | `n_estimators` |
| `T`, `t` | số vòng AdaBoost; chỉ số vòng `t = 1..T` | số | `n_estimators` |
| `M`, `m` | số vòng Gradient Boosting; chỉ số vòng `m = 1..M` | số | `n_estimators` |
| `h_t`, `h_m` | mô hình yếu (một cây) học ở vòng t hoặc m; `h_t(x)` là dự đoán của nó tại x | | phần tử của `stumps_`, `trees_` |
| `F(x)` | mô hình tổng sau khi cộng dồn các cây; `F_m` là F sau m vòng, `F₀` là giá trị khởi tạo | số tại mỗi x | `decision_function`, `predict` |
| `wᵢ` | trọng số của mẫu i trong AdaBoost, `Σᵢ wᵢ = 1` (không phải vector tham số w của module 01, 02) | `(n,)` | `sample_weight` |
| `ε_t` | lỗi có trọng số của `h_t` | số | |
| `α_t` | hệ số ("tiếng nói") của `h_t` trong AdaBoost (không phải hệ số regularization α của module 01) | số | phần tử của `alphas_` |
| `η` | learning rate (shrinkage) của Gradient Boosting | số | `learning_rate` |
| `rᵢ` | pseudo-residual của mẫu i trong Gradient Boosting; cả vector là `r` | số; `r`: `(n,)` | |
| `σ²`, `ρ` | phương sai dự đoán của một mô hình tại một điểm; hệ số tương quan giữa dự đoán của hai mô hình | số | |
| `1[A]` | hàm chỉ báo: bằng 1 nếu mệnh đề A đúng, 0 nếu sai | số | `(A).astype(int)` |
| `sign(z)` | dấu của z: +1 nếu z > 0, −1 nếu z < 0; bài 3 quy ước `sign(0) = +1` | số | |
| `ln`, `e` | logarit tự nhiên; `e ≈ 2.718`, `ln e = 1` | | `np.log`, `np.exp` |

Chữ `w` ở module này luôn là trọng số mẫu; chữ `σ` chỉ dùng cho độ lệch chuẩn (σ² là phương sai), không dùng cho hàm sigmoid.

## Mục lục

1. Vì sao ghép nhiều mô hình
2. Bootstrap và out-of-bag
3. Bagging
4. Random Forest
5. AdaBoost
6. Gradient Boosting cho hồi quy
7. Stacking và Voting
8. So sánh và khi nào dùng
9. Lỗi hay gặp
10. scikit-learn

Cuối file: câu hỏi ôn tập, bài tính tay, bảng bài tập lập trình.

---

## 1. Vì sao ghép nhiều mô hình

### 1.1. Ý tưởng chung

Kết hợp nhiều mô hình yếu thành một mô hình mạnh.

Một **ensemble** (mô hình tổ hợp) gồm nhiều mô hình con, thường là cây quyết định, rồi gộp dự đoán của chúng lại: bỏ phiếu (phân loại) hoặc lấy trung bình, tổng có trọng số (hồi quy và điểm số). Mô hình con riêng lẻ có thể kém; điều kiện để ghép có ích là **chúng sai theo những cách khác nhau**.

**Ví dụ bỏ phiếu.** Ba mô hình phân loại nhị phân, mỗi mô hình đúng với xác suất 0.7, và (giả định mạnh) sai **độc lập** với nhau. Bỏ phiếu đa số đúng khi ít nhất 2 trong 3 mô hình đúng:

```
P(đúng) = P(3 đúng) + P(đúng 2) = 0.7³ + 3 · 0.7² · 0.3 = 0.343 + 0.441 = 0.784
```

Hệ số 3 là số cách chọn mô hình sai trong ba mô hình. Tăng số mô hình độc lập thì bỏ phiếu càng chắc: 5 mô hình cho 0.837, 11 mô hình cho 0.922. Hai điều kiện đi kèm:

- Mỗi mô hình phải **tốt hơn đoán bừa** (ở đây xác suất đúng lớn hơn 0.5). Nếu mỗi mô hình chỉ đúng 0.3 thì bỏ phiếu 3 mô hình còn tệ hơn: `0.3³ + 3·0.3²·0.7 = 0.216`.
- Các mô hình phải sai **khác nhau**. Ba bản sao y hệt của cùng một mô hình bỏ phiếu ra đúng câu trả lời của một mô hình, vẫn 0.7.

Thực tế, các mô hình học trên cùng một tập dữ liệu không bao giờ độc lập hoàn toàn. Mục 1.2 đo đúng mức "giống nhau" đó.

### 1.2. Phương sai của trung bình: dẫn công thức `ρσ² + (1−ρ)σ²/B`

> **Nhắc lại — phương sai, hiệp phương sai** (chi tiết: module 00, mục 5). Với biến ngẫu nhiên Z, `Var(Z) = E[(Z − E[Z])²]`. Hiệp phương sai `Cov(Z, Z') = E[(Z − E[Z])(Z' − E[Z'])]`, và `Cov(Z, Z) = Var(Z)`. Hệ số tương quan `ρ = Cov(Z, Z') / √(Var(Z)·Var(Z'))` nằm trong [−1, 1]. Hai quy tắc dùng bên dưới: `Var(cZ) = c²·Var(Z)` với hằng số c, và `Var(Σ Z_s) = Σ_s Σ_s' Cov(Z_s, Z_s')` (cộng mọi cặp, kể cả cặp s = s').

Cố định một điểm x. Gọi `Z_s` là dự đoán tại x của mô hình thứ s, `s = 1..B`. `Z_s` là biến ngẫu nhiên vì nó phụ thuộc vào dữ liệu train và phần ngẫu nhiên khi huấn luyện (mẫu bootstrap, đặc trưng được chọn). Giả định đơn giản hoá: mọi `Z_s` có cùng phương sai σ², và mọi cặp khác nhau có cùng hệ số tương quan ρ, tức `Cov(Z_s, Z_s') = ρσ²` khi `s ≠ s'`.

**Bước 1 — viết phương sai của trung bình.** Ensemble dự đoán `Z̄ = (1/B) Σ_s Z_s`:

```
Var(Z̄) = (1/B²) · Var(Σ_s Z_s) = (1/B²) · Σ_s Σ_s' Cov(Z_s, Z_s')
```

**Bước 2 — đếm các cặp.** Trong B² cặp (s, s') có B cặp với `s = s'` (mỗi cặp góp σ²) và `B² − B = B(B−1)` cặp với `s ≠ s'` (mỗi cặp góp ρσ²):

```
Var(Z̄) = (1/B²) · [ B·σ² + B(B−1)·ρσ² ]
       = σ²/B + (B−1)ρσ²/B
       = ρσ² + (1−ρ)σ²/B          (vì (B−1)/B = 1 − 1/B)
```

Vì sao hiệu quả? Trung bình B biến ngẫu nhiên có phương sai σ², tương quan ρ: `Var = ρσ² + (1−ρ)σ²/B`. Tăng B làm giảm số hạng thứ hai; giảm tương quan ρ giữa các cây giảm số hạng đầu.

Với σ² = 1:

| ρ | B = 1 | B = 10 | B = 100 | B → ∞ |
|---|---|---|---|---|
| 0 | 1 | 0.1 | 0.01 | 0 |
| 0.3 | 1 | 0.37 | 0.307 | 0.3 |
| 0.7 | 1 | 0.73 | 0.703 | 0.7 |

Ba điều rút ra:

- Thêm mô hình chỉ đẩy phương sai xuống tới **sàn ρσ²**; sau vài chục, vài trăm mô hình thì gần như không giảm nữa. Muốn hạ sàn phải giảm ρ: đó là lý do Random Forest chọn ngẫu nhiên đặc trưng (mục 4.1).
- Lấy trung bình **không đổi kỳ vọng**: `E[Z̄] = E[Z_s]`. Nên bias (độ chệch) của ensemble bằng bias của một mô hình con; trung bình chỉ giảm phương sai.
- Công thức đơn giản hoá (thực tế mỗi cặp có ρ riêng), nhưng ý chính vẫn giữ: mô hình con càng giống nhau, ghép càng ít lợi. Các cây học trên cùng dữ liệu thường có ρ > 0. (Với B ≥ 2, ρ âm chỉ có thể tới `−1/(B−1)`, vì phương sai không âm.)

### 1.3. Hai họ: bagging giảm variance, boosting giảm bias

> **Nhắc lại — bias, variance** (chi tiết: module 00, mục 1). Lặp lại việc lấy dữ liệu và huấn luyện nhiều lần: **bias** là độ lệch của dự đoán trung bình so với hàm thật, **variance** là mức dự đoán dao động giữa các lần. Với loss bình phương, sai số kỳ vọng = bias² + variance + nhiễu.

Có hai cách làm các mô hình con "sai khác nhau":

| | Bagging / Random Forest | Boosting |
|---|---|---|
| Huấn luyện | Song song, độc lập | Tuần tự, mô hình sau sửa lỗi mô hình trước |
| Mô hình gốc | Cây sâu (bias thấp, variance cao) | Cây nông / stump (bias cao, variance thấp) |
| Giảm chủ yếu | **Variance** | **Bias** |
| Nhạy nhiễu | Ít | Nhiều hơn (cố khớp cả điểm nhiễu) |

**Stump** (gốc cây) là cây chỉ có một câu hỏi, tức `max_depth=1` (module 05, mục 8).

**Mô phỏng để thấy bằng số.** Hàm thật `f(x) = sin(3x)`, nhiễu chuẩn độ lệch 0.3 (phương sai nhiễu 0.09). Dùng `np.random.default_rng(0)`, lặp 100 lần: lấy 60 điểm x ngẫu nhiên đều trên [−1, 1], huấn luyện bốn mô hình của scikit-learn (`random_state=0`; bagging là `RandomForestRegressor` với `max_features=None`), dự đoán trên 50 điểm cách đều trong [−0.9, 0.9]; rồi tính bias² và variance trung bình trên 50 điểm đó, như mô phỏng ở module 01, mục 7:

| Mô hình | bias² | variance | bias² + variance + nhiễu (0.09) |
|---|---|---|---|
| một cây sâu (không giới hạn độ sâu) | 0.0009 | 0.0919 | 0.1828 |
| bagging 100 cây sâu | 0.0005 | 0.0428 | 0.1333 |
| một stump | 0.0460 | 0.0445 | 0.1805 |
| Gradient Boosting 100 stump, η = 0.1 | 0.0060 | 0.0184 | 0.1144 |

(Cột cuối cộng từ số chưa làm tròn, có thể lệch 0.0001 so với cộng tay.)

- Bagging giữ bias gần 0 của cây sâu và cắt variance còn chưa tới một nửa; variance không về 0 vì các cây tương quan với nhau (sàn ρσ², mục 1.2).
- Boosting bắt đầu từ stump có bias lớn (một bậc thang không vẽ nổi hình sin) và hạ bias khoảng 8 lần. Ở đây variance cũng giảm vì tổng 100 stump nhỏ mượt hơn một stump, nhưng không phải lúc nào cũng vậy: quá nhiều vòng thì variance tăng lại (mục 6.6).

## 2. Bootstrap và out-of-bag (bài 1)

### 2.1. Lấy mẫu có hoàn lại

Bagging cần nhiều tập train "hơi khác nhau" mà chỉ có một tập dữ liệu. **Bootstrap** tạo một tập như vậy bằng cách rút n lần, mỗi lần chọn ngẫu nhiên đều một trong n mẫu, **có hoàn lại** (mẫu đã rút vẫn có thể rút tiếp). Kết quả là n chỉ số trong `0..n−1`, có chỉ số lặp, có chỉ số vắng mặt.

**Ví dụ một lần rút với n = 6** (chỉ số đếm từ 0 như trong code):

```
idx      = [3, 0, 3, 5, 1, 3]       mẫu 3 được rút ba lần
có mặt   = {0, 1, 3, 5}             4 mẫu khác nhau (4/6 ≈ 67%)
vắng mặt = {2, 4}                   đây là các mẫu out-of-bag
oob_mask = [False, False, True, False, True, False]
```

Mẫu bị rút nhiều lần được cây "nhìn" nhiều lần, giống như có trọng số lớn hơn. Các mẫu **vắng mặt** gọi là **out-of-bag** (OOB, "ngoài túi"): cây học trên `idx` chưa từng thấy chúng, nên chúng là dữ liệu mới đối với cây đó.

### 2.2. Vì sao khoảng 63.2% mẫu có mặt

Mỗi mẫu bootstrap chứa khoảng **63.2%** mẫu duy nhất (`1 − (1 − 1/n)^n → 1 − 1/e`). 36.8% còn lại là **out-of-bag (OOB)** → đánh giá miễn phí, không cần tập validation.

Dẫn từng bước cho một mẫu i cố định:

1. Một lần rút chọn đúng mẫu i với xác suất `1/n`, nên **không** chọn i với xác suất `1 − 1/n`.
2. n lần rút độc lập với nhau, nên xác suất i **không bao giờ** được chọn là tích: `(1 − 1/n)^n`.
3. Khi n lớn, `(1 − 1/n)^n` tiến tới `1/e ≈ 0.3679` (giới hạn quen thuộc `(1 + a/n)^n → e^a` với a = −1; chấp nhận không chứng minh).

| n | 2 | 3 | 5 | 10 | 100 | 10000 |
|---|---|---|---|---|---|---|
| P(i là OOB) = (1 − 1/n)^n | 0.2500 | 0.2963 | 0.3277 | 0.3487 | 0.3660 | 0.3679 |

Xác suất này tăng dần theo n về 1/e, nên với mọi n hữu hạn nó **nhỏ hơn** 0.3679 một chút. Do tính chất cộng của kỳ vọng, số mẫu OOB **trung bình** là `n·(1 − 1/n)^n`; từng lần rút cụ thể thì dao động quanh con số đó (ví dụ ở mục 2.1 có 2/6 ≈ 33%, sát giá trị trung bình 0.3349 với n = 6).

### 2.3. Quy ước bài 1 (`bootstrap_sample`)

- Docstring cho sẵn cách rút: `rng.integers(0, n, n)` trả về mảng n số nguyên, mỗi số đều trong `0..n−1` (cận trên `n` **không** được lấy). `rng` là một `np.random.Generator` do người gọi truyền vào; không tự tạo `rng` mới trong hàm, để cả Random Forest dùng chung một dòng số ngẫu nhiên.
- Trả về bộ hai `(idx, oob_mask)`: `idx` shape `(n,)`; `oob_mask` là mảng **boolean** shape `(n,)`, `oob_mask[i] = True` khi và chỉ khi i **không** xuất hiện trong `idx`.
- Test so `oob_mask` với một cách tính độc lập trên n = 10000 và kiểm tỉ lệ OOB nằm trong khoảng `0.368 ± 0.02`.

Công cụ: module 00, mục 6.

Ví dụ trên n = 1000 (chỉ đếm số chỉ số khác nhau, không dựng `oob_mask`):

```python
import numpy as np

rng = np.random.default_rng(42)
draws = rng.integers(0, 1000, 1000)
print(np.unique(draws).size / 1000)   # tỉ lệ mẫu có mặt, quanh 0.632
```

Tỉ lệ mẫu **có mặt** quanh `1 − 0.368 = 0.632`, nên tỉ lệ OOB quanh 0.368, khớp bảng ở trên.

## 3. Bagging

**Bagging** (Bootstrap Aggregating, "gộp các mô hình học trên bootstrap"):

1. Lặp B lần: lấy **mẫu bootstrap** (n mẫu có hoàn lại), huấn luyện một mô hình.
2. Dự đoán: bỏ phiếu (phân loại) / trung bình (hồi quy).

Các mô hình học độc lập, nên huấn luyện song song được. Mỗi mô hình thấy một tập train hơi khác (thiếu khoảng 37% mẫu, lặp một số mẫu khác), nên chúng sai hơi khác nhau, và lấy trung bình làm giảm variance theo mục 1.2.

### 3.1. Bỏ phiếu cứng và trung bình xác suất

Với phân loại có hai cách gộp:

- **Bỏ phiếu cứng** (hard voting): mỗi cây nói một nhãn, chọn nhãn được nhiều phiếu nhất.
- **Trung bình xác suất** (soft voting): mỗi cây cho một vector xác suất theo lớp (với cây, đó là tỉ lệ các lớp trong lá mà mẫu rơi vào), lấy trung bình các vector rồi chọn lớp có xác suất trung bình lớn nhất.

Hai cách có thể cho kết quả khác nhau. Ba cây, hai lớp, xác suất `[P(lớp 0), P(lớp 1)]` tại một điểm:

```
cây 1: [0.90, 0.10]  → phiếu 0
cây 2: [0.40, 0.60]  → phiếu 1
cây 3: [0.45, 0.55]  → phiếu 1
bỏ phiếu cứng:    2 phiếu cho lớp 1  → lớp 1
trung bình:       [0.583, 0.417]    → lớp 0
```

Cây 1 rất chắc chắn, hai cây kia chỉ hơi nghiêng về lớp 1; trung bình xác suất giữ được thông tin "mức chắc chắn" đó. Random Forest của scikit-learn và bài 2 dùng **trung bình xác suất**. Khi cây mọc hết cỡ (mọi lá thuần), xác suất của mỗi cây chỉ là 0 hoặc 1, và hai cách trùng nhau.

### 3.2. Vì sao bagging dùng cây sâu

Bagging chỉ giảm variance, giữ nguyên bias (mục 1.2). Vậy mô hình con nên có **bias thấp, variance cao**: cây sâu, không cắt tỉa, đúng loại mô hình "học thuộc" mà module 05, mục 7 cảnh báo. Bagging stump thì vô ích: mỗi stump đã có bias lớn, trung bình 100 stump vẫn là một mô hình đơn giản như thế.

Bagging cũng ít giúp mô hình **ổn định** như linear regression: đổi vài mẫu thì mô hình gần như không đổi, các mô hình con gần trùng nhau (ρ gần 1).

## 4. Random Forest (bài 2)

### 4.1. Chọn ngẫu nhiên đặc trưng ở mỗi node

Bagging cây + **tại mỗi node chỉ xét ngẫu nhiên `max_features` đặc trưng** (mặc định √d cho phân loại). Mục đích: giảm tương quan ρ giữa các cây (nếu có một đặc trưng rất mạnh, mọi cây bagging đều chia nó đầu tiên).

Cụ thể: khi tìm phép chia ở **mỗi** node (không phải một lần cho cả cây), cây rút ngẫu nhiên một tập con gồm `max_features` đặc trưng, không lặp, và chỉ tìm ngưỡng tốt nhất trên các đặc trưng đó (cách tìm ngưỡng như module 05, mục 4). Trong scikit-learn, `max_features="sqrt"` nghĩa là `max(1, int(√d))` đặc trưng (làm tròn xuống), `max_features=None` nghĩa là xét đủ d đặc trưng, tức bagging thuần.

**Ví dụ: một đặc trưng áp đảo.** 300 mẫu, 9 đặc trưng chuẩn ngẫu nhiên, nhãn gần như chỉ phụ thuộc đặc trưng 0. Huấn luyện 300 cây bằng `RandomForestClassifier` của scikit-learn (`random_state=0`), đếm tỉ lệ cây chọn đặc trưng 0 ở gốc:

| `max_features` | Số đặc trưng xét ở mỗi node | Tỉ lệ cây có gốc là đặc trưng 0 |
|---|---|---|
| `None` (bagging) | 9 | 100% |
| `"sqrt"` | 3 | 29.7% |

Với `"sqrt"`, đặc trưng 0 chỉ có mặt trong tập ứng viên ở gốc với xác suất `1 − C(8,3)/C(9,3) = 1 − 56/84 = 1/3` (`C(9,3)` là số cách chọn 3 đặc trưng trong 9, `C(8,3)` là số cách chọn 3 mà không có đặc trưng 0); con số 29.7% dao động quanh 1/3. Hai phần ba số cây buộc phải bắt đầu bằng một đặc trưng khác, nên cấu trúc các cây khác nhau hẳn, ρ giảm.

Cái giá: mỗi cây kém hơn một chút (có node không được xét đặc trưng tốt nhất), nhưng ρ giảm đủ nhiều thì rừng vẫn tốt hơn (mục 1.2). `max_features` nhỏ thì ρ nhỏ nhưng từng cây yếu; chọn nó bằng validation hoặc OOB (mục 4.4).

### 4.2. Thuật toán và quy ước của bài 2

Docstring bài 2 mô tả đủ các bước của `fit`. Những điểm dễ sai:

- **Một nguồn ngẫu nhiên cho cả rừng.** Tạo một `np.random.default_rng(self.seed)` lúc đầu `fit` và dùng nó cho mọi lần bootstrap (bài 1). Cùng `seed` thì cùng một rừng.
- **`random_state` riêng cho từng cây.** Cây của scikit-learn có phần ngẫu nhiên riêng (chọn tập đặc trưng ở mỗi node). Để `random_state=None` thì không tái lập được; đưa **cùng một** hằng số cho mọi cây thì các cây dùng cùng một dãy số ngẫu nhiên, chẳng hạn tập đặc trưng xét ở gốc giống hệt nhau ở mọi cây, ρ tăng. Vì vậy mỗi cây nhận một số nguyên mới rút từ `rng` (scikit-learn chỉ nhận số nguyên từ `0` tới `2³² − 1`). Kết quả cụ thể phụ thuộc thứ tự lấy số từ `rng`; test chỉ kiểm tính chất, không so từng con số.
- **Cây học trên mẫu bootstrap**, tức các hàng `idx` của X và y, không phải cả tập. Truyền `max_features` và `max_depth` của rừng vào từng cây.
- **`self.trees_` là list các `DecisionTreeClassifier` của scikit-learn đã fit**, lưu thẳng, không bọc trong tuple hay lớp khác: test đọc `tree_.feature[0]`, `tree_.threshold[0]` (đặc trưng và ngưỡng ở gốc), `classes_` và gọi `predict` trên từng phần tử.
- `fit(X, y)` phải `return self`: test gọi nối chuỗi `RandomForestClassifier(...).fit(X, y).predict(X)`; thiếu dòng này thì `fit` trả về `None` và test báo `AttributeError`.

Test kiểm tính chất: accuracy trên `breast_cancer` > 0.93 và không thua một cây đơn; `oob_score_` trong (0.9, 1]; `predict_proba` cộng bằng 1 mỗi hàng, shape `(n, 3)` trên `iris`; với `max_features=None` các cây vẫn phải khác nhau (nhờ bootstrap); với `"sqrt"` trên dữ liệu như mục 4.1, dưới 80% số cây có gốc là đặc trưng 0.

### 4.3. `predict_proba` đủ K cột khi cây thiếu lớp

Nhãn là `0, 1, …, K−1`, nên K biết được từ y lúc `fit` (lưu lại để dùng khi dự đoán). `predict_proba(X)` của rừng luôn trả shape `(n, K)`: cột k là xác suất trung bình của lớp k trên mọi cây.

Bẫy: một mẫu bootstrap có thể **thiếu hẳn một lớp**. Khi đó cây chỉ biết các lớp nó đã thấy: `tree.classes_` liệt kê các lớp đó theo thứ tự tăng dần, và `tree.predict_proba(X)` chỉ có `len(tree.classes_)` cột, cột thứ c ứng với lớp `tree.classes_[c]`.

**Ví dụ, K = 3.** Một cây chỉ thấy lớp 0 và 2: `tree.classes_ = [0, 2]`, và với một mẫu nó trả `[0.75, 0.25]`. Nghĩa đúng là `P(lớp 0) = 0.75`, `P(lớp 2) = 0.25`, nên vector đủ K cột là `[0.75, 0, 0.25]`, không phải `[0.75, 0.25, 0]`.

| Cách làm sai | Hậu quả |
|---|---|
| Lấy trung bình thẳng các mảng `predict_proba` | Một cây `(n, 2)`, cây khác `(n, 3)`: NumPy báo lỗi shape. Tệ hơn, nếu mọi cây cùng thiếu một lớp thì ra `(n, 2)` mà không báo lỗi |
| Chép vào K cột theo thứ tự cột (0, 1, …) | Xác suất của lớp 2 rơi vào cột 1: sai **âm thầm** |

Đúng: đưa xác suất của mỗi cây về đủ K cột, cột thứ c của cây nằm ở vị trí lớp `tree.classes_[c]`, lớp nào cây chưa thấy thì có xác suất 0 (fancy indexing theo cột, module 00, mục 6). `tree.classes_` có cùng kiểu với y; nếu y là số thực thì phải đổi sang số nguyên trước khi dùng làm chỉ số. Mỗi hàng của cây vẫn cộng bằng 1 sau khi chèn các số 0, nên trung bình các cây cũng cộng bằng 1.

Trường hợp này không hiếm. Test `test_random_forest_missing_class` dùng 9 mẫu, 3 lớp, mỗi lớp 3 mẫu; một lớp cố định vắng mặt khi cả 9 lần rút đều trúng 6 mẫu kia, xác suất `(6/9)^9 ≈ 0.026`, nên trong 100 cây trung bình có khoảng 8 cây thiếu một lớp nào đó. Test kiểm `predict_proba` có shape `(9, 3)` và bằng đúng tỉ lệ cây bỏ phiếu cho từng lớp (cây mọc hết cỡ có lá thuần, xác suất mỗi cây là 0 hoặc 1).

`predict(X)` lấy lớp có xác suất trung bình lớn nhất trên mỗi hàng. Vì nhãn là `0..K−1`, chỉ số cột cũng chính là nhãn. Khi hai lớp hoà, `np.argmax` chọn chỉ số nhỏ hơn.

### 4.4. OOB score: đánh giá miễn phí

Mỗi cây không thấy khoảng 37% mẫu của nó (mục 2.2). Với mẫu i, các cây mà i là OOB tạo thành một "rừng con" chưa từng thấy i. Dự đoán i bằng rừng con đó rồi so với `yᵢ` cho một ước lượng accuracy trên dữ liệu mới mà không cần tách tập validation. Theo docstring:

1. Với mỗi cây và mỗi mẫu i là OOB của cây đó, cộng vector xác suất (đủ K cột, mục 4.3) của cây tại `xᵢ` vào một bảng tích luỹ shape `(n, K)`.
2. Mẫu i được dự đoán là cột lớn nhất của hàng i. Cộng dồn hay chia trung bình cho cùng kết quả, vì chia cho một số dương không đổi cột lớn nhất.
3. `oob_score_` là accuracy **chỉ trên các mẫu có ít nhất một cây OOB**; mẫu nằm trong mọi mẫu bootstrap thì bỏ qua (hàng của nó toàn số 0). Lưu dưới dạng `float`.

**Ví dụ: 5 mẫu, 3 cây** (chỉ số mẫu đếm từ 0 như `idx`), `y = [0, 1, 1, 0, 1]`:

| Cây | idx | Mẫu OOB |
|---|---|---|
| 1 | [0, 0, 2, 3, 3] | 1, 4 |
| 2 | [1, 1, 2, 4, 4] | 0, 3 |
| 3 | [1, 2, 3, 4, 4] | 0 |

Giả sử các cây cho xác suất `[P(lớp 0), P(lớp 1)]` như sau trên mẫu OOB của mình:

| Mẫu | y | Xác suất từ các cây OOB | Tổng | Đoán | Đúng? |
|---|---|---|---|---|---|
| 0 | 0 | cây 2: [0.8, 0.2]; cây 3: [0.4, 0.6] | [1.2, 0.8] | 0 | đúng |
| 1 | 1 | cây 1: [0.3, 0.7] | [0.3, 0.7] | 1 | đúng |
| 2 | 1 | không có (mẫu 2 có mặt trong cả 3 bootstrap) | [0, 0] | bỏ qua | |
| 3 | 0 | cây 2: [0.4, 0.6] | [0.4, 0.6] | 1 | sai |
| 4 | 1 | cây 1: [0.0, 1.0] | [0.0, 1.0] | 1 | đúng |

`oob_score_ = 3/4 = 0.75` (chia cho 4 mẫu có cây OOB, không chia cho 5). Ở mẫu 0, bỏ phiếu cứng thì hoà một – một; cộng xác suất thì lớp 0 thắng.

Ba lưu ý:

- **Mẫu không có cây OOB.** Một mẫu có mặt trong bootstrap của một cây với xác suất khoảng 0.632, nên có mặt trong **cả** B cây với xác suất khoảng `0.632^B`: B = 10 cho khoảng 1%, B = 60 cho khoảng 10⁻¹². Rừng ít cây thì phải bỏ một số mẫu.
- **Hơi bi quan.** Mỗi mẫu chỉ được khoảng 0.368·B cây chấm, ít hơn cả rừng, nên OOB score thường thấp hơn một chút so với accuracy thật của rừng.
- **Kiểm tra bootstrap.** Test `test_random_forest_oob_noise` dùng nhãn ngẫu nhiên, nên `oob_score_` phải < 0.7. Nếu cây học trên cả tập (quên bootstrap), mẫu "OOB" thật ra đã được học thuộc và OOB score vọt gần 1.

### 4.5. Siêu tham số và độ quan trọng đặc trưng

- Siêu tham số chính: `n_estimators` (càng nhiều càng tốt, chỉ tốn thời gian), `max_features`, `max_depth`, `min_samples_leaf`.
- Gần như không cần tinh chỉnh, không cần chuẩn hoá, ít overfit khi tăng số cây. Baseline mạnh cho dữ liệu bảng.

"Ít overfit khi tăng số cây" nghĩa là thêm cây không làm mô hình tệ đi (phương sai chỉ giảm về sàn ρσ²), **không** có nghĩa rừng không bao giờ overfit: trên dữ liệu nhiều nhiễu, tăng `min_samples_leaf` hoặc giảm `max_depth` vẫn có thể giúp. Không cần chuẩn hoá vì cây chỉ so giá trị với ngưỡng.

`feature_importances_` của rừng là trung bình độ quan trọng của các cây, ổn định hơn một cây nhưng mang đúng các nhược điểm ở module 05, mục 9 (đo trên train, thiên vị đặc trưng có nhiều giá trị khác nhau); kiểm chéo bằng permutation importance trên dữ liệu không dùng để train.

## 5. AdaBoost (bài 3)

### 5.1. Trực giác: dồn sức vào mẫu khó

**Boosting** huấn luyện tuần tự: mỗi mô hình mới sửa chỗ các mô hình trước làm sai. **AdaBoost** (Adaptive Boosting) làm điều đó bằng **trọng số mẫu**: sau mỗi vòng, mẫu bị đoán sai được tăng trọng số, mẫu đúng bị giảm, nên mô hình vòng sau "chú ý" hơn tới mẫu khó. Cây dùng trọng số mẫu bằng cách cộng trọng số thay cho đếm khi tính impurity và khi chọn nhãn cho lá (module 05, mục 8). Mô hình yếu thường là **stump**: một stump chỉ vẽ được một đường cắt, nhưng tổng có trọng số của nhiều stump vẽ được ranh giới phức tạp. Module này làm AdaBoost nhị phân với nhãn `y ∈ {−1, +1}`; nhờ đó `yᵢ·h_t(xᵢ) = +1` khi `h_t` đoán đúng mẫu i và `−1` khi đoán sai.

### 5.2. Thuật toán

AdaBoost (nhị phân, nhãn y ∈ {−1, +1}), với `w_i`, `x_i` là cách viết khác của `wᵢ`, `xᵢ`:

```
w_i = 1/n
lặp t = 1..T:
    huấn luyện h_t trên dữ liệu với trọng số w
    ε_t = Σ w_i · 1[h_t(x_i) ≠ y_i]            (lỗi có trọng số, w đã chuẩn hoá)
    α_t = ½ ln((1 − ε_t) / ε_t)                  (mô hình càng tốt → tiếng nói càng lớn)
    w_i ← w_i · exp(−α_t y_i h_t(x_i)); chuẩn hoá Σw = 1   (mẫu sai được tăng trọng số)
dự đoán: sign( Σ α_t h_t(x) )
```

Đọc từng dòng:

- `ε_t` là tổng trọng số của các mẫu đoán sai. Vì `Σ wᵢ = 1` nên `0 ≤ ε_t ≤ 1`; khi mọi trọng số bằng nhau, `ε_t` chính là tỉ lệ sai.
- `α_t` phụ thuộc ε_t như sau (công thức cần `0 < ε_t < 1`):

| ε_t | 0.01 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 |
|---|---|---|---|---|---|---|---|
| α_t | 2.298 | 1.099 | 0.693 | 0.424 | 0.203 | 0 | −0.203 |

- Cập nhật trọng số: mẫu đúng nhân `e^{−α_t}`, mẫu sai nhân `e^{α_t}`. Với `α_t > 0`, mẫu sai nặng lên, mẫu đúng nhẹ đi; sau đó chia cho tổng để `Σ wᵢ = 1` trở lại.
- Dự đoán cuối là dấu của **điểm số** `F(x) = Σ_t α_t h_t(x)`: mỗi stump bỏ một phiếu ±1, nhân với tiếng nói α_t của nó.

### 5.3. Vì sao α có dạng đó: exponential loss

AdaBoost tương đương tối thiểu hoá **exponential loss** `Σ exp(−y F(x))` theo kiểu cộng dần.

`yᵢ·F(xᵢ) > 0` nghĩa là dấu của F đúng; `yᵢ·F(xᵢ)` càng lớn thì đúng càng "chắc". Loss `exp(−yF)` nhỏ khi đúng chắc, và tăng theo hàm mũ khi sai.

**Bước 1 — trọng số chính là loss của từng mẫu.** Mỗi vòng nhân `wᵢ` với `exp(−α_t yᵢ h_t(xᵢ))`, nên sau t − 1 vòng, `wᵢ` tỉ lệ với `exp(−yᵢ F_{t−1}(xᵢ))`, với `F_{t−1} = Σ_{t' < t} α_{t'} h_{t'}`. Mẫu bị F đoán sai càng nặng (`yᵢF(xᵢ)` càng âm) thì trọng số càng lớn.

**Bước 2 — chọn α tốt nhất cho h_t đã có.** Thêm `α·h_t` vào F, loss mới (sau khi chuẩn hoá theo `w`) là

```
Z(α) = Σᵢ wᵢ · exp(−α yᵢ h_t(xᵢ))
     = (Σ_{mẫu đúng} wᵢ)·e^{−α} + (Σ_{mẫu sai} wᵢ)·e^{α}
     = (1 − ε_t)·e^{−α} + ε_t·e^{α}
```

**Bước 3 — đạo hàm theo α, cho bằng 0** (cần `0 < ε_t < 1`):

```
Z'(α) = −(1 − ε_t)·e^{−α} + ε_t·e^{α} = 0
⇔ e^{2α} = (1 − ε_t) / ε_t
⇔ α = ½ ln((1 − ε_t) / ε_t)
```

`Z''(α) = (1 − ε_t)e^{−α} + ε_t e^{α} > 0` nên đây là cực tiểu.

**Hệ quả: sau mỗi vòng, mẫu sai chiếm đúng một nửa trọng số.** Với α vừa tìm, `e^{α} = √((1 − ε_t)/ε_t)`, nên tổng trọng số mẫu sai sau khi nhân là `ε_t·e^{α} = √(ε_t(1 − ε_t))`, đúng bằng tổng của mẫu đúng `(1 − ε_t)·e^{−α}`. Chuẩn hoá xong, mỗi bên 0.5. Nghĩa là dưới trọng số mới, `h_t` chỉ ngang đoán bừa (ε = 0.5), nên vòng sau buộc phải tìm một stump nói điều gì đó mới.

<details><summary>Sai số train giảm theo cấp số nhân (chấp nhận, không chứng minh phần nối các vòng)</summary>

Thế α vào, `Z = 2√(ε_t(1 − ε_t))`; số này < 1 khi `ε_t ≠ 0.5`. Mỗi vòng nhân exponential loss trung bình với Z của vòng đó. Mặt khác, khi `sign(F(xᵢ))` sai thì `yᵢF(xᵢ) ≤ 0` nên `exp(−yᵢF(xᵢ)) ≥ 1`, tức exponential loss trung bình luôn ≥ tỉ lệ sai trên train. Gộp lại:

```
tỉ lệ sai trên train sau T vòng  ≤  Π_t 2√(ε_t(1 − ε_t))
```

Ví dụ mọi ε_t = 0.3: mỗi vòng nhân `2√0.21 ≈ 0.917`, sau 50 vòng cận còn khoảng 0.013. Cận giảm đều, nhưng tỉ lệ sai thật có thể lên xuống giữa các vòng (mục 5.4).
</details>

### 5.4. Ví dụ số: ba stump học mẫu "+ + − − − +"

Sáu mẫu một đặc trưng, đánh số mẫu 1 tới 6 theo x:

```
x = [1, 2, 3, 4, 5, 6]
y = [+1, +1, −1, −1, −1, +1]
```

Một stump chỉ cắt được một lần nên không thể đúng cả sáu mẫu. Chạy AdaBoost với stump của scikit-learn:

| Vòng | Trọng số w trước vòng (mẫu 1 … 6) | Stump h_t | Mẫu sai | ε_t | α_t |
|---|---|---|---|---|---|
| 1 | 1/6 mỗi mẫu | x ≤ 2.5 → +1, còn lại → −1 | 6 | 1/6 | ½ ln 5 ≈ 0.8047 |
| 2 | [0.1, 0.1, 0.1, 0.1, 0.1, 0.5] | x ≤ 5.5 → −1, còn lại → +1 | 1, 2 | 0.2 | ½ ln 4 ≈ 0.6931 |
| 3 | [0.25, 0.25, 0.0625, 0.0625, 0.0625, 0.3125] | luôn đoán +1 (ngưỡng 2.5, hai lá cùng +1) | 3, 4, 5 | 3/16 = 0.1875 | ½ ln(13/3) ≈ 0.7332 |

Kiểm trọng số trước vòng 2: mẫu 6 sai nên nhận một nửa tổng trọng số (mục 5.3), năm mẫu đúng chia đều nửa còn lại. Trước vòng 3: mẫu 1, 2 chia nhau 0.5; bốn mẫu đúng giữ tỉ lệ `0.1 : 0.1 : 0.1 : 0.5` và co lại cho tổng 0.5.

Vòng 3 có điều bất ngờ: stump của scikit-learn chọn ngưỡng theo **Gini có trọng số**, không theo ε. Ngưỡng 2.5 cho Gini có trọng số nhỏ nhất (0.2344), nhưng ở lá phải lớp +1 nặng 0.3125, hơn 0.1875 của lớp −1, nên **cả hai lá đều đoán +1**. Stump hằng số này vẫn có ích: cộng `α₃` vào mọi điểm số giống như dời ngưỡng quyết định.

Điểm số cuối `F(x) = α₁h₁(x) + α₂h₂(x) + α₃h₃(x)`:

| Mẫu | h₁ | h₂ | h₃ | F | sign(F) | y |
|---|---|---|---|---|---|---|
| 1, 2 | +1 | −1 | +1 | 0.8047 − 0.6931 + 0.7332 = 0.8447 | +1 | +1 |
| 3, 4, 5 | −1 | −1 | +1 | −0.8047 − 0.6931 + 0.7332 = −0.7647 | −1 | −1 |
| 6 | −1 | +1 | +1 | −0.8047 + 0.6931 + 0.7332 = 0.6216 | +1 | +1 |

Cột F tính từ α chưa làm tròn, nên có thể lệch 0.0001 so với cộng ba số đã làm tròn (ví dụ 0.8047 − 0.6931 + 0.7332 = 0.8448, bảng ghi 0.8447).

Ba stump, không cái nào đúng hết, gộp lại đúng cả sáu mẫu. Chạy thêm vòng 4 (stump x ≤ 2.5 → +1, còn lại → −1, α₄ ≈ 0.7175) thì `F` của mẫu 6 thành ≈ −0.0959 và mẫu 6 lại sai: tỉ lệ sai trên train không nhất thiết giảm đều từng vòng, chỉ cận ở mục 5.3 giảm đều.

### 5.5. Quy ước bài 3 (`AdaBoostClassifier`)

- **Stump và trọng số.** Mỗi vòng tạo một `DecisionTreeClassifier(max_depth=1)` mới, fit trên **toàn bộ** X, y với `sample_weight` bằng vector trọng số hiện tại. Trọng số khởi tạo `1/n` cho mọi mẫu. Vì y là ±1, `predict` của stump cũng trả ±1, dùng thẳng được trong công thức.
- **Kẹp ε.** Docstring kẹp ε vào `[1e-10, 1 − 1e-10]` trước khi tính α. Không kẹp thì ε = 0 (stump đúng hết, khi dữ liệu tách được bằng một ngưỡng) cho phép chia cho 0, α vô cùng, rồi trọng số thành `nan`; ε = 1 cho `ln 0`. Sau khi kẹp, ε = 0 cho α = ½ ln((1 − 10⁻¹⁰)/10⁻¹⁰) ≈ 11.51: lớn nhưng hữu hạn.
- **α không âm với stump của scikit-learn.** Mỗi lá đoán lớp có tổng trọng số lớn hơn trong lá, nên phần sai của mỗi lá không quá nửa trọng số của lá; cộng lại được `ε_t ≤ 0.5`, tức `α_t ≥ 0`. Test kiểm 5 giá trị α đầu đều > 0.
- **Chạy đủ `n_estimators` vòng**, không dừng sớm kể cả khi ε chạm mức kẹp hay bằng 0.5: test kiểm `len(alphas_) == 100` với `n_estimators=100`. `self.stumps_` và `self.alphas_` là hai list cùng độ dài, cùng thứ tự vòng.
- **`decision_function(X)`** trả `Σ_t α_t h_t(X)`, mảng số thực shape `(n,)`. **`predict(X)`** trả dấu của nó với **0 → +1**, nên đầu ra chỉ gồm −1 và +1 (test kiểm). `np.sign(0)` trả **0**, nên không dùng thẳng `np.sign` được.
- `fit(X, y)` phải `return self`: test gọi `AdaBoostClassifier(...).fit(X, y).predict(X)`. Test còn đòi 100 vòng hơn 1 vòng ít nhất 0.03 accuracy và đạt trên 0.85.

### 5.6. Nhạy với nhiễu

Một mẫu bị gán nhãn sai sẽ bị đoán "sai" ở hầu hết các vòng, mỗi lần trọng số nhân `e^{α_t}` (bài tính tay B1: một vòng đẩy trọng số từ 0.2 lên 0.5). Sau vài chục vòng, vài mẫu nhiễu có thể chiếm gần hết trọng số và kéo các stump về phía chúng; đó là lý do bảng ở mục 1.3 ghi boosting "nhạy nhiễu" hơn. Cách giảm: chọn số vòng bằng validation, dùng `learning_rate` nhỏ (scikit-learn nhân nó vào mọi α), hoặc dùng Gradient Boosting với loss ít nhạy ngoại lai.

## 6. Gradient Boosting cho hồi quy (bài 4)

### 6.1. Ý tưởng: mỗi cây sửa phần còn thiếu

Như người chơi golf đánh mỗi cú theo **khoảng cách còn lại** tới lỗ, Gradient Boosting cho hồi quy bắt đầu từ một dự đoán thô `F₀`, rồi mỗi vòng huấn luyện một cây hồi quy nhỏ đoán **phần dư** `y − F` (phần mô hình hiện tại còn thiếu) và cộng một phần nhỏ của cây đó vào F. Không cần trọng số mẫu như AdaBoost: mẫu bị đoán lệch nhiều thì có phần dư lớn, và cây sau tự tập trung vào nó.

Tổng quát hoá boosting cho hàm mất mát khả vi bất kỳ:

```
F_0(x) = argmin_c Σ L(y_i, c)         (MSE → mean(y))
lặp m = 1..M:
    r_i = −∂L/∂F(x_i)                    (pseudo-residual; với MSE: r_i = y_i − F(x_i))
    khớp cây hồi quy h_m vào (x_i, r_i)
    F_m = F_{m−1} + η · h_m               (η = learning rate / shrinkage)
```

Ở đây `L(yᵢ, F(xᵢ))` là loss của một mẫu, `argmin_c` nghĩa là "giá trị c làm biểu thức nhỏ nhất". Chữ "MSE" trong khối là cách nói gọn: loss một mẫu dùng ở đây là `L = ½(y − F)²`, và chính hệ số ½ làm pseudo-residual bằng đúng `y − F` (mục 6.3). Mục 6.2 và 6.3 giải thích từng dòng.

### 6.2. Khởi tạo F₀ = trung bình của y

Trước khi có cây nào, mô hình tốt nhất là một hằng số c. Với loss bình phương, `Σᵢ ½(yᵢ − c)²` có đạo hàm theo c là `−Σᵢ(yᵢ − c)`; cho bằng 0 được `c = (1/n)Σᵢ yᵢ = ȳ` (cùng phép tính lá cây hồi quy ở module 05, mục 8). Vậy `F₀ = mean(y)` cho mọi x.

Vì sao điều này quan trọng: mỗi vòng chỉ cộng thêm `η` lần dự đoán của cây. Test `test_gradient_boosting_init` cộng 1000 vào mọi y rồi chạy 3 vòng với η = 0.1. Nếu bắt đầu từ `F₀ = 0`, mỗi vòng chỉ đi được khoảng 10% quãng đường còn lại, nên sau 3 vòng dự đoán mới đi được khoảng `1 − 0.9³ = 27.1%` quãng đường: trung bình dự đoán khoảng 275 trong khi trung bình y khoảng 1014, lệch hàng trăm đơn vị. Bắt đầu từ ȳ thì phần lệch lớn đó đã được giải quyết ngay từ đầu; các cây chỉ còn phải học sự khác nhau giữa các mẫu.

### 6.3. Pseudo-residual là gradient theo hàm

> **Nhắc lại — gradient descent** (chi tiết: module 00, mục 4). Muốn giảm hàm J theo tham số θ: lặp `θ ← θ − η·∇J(θ)`, với η > 0 đủ nhỏ.

Coi n con số `F(x₁), …, F(x_n)` là "tham số". Gọi J là loss tổng trên train (tổng các loss một mẫu L):

```
J = Σᵢ ½(yᵢ − F(xᵢ))²
∂J/∂F(xᵢ) = −(yᵢ − F(xᵢ))           (chỉ số hạng i chứa F(xᵢ); quy tắc chuỗi)
−∂J/∂F(xᵢ) = yᵢ − F(xᵢ) = rᵢ
```

Một bước gradient descent theo các "tham số" này là `F(xᵢ) ← F(xᵢ) + η·rᵢ`: dịch mỗi dự đoán một chút về phía nhãn thật. Vấn đề: bước đó chỉ định nghĩa tại n điểm train, không cho biết F nên đổi thế nào tại một x mới. Gradient Boosting giải quyết bằng cách **khớp một cây hồi quy `h_m` vào các cặp `(xᵢ, rᵢ)`**: cây xấp xỉ hướng `r` tại các điểm train và cho một giá trị ở **mọi** x. Bước cập nhật trở thành `F ← F + η·h_m`. Vì vậy Gradient Boosting còn được gọi là gradient descent "trong không gian hàm".

**Hệ số ½ và `train_loss_`.** Với loss MSE `(1/n)Σ(y − F)²`, gradient âm là `(2/n)(yᵢ − F(xᵢ))`: cùng hướng, chỉ khác một hằng số dương có thể gộp vào η. Chọn `L = ½(y − F)²` để pseudo-residual bằng đúng `y − F` như docstring. Còn `train_loss_` của bài 4 ghi **MSE** `(1/n)Σ(yᵢ − F(xᵢ))²`, không có ½: đó là thước đo để theo dõi, không phải hàm lấy đạo hàm.

Đổi loss thì đổi pseudo-residual, còn khung thuật toán giữ nguyên:

| Loss một mẫu | Pseudo-residual `rᵢ` | Ghi chú |
|---|---|---|
| `½(y − F)²` | `y − F` | bài 4; nhạy ngoại lai |
| `\|y − F\|` | `sign(y − F)` | ít nhạy ngoại lai; F₀ là trung vị của y thay vì trung bình |
| log-loss (phân loại nhị phân, y ∈ {0, 1}) | `y − p`, với `p = 1/(1 + e^{−F})` | F là log-odds (module 02, mục 2) |

### 6.4. Learning rate (shrinkage) và dự đoán

η nhân vào mỗi cây trước khi cộng. Với η = 1, mỗi cây cố sửa toàn bộ phần dư ngay và nhanh chóng khớp cả nhiễu. η nhỏ thì mỗi cây chỉ sửa một phần; tổng của nhiều bước nhỏ thường tổng quát hoá tốt hơn, đổi lại cần nhiều cây hơn (giảm η một nửa thường cần khoảng gấp đôi số cây).

Sau M vòng, mô hình là

```
F_M(x) = F₀ + η · (h_1(x) + h_2(x) + … + h_M(x))
```

Lúc dự đoán phải dùng **cùng η** đã dùng khi fit, vì các cây được học trên phần dư đã tính với η đó.

### 6.5. Ví dụ số: bốn điểm, stump, η = 0.5

Dữ liệu của module 05, mục 8: `x = [1, 2, 3, 4]`, `y = [2, 3, 10, 11]`, cây `max_depth=1`, η = 0.5. `F₀ = ȳ = 6.5`.

| Vòng m | Phần dư r = y − F_{m−1} | Cây h_m (ngưỡng 2.5) tại x = 1, 2, 3, 4 | F_m = F_{m−1} + 0.5·h_m | MSE sau vòng (`train_loss_`) |
|---|---|---|---|---|
| 1 | [−4.5, −3.5, 3.5, 4.5] | [−4, −4, 4, 4] | [4.5, 4.5, 8.5, 8.5] | 4.25 |
| 2 | [−2.5, −1.5, 1.5, 2.5] | [−2, −2, 2, 2] | [3.5, 3.5, 9.5, 9.5] | 1.25 |
| 3 | [−1.5, −0.5, 0.5, 1.5] | [−1, −1, 1, 1] | [3, 3, 10, 10] | 0.5 |

Mỗi cây là một stump hồi quy: lá trái đoán trung bình phần dư của x = 1, 2, lá phải trung bình phần dư của x = 3, 4. Ngưỡng 2.5 thắng ở cả ba vòng (vòng 3: tổng bình phương sai số trong các lá là 1 với ngưỡng 2.5, là 2 với ngưỡng 1.5 hoặc 3.5). `train_loss_ = [4.25, 1.25, 0.5]` có đúng 3 phần tử, phần tử đầu là MSE **sau** vòng 1; MSE của F₀ (`((−4.5)² + (−3.5)² + 3.5² + 4.5²)/4 = 16.25`) không nằm trong list.

Quan sát:

- Với η = 0.5, khoảng cách từ F tới trung bình hai nhóm (2.5 và 10.5) giảm một nửa mỗi vòng: 4 → 2 → 1 → 0.5. Với η = 1, chỉ một vòng đã tới thẳng `[2.5, 2.5, 10.5, 10.5]`.
- Dự đoán tại x mới: `F₃(x) = 6.5 + 0.5·(h₁(x) + h₂(x) + h₃(x))`. Tại x = 100 được `6.5 + 0.5·(4 + 2 + 1) = 10`; tại x = 0 được `6.5 − 3.5 = 3`. Như mọi mô hình cây, Gradient Boosting **không ngoại suy** ra ngoài khoảng giá trị đã thấy.

<details><summary>Vì sao train loss không bao giờ tăng khi 0 ≤ η ≤ 2</summary>

Cây hồi quy học trên chính các điểm train, và mỗi lá đoán **trung bình** phần dư của các mẫu trong lá (module 05, mục 8; đúng với tiêu chí mặc định `squared_error` của `DecisionTreeRegressor`, không dùng trọng số mẫu). Xét một lá có các phần dư `r₁, …, r_q` (q mẫu) với trung bình `r̄`. Sau bước cập nhật, phần dư mới là `rᵢ − η·r̄`. Tách tổng bình phương quanh trung bình:

```
trước:  Σ rᵢ²          = Σ (rᵢ − r̄)² + q·r̄²
sau:    Σ (rᵢ − η·r̄)²  = Σ (rᵢ − r̄)² + q·(1 − η)²·r̄²
```

Sau ≤ trước khi và chỉ khi `(1 − η)² ≤ 1` hoặc `r̄ = 0`, tức `0 ≤ η ≤ 2` là đủ cho mọi lá. Cộng các lá lại: MSE trên train không tăng sau mỗi vòng. Đây là điều `test_gradient_boosting` kiểm (dãy `train_loss_` không tăng, cho phép sai số 10⁻¹²). Kết luận chỉ đúng cho train; trên dữ liệu mới, loss có thể tăng (mục 6.6).
</details>

### 6.6. Overfit, số vòng và các biến thể

Khác Random Forest, Gradient Boosting **overfit khi có quá nhiều vòng**: các cây sau khớp phần dư ngày càng nhỏ, tới lúc phần dư chỉ còn là nhiễu thì cây khớp nhiễu. Ba "núm" điều chỉnh độ phức tạp: số vòng M, η, và độ sâu cây (độ sâu 1 chỉ cộng các hàm của từng đặc trưng riêng lẻ; độ sâu 2 trở lên mới bắt được **tương tác** giữa các đặc trưng).

- η nhỏ (0.01–0.1) + nhiều cây → tổng quát hoá tốt hơn. Dùng early stopping trên validation.
- `subsample < 1` (stochastic gradient boosting) thêm ngẫu nhiên, giảm overfit.
- Phân loại: dùng log-loss (module 02, mục 3), cây khớp `y − p`, với `p = 1/(1 + e^{−F})` là xác suất lớp 1 suy từ điểm số F.
- **XGBoost / LightGBM / CatBoost**: thêm đạo hàm bậc 2, regularization trên lá, histogram binning, xử lý giá trị thiếu, đặc trưng phân loại. Thường là lựa chọn số 1 cho dữ liệu bảng.

**Early stopping** (dừng sớm): sau mỗi vòng đo loss trên một tập validation tách từ train, dừng khi loss validation không giảm thêm trong một số vòng liên tiếp. `subsample < 1`: mỗi cây chỉ học trên một phần mẫu rút **không hoàn lại**. **Histogram binning**: chia trước mỗi đặc trưng thành vài trăm khoảng để tìm ngưỡng nhanh trên dữ liệu lớn.

### 6.7. Quy ước bài 4 (`GradientBoostingRegressor`)

- `self.init_` là `mean(y)` kiểu `float`; test kiểm nó bằng trung bình y của tập train.
- Mỗi vòng tạo một `DecisionTreeRegressor(max_depth=self.max_depth)` mới, fit trên X và phần dư `y − F` hiện tại (F là dự đoán trên các điểm train, bắt đầu từ `init_`); lưu cây vào list `self.trees_`; chạy đủ `n_estimators` vòng. Đừng sửa y.
- `self.train_loss_` là list MSE **không có ½**, một phần tử sau mỗi vòng: đúng `n_estimators` phần tử, không chứa MSE của F₀ (mục 6.5). Test kiểm dãy này không tăng.
- `predict(X) = init_ + learning_rate · Σ cây.predict(X)`, shape `(n,)`.
- `fit(X, y)` phải `return self`: test gọi `GradientBoostingRegressor(...).fit(X, y).predict(X)`.
- Test so MSE trên tập test với `sklearn.ensemble.GradientBoostingRegressor` cùng tham số: phải nhỏ hơn 1.15 lần MSE của scikit-learn. Cài đúng như trên thì gần như trùng, vì scikit-learn cũng khởi tạo bằng trung bình và khớp phần dư `y − F`.

## 7. Stacking và Voting

Hai cách ghép các mô hình **khác loại** (ví dụ logistic regression, KNN, Random Forest), thay vì nhiều cây cùng loại:

- **Hard voting**: bỏ phiếu nhãn. **Soft voting**: trung bình xác suất (thường tốt hơn).
- **Stacking**: một meta-model (thường logistic) học cách kết hợp dự đoán out-of-fold của các base model.

Soft voting tốt hơn vì giữ được mức chắc chắn của từng mô hình (ví dụ ở mục 3.1), với điều kiện các mô hình cho xác suất đáng tin. Trong stacking, **base model** là các mô hình gốc, **meta-model** là mô hình học trên đầu ra của chúng. Dự đoán **out-of-fold** lấy từ cross-validation (module 03, mục 7): chia train thành vài phần (fold), mỗi base model dự đoán từng fold bằng bản được huấn luyện trên các fold còn lại. Nếu meta-model học trên dự đoán của base model tại chính các mẫu nó đã học, nó sẽ tin nhầm mô hình overfit nhất (mô hình học thuộc train luôn "đúng" trên train). scikit-learn có `VotingClassifier` và `StackingClassifier`.

## 8. So sánh và khi nào dùng

Ngoài bảng ở mục 1.3: Random Forest có ít siêu tham số cần chỉnh và có sẵn OOB score; AdaBoost và Gradient Boosting cần chọn số vòng và learning rate (thêm độ sâu cây, `subsample` với Gradient Boosting) bằng validation. Gradient Boosting tổng quát hơn AdaBoost vì đổi được loss (mục 6.3).

**So trên cùng dữ liệu.** `breast_cancer` (569 mẫu, 30 đặc trưng), 5-fold cross-validation phân tầng (`StratifiedKFold`, xáo với `random_state=0`), mọi mô hình của scikit-learn với `random_state=0` và tham số mặc định trừ số cây ghi trong bảng:

| Mô hình | Accuracy trung bình | Độ lệch chuẩn giữa 5 fold |
|---|---|---|
| một stump | 0.896 | 0.018 |
| một cây sâu | 0.926 | 0.022 |
| bagging 300 cây (`max_features=None`) | 0.961 | 0.017 |
| Random Forest 300 cây | 0.958 | 0.017 |
| AdaBoost 300 stump | 0.977 | 0.009 |
| `GradientBoostingClassifier` (100 cây độ sâu 3) | 0.965 | 0.018 |
| `HistGradientBoostingClassifier` | 0.970 | 0.012 |

Mọi ensemble hơn hẳn một cây (khoảng 3–5 điểm phần trăm). Chênh lệch **giữa các ensemble** (tối đa khoảng 2 điểm) chỉ cỡ độ lệch chuẩn giữa các fold, nên trên dữ liệu này chưa đủ để kết luận cái nào tốt nhất; trên tập khác thứ tự có thể đổi.

**Nên dùng khi:** dữ liệu dạng bảng (trộn cột số và cột phân loại), quan hệ phi tuyến có tương tác. Quy trình thường gặp: Random Forest làm baseline (ít chỉnh, có OOB), rồi Gradient Boosting dạng histogram (`HistGradientBoosting*`, XGBoost, LightGBM) với early stopping khi cần độ chính xác cao nhất. Nhãn nhiều nhiễu thì ưu tiên Random Forest hơn AdaBoost.

**Không nên khi:** dữ liệu thô như ảnh, âm thanh, văn bản (mạng nơ-ron ở module 10 hợp hơn); cần **ngoại suy** theo xu hướng (cây chỉ đoán trong khoảng đã thấy, mục 6.5); cần mô hình giải thích trọn bằng vài hệ số; hoặc rất ít dữ liệu.

## 9. Lỗi hay gặp

| Lỗi | Vì sao sai | Cách tránh |
|---|---|---|
| Cây trong rừng học trên cả tập thay vì mẫu bootstrap | các cây gần như trùng nhau; OOB score gần 1 dù nhãn ngẫu nhiên | fit trên các hàng `idx` (mục 4.2, 4.4) |
| Lấy trung bình `predict_proba` mà bỏ qua `tree.classes_` | lỗi shape, hoặc xác suất rơi sai cột mà không báo lỗi | đưa về đủ K cột theo `classes_` (mục 4.3) |
| Mọi cây cùng `random_state`, hoặc `None` | ρ tăng; hoặc không tái lập được kết quả | rút một số nguyên mới từ `rng` cho mỗi cây (mục 4.2) |
| AdaBoost với nhãn {0, 1} | mẫu lớp 0 có `y·h = 0` nên trọng số không đổi dù đoán sai | đổi nhãn sang {−1, +1} (`2y − 1`) |
| Gradient Boosting bắt đầu từ F₀ = 0 | lệch lớn khi y có trung bình xa 0 | `F₀ = mean(y)` (mục 6.2) |
| Chọn số vòng boosting bằng tập test | điểm test lạc quan | validation hoặc early stopping (mục 6.6) |
| Đọc `feature_importances_` như quan hệ nhân quả | chỉ đo cách cây dùng đặc trưng trên train | permutation importance trên dữ liệu không dùng để train (mục 4.5) |

## 10. scikit-learn

Đoạn dưới chạy được nguyên văn. Cây không cần chuẩn hoá nên không có `StandardScaler`. Mọi lựa chọn (giá trị `max_features`, số vòng boosting) dùng OOB, early stopping hoặc cross-validation trên **tập train**; tập test chỉ dùng một lần ở cuối để báo cáo.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

# Random Forest: chọn max_features bằng OOB score, chỉ dùng tập train
oob = {}
for mf in ("sqrt", 0.5, None):
    forest = RandomForestClassifier(n_estimators=300, max_features=mf, oob_score=True, n_jobs=-1, random_state=0)
    oob[mf] = forest.fit(X_train, y_train).oob_score_
    print("max_features =", mf, "| OOB accuracy", round(oob[mf], 3))
best_mf = max(oob, key=oob.get)
rf = RandomForestClassifier(n_estimators=300, max_features=best_mf, n_jobs=-1, random_state=0).fit(X_train, y_train)
print("3 cột có impurity importance lớn nhất:", np.argsort(rf.feature_importances_)[::-1][:3])

# Gradient boosting dạng histogram: early stopping tự tách 10% tập train làm validation
gb = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=500, early_stopping=True,
                                    validation_fraction=0.1, n_iter_no_change=20, random_state=0)
gb.fit(X_train, y_train)
print("số vòng giữ lại sau early stopping:", gb.n_iter_)

# AdaBoost: ước lượng bằng 5-fold cross-validation trên tập train
ada = AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=0)
print("AdaBoost, accuracy CV trên train:", round(cross_val_score(ada, X_train, y_train, cv=5).mean(), 3))

# Báo cáo trên test đúng một lần; không dùng các số này để chọn lại mô hình
for name, model in (("Random Forest", rf), ("HistGradientBoosting", gb)):
    print(name, "| accuracy test", round(model.score(X_test, y_test), 3))
```

Ghi chú: `RandomForestRegressor` mặc định xét mọi đặc trưng ở mỗi node (`max_features=1.0`), khác `"sqrt"` của bản phân loại. Với dữ liệu lớn, các lớp `HistGradientBoosting*` nhanh hơn nhiều so với `GradientBoosting*` và tự xử lý giá trị thiếu.

---

## Câu hỏi ôn tập

1. Vì sao Random Forest dùng cây sâu, còn boosting dùng cây nông?
2. Tăng n_estimators trong Random Forest có gây overfit không? Còn trong Gradient Boosting?
3. Vì sao Random Forest chọn ngẫu nhiên đặc trưng ở mỗi node, không chỉ bootstrap mẫu?
4. Trong AdaBoost, điều gì xảy ra nếu một mô hình yếu có ε_t = 0.5? ε_t > 0.5?
5. Với MSE, vì sao pseudo-residual chính là phần dư y − F(x)?

<details><summary>Đáp án</summary>

1. Bagging giảm variance chứ không giảm bias → cần base model bias thấp (cây sâu). Boosting giảm bias tuần tự → base model đơn giản là đủ, cây sâu sẽ overfit nhanh.
2. RF: không đáng kể — chỉ hội tụ về giới hạn. GB: có — mỗi cây khớp thêm phần dư, nhiều cây quá sẽ khớp nhiễu → dùng early stopping.
3. Để giảm tương quan giữa các cây. Nếu một đặc trưng mạnh áp đảo, mọi cây bagging đều giống nhau và trung bình không giảm được variance.
4. ε = 0.5 → α = 0 (mô hình vô dụng, không góp tiếng). ε > 0.5 → α < 0 (đảo ngược dự đoán của nó); thực tế thuật toán thường dừng.
   *Chú thích theo quy ước bài 3:* bài tập **không** dừng sớm, luôn chạy đủ `n_estimators` vòng và lưu mọi α (test kiểm `len(alphas_) == n_estimators`). Với stump của scikit-learn, mỗi lá đoán lớp nặng ký hơn nên ε ≤ 0.5 và α ≥ 0 (mục 5.5); trường hợp ε > 0.5 chỉ xảy ra với mô hình yếu khác.
5. L = ½(y − F)², ∂L/∂F = −(y − F) → gradient âm = y − F.
</details>

## Bài tính tay

**B1.** AdaBoost với 5 mẫu trọng số đều 0.2. Stump đầu tiên sai đúng 1 mẫu. Tính ε₁, α₁, và trọng số mới (đã chuẩn hoá) của mẫu sai và mẫu đúng.

**B2.** Gradient boosting MSE, y = [3, 5, 10], η = 0.5. F₀ = ? Residual vòng 1? Giả sử cây h₁ dự đoán đúng residual, F₁ = ?

<details><summary>Đáp án</summary>

**B1.** ε₁ = 0.2, α₁ = ½ ln(0.8/0.2) = ½ ln 4 ≈ 0.693. Mẫu sai: 0.2·e^{0.693} = 0.4; mẫu đúng: 0.2·e^{−0.693} = 0.1. Tổng = 0.4 + 4·0.1 = 0.8. Chuẩn hoá: mẫu sai 0.5, mỗi mẫu đúng 0.125. (Sau mỗi vòng, mẫu sai chiếm đúng 50% trọng số.)

**B2.** F₀ = 6. Residual = [−3, −1, 4]. F₁ = 6 + 0.5·[−3, −1, 4] = [4.5, 5.5, 8].
</details>

**B3.** (a) Lấy bootstrap với n = 4. Xác suất một mẫu cố định là OOB bằng bao nhiêu? Trung bình có bao nhiêu mẫu OOB? (b) Mỗi cây có phương sai dự đoán σ² = 4 tại một điểm, tương quan giữa hai cây bất kỳ ρ = 0.25. Tính phương sai của trung bình với B = 1, B = 4 và khi B → ∞. Nếu chọn ngẫu nhiên đặc trưng làm ρ giảm còn 0.1 thì sàn khi B → ∞ là bao nhiêu?

**B4.** Random Forest có K = 3 lớp và hai cây. Tại một mẫu, cây A có `classes_ = [0, 1, 2]` và trả `[0.2, 0.5, 0.3]`; cây B có `classes_ = [0, 2]` và trả `[0.6, 0.4]`. Tính `predict_proba` của rừng và nhãn dự đoán. Nếu chép xác suất của cây B vào các cột theo thứ tự (cột 0, cột 1) thì rừng đoán lớp nào?

<details><summary>Đáp án B3–B4</summary>

**B3.** (a) `(1 − 1/4)⁴ = (3/4)⁴ = 81/256 ≈ 0.316`; trung bình `4 · 81/256 = 81/64 ≈ 1.27` mẫu OOB. (b) `Var = ρσ² + (1 − ρ)σ²/B`: B = 1 cho 4; B = 4 cho `0.25·4 + 0.75·4/4 = 1 + 0.75 = 1.75`; B → ∞ cho `ρσ² = 1`. Với ρ = 0.1 thì sàn là `0.1·4 = 0.4`.

**B4.** Cây B đủ K cột là `[0.6, 0, 0.4]`. Trung bình: `[(0.2 + 0.6)/2, (0.5 + 0)/2, (0.3 + 0.4)/2] = [0.4, 0.25, 0.35]`, đoán lớp 0. Chép sai thứ tự thì cây B thành `[0.6, 0.4, 0]`, trung bình `[0.4, 0.45, 0.15]`, rừng đoán lớp 1: sai lệch âm thầm, không có lỗi nào được báo.
</details>

## Bài tập lập trình (`exercises.py`)

Dùng cây của sklearn làm mô hình gốc để tập trung vào logic ensemble.

| Bài | Hàm/Lớp | Ý chính | Đọc mục |
|---|---|---|---|
| 1 | `bootstrap_sample(n, rng)` → (idx, oob_mask) | rút n chỉ số có hoàn lại; `oob_mask` boolean, True ở mẫu vắng mặt | 2.1, 2.2, 2.3 |
| 2 | `RandomForestClassifier` — bagging + max_features, `oob_score_` | `fit` (một `rng`, `random_state` riêng mỗi cây, `trees_` là cây scikit-learn, `return self`), `predict_proba` đủ K cột theo `classes_`, `predict` lấy argmax | 1.2, 2.3, 3, 3.1, 4.1, 4.2, 4.3, 4.4 |
| 3 | `AdaBoostClassifier` — stump, nhãn {−1, +1} | `fit` với `sample_weight`, kẹp ε, chạy đủ số vòng, `stumps_`, `alphas_`, `return self`; `decision_function`; `predict` với 0 → +1 | 5.1, 5.2, 5.3, 5.4, 5.5 |
| 4 | `GradientBoostingRegressor` — MSE, shrinkage | `fit` (`init_ = mean(y)`, khớp phần dư, `trees_`, `train_loss_` là MSE sau mỗi vòng, `return self`); `predict` cùng `learning_rate` | 6.1, 6.2, 6.3, 6.4, 6.5, 6.7 |

Chấm bài: `python run.py 06`. Làm bài 1 trước vì bài 2 dùng lại nó. Bài 2, 3, 4 độc lập với nhau.
