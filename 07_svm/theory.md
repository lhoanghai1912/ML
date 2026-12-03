# 07 — Perceptron & Support Vector Machine

## Học xong module này bạn làm được gì

- Tính khoảng cách có dấu từ một điểm tới siêu phẳng; phân biệt margin của một mẫu với độ rộng lề `2/‖w‖`.
- Cài Perceptron, hiểu vì sao điều kiện cập nhật là `≤ 0` và vì sao nghiệm phụ thuộc thứ tự mẫu.
- Dẫn SVM lề cứng, lề mềm và dạng không ràng buộc với hinge loss; đổi qua lại giữa `λ` của bài tập và `C` của scikit-learn.
- Cài sub-gradient descent cho SVM tuyến tính và hiểu sub-gradient tại điểm gãy của hinge.
- Hiểu kernel trick, tính ma trận kernel RBF bằng vector hoá, đọc ảnh hưởng của `γ`; cài Kernel Perceptron.
- Làm hết 5 bài trong `exercises.py`.

## Cần biết trước

- Tích vô hướng, chuẩn, nhân ma trận, ma trận khoảng cách: module 00, mục 2. Broadcasting: module 00, mục 6.
- Đạo hàm, gradient, quy tắc chuỗi, tính lồi: module 00, mục 3. Gradient descent và learning rate: module 00, mục 4.
- Logistic regression và binary cross-entropy: module 02, mục 3; liên hệ giữa `λ` và `C`: module 02, mục 5.
- Vì sao không phạt bias và vì sao cần chuẩn hoá đặc trưng: module 01, mục 8.2 và mục 5.4.

## Bảng ký hiệu

| Ký hiệu | Nghĩa | Shape | Trong code |
|---|---|---|---|
| `n`, `d` | số mẫu, số đặc trưng | số | `X.shape` |
| `i`, `j` | chỉ số mẫu (hàng), chỉ số đặc trưng (cột); khi tính tay đếm từ 1, trong code đếm từ 0. Khi nói về kernel, `j` cũng là chỉ số mẫu thứ hai trong cặp `(xᵢ, xⱼ)` và ô `[i, j]` của ma trận kernel | | |
| `X` | ma trận đặc trưng, hàng i là mẫu thứ i | `(n, d)` | `X` |
| `xᵢ` | mẫu thứ i, viết thành vector cột; `xᵢᵀ` là hàng i của X | `(d,)` | `X[i]` |
| `x`, `z` | hai điểm bất kỳ (dùng khi nói về khoảng cách, kernel) | `(d,)` | |
| `u`, `v` | hai toạ độ của một điểm trong các ví dụ hai chiều | số | |
| `y` | nhãn, `yᵢ ∈ {−1, +1}` (không phải 0/1 như module 02) | `(n,)` | `y` |
| `w`, `b` | trọng số và bias; **không** gộp bias vào w | `(d,)`, số | `self.w`, `self.b` |
| `f(x)` | hàm quyết định `f(x) = wᵀx + b`; trên cả tập là `Xw + b` | số, `(n,)` | `decision_function(X)` |
| `sign(t)` | dấu của số t: +1 nếu `t ≥ 0`, −1 nếu `t < 0` (quy ước của bài: 0 → +1) | | |
| `mᵢ` | margin của mẫu i: `mᵢ = yᵢ·f(xᵢ)` | số | `margin` trong docstring bài 3 |
| `‖w‖`, `‖w‖²` | chuẩn Euclid `√(Σⱼ wⱼ²)` và bình phương của nó `Σⱼ wⱼ²` | số | `np.linalg.norm(w)`, `w @ w` |
| `η` | learning rate | số | `lr` |
| `λ` | hệ số regularization | số | `lam` |
| `C` | hệ số phạt vi phạm của SVM dạng scikit-learn, `λ = 1/(nC)` | số | `SVC(C=...)` |
| `ξᵢ` | biến slack: mức mẫu i vi phạm lề | số | |
| `hᵢ` | hinge loss của **một** mẫu: `hᵢ = max(0, 1 − mᵢ)` | số | |
| `J(w, b)` | hàm mục tiêu `(λ/2)‖w‖² + (1/n)Σᵢ hᵢ`, đúng thứ bài 1 tính | số | `hinge_loss(w, b, X, y, lam)` |
| `V` | tập các mẫu có `mᵢ < 1` (đang vi phạm lề) | | `active` trong docstring bài 3 |
| `φ(x)` | ánh xạ đặc trưng sang không gian mới có `d_φ` chiều | `(d_φ,)` | |
| `K(x, z)` | kernel `φ(x)ᵀφ(z)`; ma trận kernel có ô `[i, j]` là `K(xᵢ, xⱼ)` | số; ma trận | `rbf_kernel` |
| `γ` | tham số của kernel RBF, `γ > 0` | số | `gamma` |
| `αᵢ` | hệ số của mẫu i trong dạng đối ngẫu `f(x) = Σᵢ αᵢyᵢK(xᵢ, x) (+ b)` | `(n,)` | `alpha` |
| `⊙` | nhân từng phần tử của hai mảng cùng shape | | `*` |

Các ký hiệu chỉ dùng trong một đoạn (khoảng cách có dấu `δ`, cận `R`, `ρ` của Perceptron) được định nghĩa tại chỗ.

## Mục lục

1. Bài toán và hình học của siêu phẳng
2. Perceptron
3. SVM lề cứng
4. SVM lề mềm và hinge loss
5. Sub-gradient descent cho SVM tuyến tính
6. Kernel trick
7. Kernel RBF và tham số γ
8. Kernel Perceptron
9. Ưu, nhược, khi nào dùng
10. Lỗi hay gặp
11. scikit-learn

Cuối file: câu hỏi ôn tập, bài tính tay, bảng bài tập lập trình.

---

## 1. Bài toán và hình học của siêu phẳng

### 1.1. Phân loại tuyến tính với nhãn ±1

Module này giải bài toán phân loại nhị phân như module 02, nhưng nhãn được mã hoá là `−1` và `+1` thay cho 0 và 1. Mã hoá này làm công thức gọn: mô hình tính một con số `f(x) = wᵀx + b` rồi đoán `ŷ = sign(f(x))`, và mẫu i được đoán **đúng** khi `f(xᵢ)` cùng dấu với `yᵢ`, tức khi tích `yᵢ·f(xᵢ) > 0`. Tích này gọi là **margin** của mẫu i, ký hiệu `mᵢ`. Nếu dữ liệu của bạn có nhãn 0/1, đổi bằng `y = 2y − 1`.

- `mᵢ > 0`: đoán đúng; `mᵢ` càng lớn càng "chắc chắn".
- `mᵢ = 0`: điểm nằm đúng trên ranh giới. Quy ước `sign(0) = +1` của bài tập nghĩa là điểm đó được đoán lớp +1.
- `mᵢ < 0`: đoán sai.

**Bẫy NumPy:** `np.sign(0)` trả về `0`, không phải `+1`; nhãn 0 không khớp nhãn nào nên test so `predict(X) == y` tính là sai. Cả ba lớp trong bài tập dùng quy ước 0 → +1.

**Siêu phẳng.** Tập các điểm có `f(x) = 0` gọi là **siêu phẳng** (hyperplane): một đường thẳng khi d = 2, một mặt phẳng khi d = 3. Nó chia không gian thành hai nửa, `f > 0` (đoán +1) và `f < 0` (đoán −1). Hai tính chất cần nhớ:

- **w vuông góc với siêu phẳng.** Nếu x và x' cùng nằm trên siêu phẳng thì `wᵀx + b = wᵀx' + b = 0`, trừ nhau được `wᵀ(x − x') = 0`: w vuông góc với mọi đoạn nằm trong siêu phẳng. w chỉ về phía lớp +1.
- **b dời siêu phẳng.** Khi `b = 0`, siêu phẳng bắt buộc đi qua gốc toạ độ. Dữ liệu nằm xa gốc (test bài 2 và bài 3 dịch dữ liệu đi 5 đơn vị) cần b khác 0.

**Ví dụ chạy suốt bài.** Sáu điểm trong mặt phẳng, toạ độ `(u, v)`:

| Mẫu | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| `(u, v)` | (0, 0) | (−1, 2) | (−2, 0) | (2, 0) | (3, 2) | (4, 0) |
| `y` | −1 | −1 | −1 | +1 | +1 | +1 |

Hình dưới vẽ sáu điểm (số là tên mẫu), đường `p` là ranh giới Perceptron tìm được ở mục 2.2, đường `|` là ranh giới SVM ở mục 3.2, hai đường `:` là hai mép lề của SVM:

```
  2 |      2     :  p  |     :     5
    |            :  p  |     :
  1 |            :  p  |     :
    |            :  p  |     :
  0 |3           1  p  |     4           6
    +-------------------------------------> u
    -2    -1     0     1     2     3     4
```

### 1.2. Khoảng cách có dấu từ một điểm tới siêu phẳng

> **Nhắc lại — tích vô hướng và chuẩn** (chi tiết: module 00, mục 2). `wᵀx = Σⱼ wⱼxⱼ`; `wᵀw = ‖w‖²`. Vector `w/‖w‖` có độ dài 1 và cùng hướng với w.

Giả sử `w ≠ 0` (nếu w = 0 thì không có siêu phẳng). Lấy một điểm x bất kỳ, gọi `x_p` là chân đường vuông góc hạ từ x xuống siêu phẳng. Vì đoạn từ `x_p` tới x vuông góc với siêu phẳng, nó song song với w:

```
x = x_p + δ · w/‖w‖           (δ là khoảng cách có dấu: dương nếu x ở phía w chỉ tới)
```

Nhân hai vế với `wᵀ` rồi cộng b, dùng `wᵀx_p + b = 0` (vì `x_p` nằm trên siêu phẳng) và `wᵀw = ‖w‖²`:

```
wᵀx + b = (wᵀx_p + b) + δ · wᵀw/‖w‖ = 0 + δ·‖w‖
⇒  δ = f(x) / ‖w‖          khoảng cách (không dấu) = |f(x)| / ‖w‖
```

Hai hệ quả:

- `|f(x)|` **không phải** là khoảng cách; phải chia cho `‖w‖`. Ví dụ `w = (3, 4)`, `b = −5`, điểm `(2, 1)`: `f = 6 + 4 − 5 = 5`, `‖w‖ = 5`, khoảng cách bằng 1.
- Nhân cả w và b với cùng một số `c > 0` không đổi siêu phẳng và không đổi δ, nhưng nhân f(x) lên c lần. Vậy cùng một siêu phẳng có vô số cách viết `(w, b)`; SVM sẽ dùng sự tự do này ở mục 3.1.

Nhân δ với nhãn được `yᵢ·δᵢ = mᵢ/‖w‖`, gọi là **margin hình học** của mẫu i: dương khi mẫu nằm đúng phía, và khi đó bằng đúng khoảng cách tới siêu phẳng.

## 2. Perceptron

### 2.1. Luật học (bài 2)

Phân loại tuyến tính `ŷ = sign(wᵀx + b)`, y ∈ {−1, +1}. Luật học: với mỗi mẫu bị sai (`y(wᵀx + b) ≤ 0`): `w ← w + ηyx`, `b ← b + ηy`. Hội tụ nếu dữ liệu tách được tuyến tính, nhưng nghiệm tuỳ thứ tự mẫu — mọi siêu phẳng tách được đều "tốt như nhau". SVM chọn siêu phẳng **tốt nhất**.

Perceptron (Rosenblatt, 1958) duyệt lần lượt từng mẫu; một lượt qua hết n mẫu gọi là một **epoch**. Gặp mẫu có `mᵢ ≤ 0` thì sửa w, b; gặp mẫu đúng thì bỏ qua.

**Vì sao cập nhật giúp mẫu đó.** Margin mới của mẫu vừa bị sai, dùng `yᵢ² = 1`:

```
yᵢ·[(w + ηyᵢxᵢ)ᵀxᵢ + (b + ηyᵢ)] = yᵢ(wᵀxᵢ + b) + η·yᵢ²·(‖xᵢ‖² + 1) = mᵢ + η(‖xᵢ‖² + 1)
```

Với `η > 0`, margin của mẫu đó tăng thêm `η(‖xᵢ‖² + 1) > 0`: siêu phẳng bị kéo về phía làm mẫu này đúng hơn. Một bước chưa chắc sửa xong mẫu đó và có thể làm hỏng mẫu khác, nên phải lặp nhiều epoch.

**Vì sao điều kiện là `≤ 0` chứ không phải `< 0`.** Bài 2 khởi tạo `w = 0`, `b = 0`, nên lúc đầu mọi `mᵢ = 0`. Với điều kiện `< 0`, không mẫu nào được coi là sai, w đứng yên mãi ở 0. Điều kiện `≤ 0` coi điểm nằm đúng trên ranh giới là sai, nên mẫu đầu tiên luôn kích hoạt một lần cập nhật.

**η không đổi kết quả khi khởi tạo bằng 0.** Mỗi lần cập nhật cộng `η·yᵢxᵢ` vào w và `η·yᵢ` vào b, nên sau mọi bước, w và b đều bằng η nhân với giá trị ứng với `η = 1`. Điều kiện `mᵢ ≤ 0` không đổi khi nhân f với số dương η, nên dãy cập nhật và nhãn dự đoán giống hệt nhau với mọi `η > 0`.

### 2.2. Ví dụ số

Chạy Perceptron trên sáu điểm ở mục 1.1 theo thứ tự 1 → 6, `η = 1`, bắt đầu `w = (0, 0)`, `b = 0`. Cột f và m tính bằng w, b **trước** khi xét mẫu đó; cột w, b là giá trị **sau** khi xét:

| Epoch | Mẫu | `f(xᵢ)` | `mᵢ` | Cập nhật? | w | b |
|---|---|---|---|---|---|---|
| 1 | 1 | 0 | 0 | có | (0, 0) | −1 |
| 1 | 2 | −1 | 1 | không | (0, 0) | −1 |
| 1 | 3 | −1 | 1 | không | (0, 0) | −1 |
| 1 | 4 | −1 | −1 | có | (2, 0) | 0 |
| 1 | 5 | 6 | 6 | không | (2, 0) | 0 |
| 1 | 6 | 8 | 8 | không | (2, 0) | 0 |
| 2 | 1 | 0 | 0 | có | (2, 0) | −1 |
| 2 | 2–6 | | > 0 | không | (2, 0) | −1 |

Mẫu 1 nằm ở gốc nên lần cập nhật đầu chỉ đổi b (`w ← w + (−1)·(0, 0)`). Epoch 3 không còn mẫu sai nên dừng sớm, với `w = (2, 0)`, `b = −1`: ranh giới `2u − 1 = 0`, tức `u = 0.5` (đường `p` trên hình mục 1.1). Mọi mẫu đã đúng, nhưng margin hình học của mẫu 1 chỉ là `|2·0 − 1|/‖(2, 0)‖ = 0.5`, còn mẫu 4 là `|2·2 − 1|/2 = 1.5`: ranh giới nằm sát lớp −1. Perceptron dừng ngay khi tách được, không cố đặt ranh giới ở giữa; đổi thứ tự duyệt có thể ra ranh giới khác.

### 2.3. Khi nào hội tụ

Câu "hội tụ nếu dữ liệu tách được tuyến tính" có điều kiện chính xác như sau (định lý Novikoff). Ghép bias vào cuối mỗi vector: `[w, b]` có `d + 1` phần tử, `[xᵢ, 1]` cũng vậy. Giả sử tồn tại `[w*, b*]` có chuẩn bằng 1 và một số `ρ > 0` sao cho `yᵢ(w*ᵀxᵢ + b*) ≥ ρ` với mọi i (tách được **ngặt**, có khoảng hở ρ), và đặt `R = maxᵢ ‖[xᵢ, 1]‖`. Khi đó Perceptron khởi tạo bằng 0 cập nhật **nhiều nhất `(R/ρ)²` lần**, với mọi thứ tự duyệt và mọi `η > 0`. Vậy nếu `n_epochs` đủ lớn, sẽ có một epoch không còn mẫu sai và thuật toán dừng.

<details><summary>Chứng minh ngắn</summary>

Viết `θ = [w, b]`, `θ* = [w*, b*]`, `x̂ᵢ = [xᵢ, 1]`. Mỗi lần cập nhật ở mẫu i có `θ ← θ + ηyᵢx̂ᵢ` và trước đó `yᵢθᵀx̂ᵢ ≤ 0`.

1. `θ*ᵀθ` tăng ít nhất `ηρ` mỗi lần, vì `θ*ᵀ(ηyᵢx̂ᵢ) = η·yᵢθ*ᵀx̂ᵢ ≥ ηρ`. Sau k lần: `θ*ᵀθ ≥ kηρ`.
2. `‖θ‖²` tăng nhiều nhất `η²R²` mỗi lần: `‖θ + ηyᵢx̂ᵢ‖² = ‖θ‖² + 2η·yᵢθᵀx̂ᵢ + η²‖x̂ᵢ‖² ≤ ‖θ‖² + η²R²` vì số hạng giữa ≤ 0. Sau k lần: `‖θ‖ ≤ √k·ηR`.
3. Bất đẳng thức Cauchy–Schwarz `θ*ᵀθ ≤ ‖θ*‖·‖θ‖ = ‖θ‖` cho `kηρ ≤ √k·ηR`, tức `k ≤ (R/ρ)²`.
</details>

Ví dụ sáu điểm: `[w*, b*] = [(1, 0), −1]/√2` cho margin nhỏ nhất `1/√2`, tức `ρ = 1/√2 ≈ 0.707`; `R = ‖(4, 0, 1)‖ = √17`. Cận là `17/(1/2) = 34` lần cập nhật; thực tế chỉ cần 3. Cận thường rất lỏng, nhưng cho thấy khoảng hở ρ càng nhỏ thì càng có thể cần nhiều bước.

Khi dữ liệu **không** tách được, luôn còn mẫu sai, w nhảy qua lại mãi và kết quả tuỳ vào lúc dừng; vì vậy bài 2 có giới hạn `n_epochs`.

### 2.4. Quy ước bài 2 (`Perceptron`)

- `fit`: khởi tạo `w` là vector 0 kiểu float shape `(d,)`, `b = 0`. Lặp tối đa `n_epochs` epoch, mỗi epoch duyệt mẫu theo đúng thứ tự trong X, điều kiện `≤ 0`, cập nhật **cả** w và b. Một epoch không có mẫu sai thì dừng sớm.
- w phải là mảng float: mảng số nguyên cộng tại chỗ với số thực sẽ báo lỗi.
- `predict(X)`: `sign(Xw + b)` với quy ước 0 → +1, trả shape `(n,)` gồm −1 và +1.
- `fit` phải **`return self`**: test gọi nối chuỗi `Perceptron(...).fit(X, y).predict(X)`; thiếu dòng này `fit` trả `None` và test báo `AttributeError`.
- Test đòi đúng 100% trên tập train gồm hai đám mây tách được, rồi lặp lại sau khi dịch dữ liệu 5 đơn vị khỏi gốc (không cập nhật b thì hỏng).

## 3. SVM lề cứng

### 3.1. Từ "lề lớn nhất" tới bài toán tối ưu

Dữ liệu tách được có vô số siêu phẳng tách; Perceptron trả về cái đầu tiên nó gặp. Trực giác: điểm mới thường nằm gần các điểm train cùng lớp, nên siêu phẳng cách xa **cả hai** lớp nhất chịu nhiễu tốt nhất. **Lề** (margin) là dải rỗng hai bên siêu phẳng, không chứa điểm train nào; SVM (Support Vector Machine) chọn siêu phẳng có lề rộng nhất.

Khoảng cách từ điểm tới siêu phẳng: `|wᵀx + b| / ‖w‖`. Chuẩn hoá để điểm gần nhất có `y(wᵀx + b) = 1` → lề = `2/‖w‖`. Tối đa lề ⇔:

```
min ½‖w‖²    s.t.  yᵢ(wᵀxᵢ + b) ≥ 1  ∀i
```

Dẫn từng bước (ký hiệu `s.t.` đọc là "với ràng buộc", `∀i` là "với mọi i"):

1. **Điều kiện:** dữ liệu tách được tuyến tính ngặt, tức có `(w, b)` với mọi `mᵢ > 0`. Nếu không, không `(w, b)` nào thoả ràng buộc và bài toán vô nghiệm; khi đó dùng lề mềm (mục 4).
2. Theo mục 1.2, nhân `(w, b)` với `c > 0` không đổi siêu phẳng. Chọn c sao cho `minᵢ mᵢ = 1`. Khi đó mọi ràng buộc `mᵢ ≥ 1` đều đúng, và điểm gần nhất mỗi phía có khoảng cách `1/‖w‖`.
3. Hai mép lề là `f(x) = +1` và `f(x) = −1`, cách siêu phẳng `1/‖w‖` mỗi bên, nên độ rộng lề là `2/‖w‖`.
4. Làm lớn nhất `2/‖w‖` tương đương làm nhỏ nhất `‖w‖`, tương đương làm nhỏ nhất `½‖w‖²` (bình phương có đạo hàm ở mọi nơi; ½ để đạo hàm gọn).

Hàm `½‖w‖²` lồi, các ràng buộc tuyến tính theo `(w, b)`, nên bài toán lồi: mọi cực tiểu địa phương là toàn cục, và w tối ưu là duy nhất.

Các điểm nằm đúng trên lề là **support vectors** — chỉ chúng quyết định siêu phẳng; xoá các điểm khác không thay đổi gì.

### 3.2. Ví dụ số: lề cứng trên sáu điểm

Nghiệm là `w = (1, 0)`, `b = −1`, tức ranh giới `u = 1` (đường `|` trên hình mục 1.1). Kiểm ràng buộc `mᵢ = yᵢ(u − 1)`:

| Mẫu | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| `f(xᵢ) = u − 1` | −1 | −2 | −3 | 1 | 2 | 3 |
| `mᵢ` | 1 | 2 | 3 | 1 | 2 | 3 |

Mọi `mᵢ ≥ 1`, độ rộng lề `2/‖w‖ = 2`. **Vì sao không rộng hơn được:** mẫu 1 `(0, 0)` và mẫu 4 `(2, 0)` khác lớp, cách nhau 2, và phải nằm ở hai bên dải lề, nên dải không thể rộng hơn 2. Nghiệm trên đạt đúng 2 nên là tối ưu.

Mẫu 1 và mẫu 4 có `mᵢ = 1`, nằm trên hai mép lề: đó là hai support vector. Xoá mẫu 2, 3, 5, 6 rồi giải lại vẫn ra `u = 1`. So với Perceptron ở mục 2.2 (margin hình học nhỏ nhất 0.5), SVM cách mỗi lớp 1 đơn vị.

## 4. SVM lề mềm và hinge loss

### 4.1. Biến slack

Dữ liệu thật hiếm khi tách được hoàn toàn. Thêm vào ví dụ **mẫu 7** `(3, 1)` nhãn −1, lọt giữa các điểm lớp +1: không đường thẳng nào tách được bảy điểm, lề cứng vô nghiệm. Lề mềm cho phép từng mẫu vi phạm lề, nhưng phải trả giá.

Cho phép vi phạm với biến slack ξᵢ:

```
min ½‖w‖² + C Σ ξᵢ    s.t.  yᵢ(wᵀxᵢ + b) ≥ 1 − ξᵢ, ξᵢ ≥ 0
```

`ξᵢ` đo mẫu i thiếu bao nhiêu so với yêu cầu `mᵢ ≥ 1`:

| `ξᵢ` | `mᵢ` | Vị trí của mẫu |
|---|---|---|
| 0 | `≥ 1` | đúng phía, ngoài lề hoặc trên mép lề |
| giữa 0 và 1 | giữa 0 và 1 | đúng phía nhưng lọt vào trong lề |
| 1 | 0 | nằm trên siêu phẳng |
| > 1 | < 0 | sai phía (đoán sai) |

`C > 0` cân hai mục tiêu: lề rộng (`½‖w‖²` nhỏ) và ít vi phạm (`Σ ξᵢ` nhỏ).

### 4.2. Từ ràng buộc tới hinge loss

**Bước 1.** Cố định `(w, b)`. Ràng buộc đòi `ξᵢ ≥ 1 − mᵢ` và `ξᵢ ≥ 0`; hàm mục tiêu muốn ξᵢ nhỏ nhất, nên chọn đúng `ξᵢ = max(0, 1 − mᵢ)`.

**Bước 2.** Thế vào, bài toán còn hai biến w, b và không còn ràng buộc: `½‖w‖² + C Σᵢ max(0, 1 − mᵢ)`.

**Bước 3.** Chia cả hàm cho `nC > 0` (không đổi nghiệm): `(1/(2nC))‖w‖² + (1/n) Σᵢ max(0, 1 − mᵢ)`. Đặt `λ = 1/(nC)`:

Tương đương bài toán không ràng buộc:

```
min  (λ/2)‖w‖² + (1/n) Σ max(0, 1 − yᵢ(wᵀxᵢ + b))      (hinge loss, λ = 1/(nC))
```

Chú ý về tên gọi: chữ "hinge loss" trong dòng trên chỉ **cả** hàm mục tiêu. Trong file này, **hinge loss** là loss của một mẫu `hᵢ = max(0, 1 − mᵢ)` ("hinge" là bản lề: đồ thị gãy tại `mᵢ = 1`), còn cả hàm là `J(w, b) = (λ/2)‖w‖² + (1/n)Σᵢ hᵢ`. Hàm `hinge_loss(w, b, X, y, lam)` của bài 1 tính **J**, tức gồm cả số hạng regularization.

- **C lớn** (λ nhỏ): phạt vi phạm nặng → lề hẹp, dễ overfit.
- **C nhỏ** (λ lớn): lề rộng, chấp nhận lỗi, regularization mạnh.

b không bị phạt, cùng lý do như Ridge (module 01, mục 8.2): phạt b làm kết quả phụ thuộc vị trí gốc toạ độ.

**Ví dụ số trên bảy mẫu.** Giải bằng `SVC(kernel="linear", C=C)` của scikit-learn, `λ = 1/(7C)`:

| C | λ | w | b | độ rộng lề `2/‖w‖` | support vector | `ξ₇` |
|---|---|---|---|---|---|---|
| 10 | 0.0143 | (1.0000, −0.5000) | −1.0000 | 1.7889 | mẫu 1, 4, 5, 7 | 2.5000 |
| 1 | 0.1429 | (0.6154, 0.0769) | −1.0000 | 3.2249 | mẫu 1, 4, 5, 7 | 1.9231 |
| 0.1 | 1.4286 | (0.4069, 0.0172) | −0.6276 | 4.9108 | mẫu 1, 2, 4, 5, 6, 7 | 1.6103 |

Mẫu 7 luôn bị đoán sai (`ξ₇ > 1`). C nhỏ đi thì lề rộng ra, nhiều mẫu nằm trong lề hơn nên nhiều support vector hơn. Ở đây **support vector** gồm mọi mẫu nằm trên mép lề, trong lề hoặc sai phía (mục 6.3 nói chính xác hơn).

### 4.3. Tính J bằng tay (bài 1)

Lấy `w = (1, 0)`, `b = −1` (nghiệm lề cứng của sáu điểm) và `λ = 0.1`, tính J trên bảy mẫu:

```
m = y ⊙ (Xw + b) = [1, 2, 3, 1, 2, 3, −2]        (mẫu 7: f = 3 − 1 = 2, y = −1)
h = max(0, 1 − m) = [0, 0, 0, 0, 0, 0, 3]
(1/n)Σ h = 3/7 ≈ 0.4286        (λ/2)‖w‖² = 0.05 · 1 = 0.05
J = 0.05 + 3/7 ≈ 0.4786
```

Sáu mẫu đầu ngoài lề, chỉ mẫu 7 góp loss. Quy ước bài 1:

- Lấy **trung bình** hinge (chia n), không lấy tổng; số hạng regularization có hệ số **½**: `(lam/2)·‖w‖²`. Với `lam = 0`, J chỉ còn hinge trung bình. Test kiểm cả `lam = 0` và `lam = 2` trên bộ số của bài tính tay B1.
- Trả về **một số**. Vector hoá: tính cả vector margin shape `(n,)` bằng `Xw + b` rồi nhân từng phần tử với y; `np.maximum(0, ·)` lấy max theo từng phần tử (khác `np.max`, vốn lấy phần tử lớn nhất của cả mảng).
- Bẫy shape: nếu y có shape `(n, 1)` còn `Xw + b` shape `(n,)`, phép nhân broadcast thành ma trận `(n, n)` mà không báo lỗi. Giữ y shape `(n,)`.

### 4.4. So sánh với 0-1 loss và logistic loss

So sánh loss: hinge = 0 khi mẫu đúng và nằm ngoài lề (không quan tâm nữa); logistic loss luôn > 0 (luôn muốn tự tin hơn). → SVM chỉ phụ thuộc support vectors, cho ra nghiệm thưa.

Cả ba loss dưới đây là hàm của margin m (module 02, mục 3 viết logistic loss theo m là `log(1 + e^{−m})`, log tự nhiên). **0-1 loss** là thứ ta thật sự muốn nhỏ: bằng 1 khi đoán sai (`m ≤ 0`, tính cả điểm nằm trên ranh giới), 0 khi đúng. Nó không lồi và có đạo hàm bằng 0 ở hầu hết mọi nơi, nên không tối ưu trực tiếp được; hinge và logistic là hai cách thay nó bằng hàm lồi.

| m | −2 | −1 | 0 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|
| 0-1 loss | 1 | 1 | 1 | 0 | 0 | 0 |
| hinge `max(0, 1 − m)` | 3 | 2 | 1 | 0.5 | 0 | 0 |
| logistic `log(1 + e^{−m})` | 2.1269 | 1.3133 | 0.6931 | 0.4741 | 0.3133 | 0.1269 |

```
 3.0 |hh
     |  hh
     |    hh
     |l     hh
 2.0 | ll     hh
     |   ll     hh
     |     lll    hh
     |        lll   hh
 1.0 |###########***##*h
     |              llllhh
     |                  ll**l
     |                      h*lllllllll
 0.0 |                 #######*****************
     +-----------------------------------------> m
     -2      -1       0       1       2       3
```

(`#` = 0-1 loss, `h` = hinge, `l` = logistic, `*` = hai đường rơi vào cùng một ô.)

- Hinge luôn ≥ 0-1 loss, nên J (với λ = 0) là cận trên của tỉ lệ đoán sai trên train.
- Hinge bằng **đúng 0** khi `m ≥ 1`: mẫu đã đúng và đủ xa không góp gì vào loss lẫn gradient. Logistic không bao giờ bằng 0, nên mọi mẫu đều kéo nghiệm một chút.
- Khi m rất âm, cả hai tăng gần như tuyến tính (cỡ `−m`), nên mức nhạy với điểm sai nặng tương tự nhau.
- Logistic có đạo hàm ở mọi nơi và cho xác suất có ý nghĩa qua sigmoid (module 02); hinge chỉ cho dấu và khoảng cách.

## 5. Sub-gradient descent cho SVM tuyến tính

### 5.1. Sub-gradient

J lồi nhưng hinge có điểm gãy tại `m = 1`, nơi không có đạo hàm. Gradient descent (module 00, mục 4) cần một "hướng dốc" ở mọi điểm, nên ta dùng **sub-gradient**.

> **Nhắc lại — tính lồi** (chi tiết: module 00, mục 3). Hàm g lồi khi đoạn thẳng nối hai điểm bất kỳ trên đồ thị nằm trên (hoặc chạm) đồ thị. Với hàm lồi có đạo hàm, tiếp tuyến tại mọi điểm nằm dưới đồ thị.

Với hàm lồi một biến g, số s là một **sub-gradient** của g tại `t₀` nếu đường thẳng đi qua `(t₀, g(t₀))` với hệ số góc s nằm dưới đồ thị: `g(t) ≥ g(t₀) + s·(t − t₀)` với mọi t. Nơi g có đạo hàm, sub-gradient duy nhất là đạo hàm. Tại điểm gãy có cả một khoảng:

- `g(t) = |t|` tại `t = 0`: mọi `s ∈ [−1, 1]` đều được.
- `h(m) = max(0, 1 − m)`: đạo hàm là −1 khi `m < 1`, là 0 khi `m > 1`; tại `m = 1` mọi `s ∈ [−1, 0]` đều được.

Docstring bài 3 chọn **0** tại `m = 1`: chỉ mẫu có `m < 1` mới góp gradient. Chọn số khác trong `[−1, 0]` cũng hợp lệ về toán, nhưng bài tập dùng quy ước này.

### 5.2. Sub-gradient của J dạng batch

Theo quy tắc chuỗi, `mᵢ = yᵢ(wᵀxᵢ + b)` có `∂mᵢ/∂w = yᵢxᵢ` và `∂mᵢ/∂b = yᵢ`. Nhân với sub-gradient của h theo m (−1 hoặc 0):

Sub-gradient của hinge với một mẫu (margin `mᵢ = yᵢ(wᵀxᵢ + b)`):
- nếu `mᵢ < 1`: `∂/∂w = λw − yᵢxᵢ`, `∂/∂b = −yᵢ`
- ngược lại: `∂/∂w = λw`, `∂/∂b = 0`

Hai dòng trên là sub-gradient của `(λ/2)‖w‖² + hᵢ`, tức hàm mục tiêu khi chỉ có một mẫu. J lấy **trung bình** n số hạng như vậy; trung bình của n lần `λw` vẫn là `λw`, nên với `V = {i : mᵢ < 1}`:

```
∇_w J = λw − (1/n) Σ_{i ∈ V} yᵢxᵢ        shape: (d,) − (d,)
∇_b J =    − (1/n) Σ_{i ∈ V} yᵢ          số; không có λ vì b không bị phạt
```

Viết dạng ma trận: lấy các hàng của X và phần tử của y thuộc V (mặt nạ boolean, module 00, mục 6), thì `Σ_{i∈V} yᵢxᵢ` là vector `(|V|,)` nhân ma trận `(|V|, d)`, ra `(d,)`.

Khi V rỗng (mọi mẫu ngoài lề), gradient chỉ còn `λw`: mỗi bước co w lại, lề rộng ra, cho tới khi có mẫu chạm mép lề. Tại nghiệm, lực "co w" và lực "đẩy mẫu ra ngoài lề" cân nhau.

### 5.3. Ví dụ số

Sáu điểm ở mục 1.1, `λ = 0.1`, `η = 0.1`, bắt đầu `w = (0, 0)`, `b = 0`. Bước 1 tính tay: mọi `mᵢ = 0 < 1` nên V gồm cả 6 mẫu.

```
Σ yᵢxᵢ = (2,0) + (3,2) + (4,0) − [(0,0) + (−1,2) + (−2,0)] = (9,2) − (−3,2) = (12, 0)
∇_w J = 0.1·(0, 0) − (12, 0)/6 = (−2, 0)        ∇_b J = −(1 + 1 + 1 − 1 − 1 − 1)/6 = 0
w ← (0, 0) − 0.1·(−2, 0) = (0.2, 0)              b ← 0
```

Lặp tiếp (cột cuối đếm số mẫu có `mᵢ < 1` tại w, b của dòng đó):

| k | w | b | `J(w, b)` | số mẫu trong V |
|---|---|---|---|---|
| 0 | (0.0000, 0.0000) | 0.0000 | 1.0000 | 6 |
| 1 | (0.2000, 0.0000) | 0.0000 | 0.6020 | 6 |
| 2 | (0.3980, 0.0000) | 0.0000 | 0.3429 | 4 |
| 3 | (0.4774, −0.0333) | −0.0333 | 0.2581 | 4 |
| 5 | (0.5670, −0.0990) | −0.1000 | 0.1891 | 2 |
| 10 | (0.6044, −0.1585) | −0.2000 | 0.1529 | 1 |
| 50 | (0.8211, −0.1060) | −0.6167 | 0.0982 | 1 |
| 100 | (0.9901, −0.0642) | −1.0000 | 0.0525 | 1 |
| 200 | (1.0172, −0.0235) | −0.9833 | 0.0545 | 1 |
| 1000 | (0.9977, −0.0000) | −1.0000 | 0.0505 | 1 |

(k là số bước đã đi; `−0.0000` là số âm rất nhỏ đã làm tròn.) Nghiệm tiến về `w = (1, 0)`, `b = −1` với `J = 0.05`, trùng nghiệm lề cứng ở mục 3.2; `SVC(kernel="linear", C=1/(6·0.1))` cho đúng nghiệm đó. Chú ý J ở bước 200 **lớn hơn** ở bước 100: sub-gradient descent không đảm bảo J giảm mỗi bước, khác gradient descent trên hàm trơn với η nhỏ. Gần nghiệm, mẫu 1 và mẫu 4 liên tục ra vào V, w dao động quanh nghiệm.

### 5.4. Learning rate, hội tụ và chuẩn hoá

- Lý thuyết (chấp nhận, không chứng minh): với J lồi và sub-gradient bị chặn trên vùng đang xét, η **cố định** chỉ đưa J tốt nhất đã gặp về một vùng quanh cực tiểu, rộng cỡ tỉ lệ với η; muốn hội tụ hẳn phải giảm η dần (ví dụ `ηₖ = 1/(λk)` của thuật toán Pegasos). Bài 3 dùng η cố định; test chỉ đòi J cuối nằm trong 0.01 so với nghiệm của scikit-learn.
- Dữ liệu nằm xa gốc toạ độ làm w và b "kéo" lẫn nhau, mặt J là thung lũng dẹt và chéo, hội tụ chậm (cùng hiện tượng ở module 01, mục 5.4). Test `test_linear_svm_bias` dịch dữ liệu đi 5 đơn vị, nghiệm có `b ≈ −10`, nên phải chạy 8000 bước với `lr = 0.1`. Ngoài bài tập, chuẩn hoá đặc trưng trước khi huấn luyện.

### 5.5. Quy ước bài 3 (`LinearSVM`)

- Sau `fit` phải có **`self.w` shape `(d,)` và `self.b` là một số**. Docstring bài 3 nêu `self.loss_history`, `self.w`, `self.b`; test đọc thẳng `svm.w`, `svm.b` để tự tính J trên train, so với nghiệm `SVC(kernel="linear", C=1/(lam·n))`, và kiểm `svm.b < 0` ở dữ liệu dịch. Đặt tên khác (ví dụ `self.coef_`) là test báo `AttributeError`.
- Khởi tạo `w = 0`, `b = 0` là lựa chọn tự nhiên (docstring không bắt buộc). Mỗi bước dùng **toàn bộ** n mẫu (batch), sub-gradient đúng như mục 5.2, rồi `w ← w − η·∇_w J`, `b ← b − η·∇_b J`.
- `self.loss_history`: list, mỗi bước thêm một giá trị J; test đòi phần tử cuối nhỏ hơn phần tử đầu.
- `decision_function(X)` trả `Xw + b` shape `(n,)`; `predict` lấy sign với quy ước 0 → +1.
- `fit` phải **`return self`** (test gọi `LinearSVM(...).fit(X, y).predict(X)` và `.fit(X, y).w`).
- `test_svm_regularization` huấn luyện với `lam = 1.0` và `lam = 0.001` rồi đòi ‖w‖ của cái trước nhỏ hơn: λ lớn ép w nhỏ, lề rộng.

## 6. Kernel trick

### 6.1. Khi ranh giới không phải đường thẳng: ánh xạ đặc trưng

Ba điểm trên trục số `x = −1, 0, 1` với nhãn `+1, −1, +1`: lớp −1 nằm giữa, nên không ngưỡng nào tách được. Ánh xạ mỗi điểm thành `φ(x) = (x, x²)` được ba điểm `(−1, 1)`, `(0, 0)`, `(1, 1)` trong mặt phẳng, và đường ngang "toạ độ thứ hai = 0.5" tách được chúng. Mô hình vẫn tuyến tính, nhưng trên đặc trưng mới; trở về trục số, ranh giới thành hai ngưỡng.

Tương tự với dữ liệu hình tròn (test bài 5 dùng hai vòng tròn đồng tâm): với điểm `(u, v)`, đặt `φ(u, v) = (u², √2·uv, v²)`. Đường tròn bán kính 2, `u² + v² = 4`, thành `φ₁ + φ₃ = 4` (φ₁, φ₃ là toạ độ thứ nhất và thứ ba của φ), một mặt phẳng trong không gian φ. Đây là mẹo polynomial features của module 01, mục 6.

Cái giá: số chiều `d_φ` tăng rất nhanh. Với d = 100 đặc trưng, riêng các tích bậc 2 (`xⱼ·x_l` với `j ≤ l`) đã có `100·101/2 = 5050` cột.

### 6.2. Kernel: tích vô hướng mà không cần tính φ

Với `x = (u, v)`, `z = (u', v')` và φ như trên:

```
φ(x)ᵀφ(z) = u²u'² + 2·uv·u'v' + v²v'² = (uu' + vv')² = (xᵀz)²
```

Ví dụ `x = (1, 2)`, `z = (3, 1)`: `φ(x) = (1, 2√2, 4)`, `φ(z) = (9, 3√2, 1)`, tích vô hướng `9 + 12 + 4 = 25`; còn `xᵀz = 5`, bình phương cũng bằng 25. Tính `(xᵀz)²` chỉ tốn cỡ d phép nhân thay vì `d_φ`.

Một hàm `K(x, z)` gọi là **kernel** nếu tồn tại φ sao cho `K(x, z) = φ(x)ᵀφ(z)`. Điều kiện để một hàm là kernel (định lý Mercer, chấp nhận không chứng minh): với mọi tập điểm, ma trận kernel đối xứng và **nửa xác định dương**, tức `aᵀKa ≥ 0` với mọi vector a. Nếu một thuật toán chỉ dùng dữ liệu qua các tích vô hướng `xᵢᵀxⱼ`, thay chúng bằng `K(xᵢ, xⱼ)` là đủ để chạy thuật toán đó trong không gian φ mà không bao giờ tính φ. Đó là **kernel trick**.

### 6.3. Bài toán đối ngẫu của SVM

Bài toán đối ngẫu (dual) chỉ phụ thuộc tích vô hướng `xᵢᵀxⱼ`:

```
max Σαᵢ − ½ ΣΣ αᵢαⱼyᵢyⱼ xᵢᵀxⱼ    s.t. 0 ≤ αᵢ ≤ C, Σαᵢyᵢ = 0
f(x) = Σ αᵢ yᵢ K(xᵢ, x) + b       (αᵢ > 0 chỉ với support vectors)
```

Thay `xᵢᵀxⱼ` bằng kernel `K(xᵢ, xⱼ) = φ(xᵢ)ᵀφ(xⱼ)` = tích vô hướng trong không gian đặc trưng nhiều chiều (có khi vô hạn chiều) mà **không cần tính φ**.

Dẫn bài toán đối ngẫu cần nhân tử Lagrange, ngoài phạm vi module; ta chấp nhận kết quả và giữ ba ý:

- Nghiệm có dạng `w = Σᵢ αᵢyᵢxᵢ` (w là tổ hợp của các mẫu train), nên `f(x) = Σᵢ αᵢyᵢ xᵢᵀx + b`: dữ liệu chỉ xuất hiện qua tích vô hướng. Với kernel tuyến tính `K(x, z) = xᵀz`, dòng `f(x)` ở khối trên chính là `wᵀx + b`.
- Quan hệ giữa αᵢ và vị trí mẫu: `αᵢ = 0` thì mẫu không ảnh hưởng nghiệm, và mọi mẫu có `mᵢ > 1` đều có `αᵢ = 0`; `0 < αᵢ < C` thì mẫu nằm đúng trên mép lề (`mᵢ = 1`); `αᵢ = C` thì `mᵢ ≤ 1` (trên mép, trong lề hoặc sai phía). **Support vector** chính xác là mẫu có `αᵢ > 0`.
- Ví dụ sáu điểm: scikit-learn cho `α₁ = α₄ = 0.5`, các α khác bằng 0. Kiểm: `w = 0.5·(−1)·(0, 0) + 0.5·(+1)·(2, 0) = (1, 0)`, và `Σαᵢyᵢ = −0.5 + 0.5 = 0`, khớp mục 3.2.

### 6.4. Các kernel thường dùng

| Kernel | Công thức | |
|---|---|---|
| Linear | `xᵀz` | d lớn (văn bản) |
| Polynomial | `(γxᵀz + r)^p` | tương tác bậc p |
| RBF (Gaussian) | `exp(−γ‖x − z‖²)` | Mặc định cho phi tuyến |
| Sigmoid | `tanh(γxᵀz + r)` | ít dùng |

Trong bảng, `γ > 0`, `r ≥ 0` là hằng số, `p` là bậc nguyên dương; mục 6.2 là trường hợp `γ = 1`, `r = 0`, `p = 2`. Kernel sigmoid không phải lúc nào cũng thoả điều kiện Mercer, một lý do nó ít được dùng.

## 7. Kernel RBF và tham số γ

### 7.1. Công thức và ý nghĩa

```
K(x, z) = exp(−γ‖x − z‖²),   γ > 0
```

K nằm trong khoảng `(0, 1]`, bằng 1 khi `x = z` và giảm dần khi hai điểm xa nhau: K đo **độ giống nhau**. γ quyết định "giảm nhanh cỡ nào":

| γ | `‖x − z‖ = 0.5` | `‖x − z‖ = 1` | `‖x − z‖ = 2` |
|---|---|---|---|
| 0.5 | 0.8825 | 0.6065 | 0.1353 |
| 2 | 0.6065 | 0.1353 | 0.0003 |
| 10 | 0.0821 | 0.0000 | 0.0000 |

Tại khoảng cách `1/√γ`, K bằng `e^{−1} ≈ 0.368`; có thể coi `1/√γ` là bán kính ảnh hưởng của mỗi điểm.

**Vì sao φ của RBF có vô hạn chiều.** Khai triển `‖x − z‖² = ‖x‖² + ‖z‖² − 2xᵀz`:

```
exp(−γ‖x − z‖²) = exp(−γ‖x‖²) · exp(−γ‖z‖²) · exp(2γ xᵀz)
exp(2γ xᵀz) = Σ_{p=0}^{∞} (2γ)ᵖ (xᵀz)ᵖ / p!          (chuỗi Taylor của eᵗ)
```

Mỗi `(xᵀz)ᵖ` là kernel đa thức bậc p (mục 6.2, 6.4), nên RBF là tổng có trọng số dương của kernel đa thức **mọi** bậc: φ chứa đơn thức của mọi bậc, vô hạn chiều.

### 7.2. Vector hoá ma trận kernel (bài 4)

> **Nhắc lại — ma trận khoảng cách và broadcasting** (chi tiết: module 00, mục 2 và mục 6). `‖x − z‖² = ‖x‖² + ‖z‖² − 2xᵀz`. Một cột shape `(n_A, 1)` cộng một hàng shape `(1, n_B)` cho ma trận `(n_A, n_B)`. Kết quả có thể ra số âm rất nhỏ do sai số làm tròn, nên kẹp về ≥ 0.

Bài 4 nhận A shape `(n_A, d)` và B shape `(n_B, d)`, trả K shape `(n_A, n_B)` với `K[i, j] = exp(−γ‖Aᵢ − Bⱼ‖²)`, trong đó `Aᵢ` là hàng i của A, `Bⱼ` là hàng j của B. Docstring viết shape `(m, n)`: m là số hàng của A, n là số hàng của B (ở đây n **không** nhất thiết là số mẫu train). Ba bước:

```
D[i, j] = ‖Aᵢ‖²  +  ‖Bⱼ‖²  −  2·AᵢᵀBⱼ      cột (n_A, 1) + hàng (1, n_B) − (n_A, d)@(d, n_B)
D ← max(D, 0)                               kẹp từng phần tử
K = exp(−γ·D)                               (n_A, n_B)
```

Ví dụ `A = [[0, 0], [1, 1]]`, `B = [[1, 0], [0, 2], [1, 1]]`, `γ = 0.5`:

```
‖Aᵢ‖² = [0, 2] (cột)      ‖Bⱼ‖² = [1, 4, 2] (hàng)      ABᵀ = [[0, 0, 0], [1, 2, 2]]
D = [[0+1−0, 0+4−0, 0+2−0], [2+1−2, 2+4−4, 2+2−4]] = [[1, 4, 2], [1, 2, 0]]
K = exp(−0.5·D) = [[0.6065, 0.1353, 0.3679], [0.6065, 0.3679, 1.0000]]
```

Ô `[1, 2]` (đếm từ 0) bằng 1 vì hàng 1 của A trùng hàng 2 của B. Thiếu bước kẹp, ô như vậy có thể ra `1.0000000000000002` thay vì đúng 1. Đừng viết hai vòng lặp Python lồng nhau: chậm hơn nhiều so với một phép nhân ma trận. Test so kết quả với `sklearn.metrics.pairwise.rbf_kernel` (cùng công thức, cùng nghĩa của γ) và kiểm ví dụ của bài tính tay B3.

### 7.3. Ảnh hưởng của γ và cách chọn

RBF: γ lớn → mỗi điểm ảnh hưởng vùng hẹp → ranh giới ngoằn ngoèo (overfit). γ nhỏ → gần tuyến tính. Tinh chỉnh (C, γ) bằng grid search trên thang log.

Câu "γ nhỏ → gần tuyến tính" nên hiểu là: mỗi điểm ảnh hưởng một vùng rất rộng nên ranh giới rất trơn, ít uốn; khi kết hợp C phù hợp, nó tiến gần một SVM tuyến tính.

Ví dụ trên `make_moons` (hai hình bán nguyệt lồng nhau, có nhiễu, d = 2), 300 mẫu train, `StandardScaler` rồi `SVC(kernel="rbf", C=1)`. Cột "acc CV" là accuracy trung bình của 5-fold cross-validation **chỉ trên tập train** (module 03, mục 7); code ở mục 11.

| γ | acc train | acc CV | số support vector (trên 300) |
|---|---|---|---|
| 0.01 | 0.840 | 0.837 | 168 |
| 0.1 | 0.857 | 0.850 | 124 |
| 1 | 0.913 | 0.907 | 99 |
| 10 | 0.923 | 0.887 | 187 |
| 100 | 0.980 | 0.807 | 290 |

- γ nhỏ: ranh giới gần thẳng, không uốn theo hình bán nguyệt (underfit); lề rộng nên nhiều mẫu nằm trong lề, nhiều support vector.
- γ lớn: mỗi support vector chỉ ảnh hưởng một vùng nhỏ quanh nó, ranh giới bao quanh từng điểm. Accuracy train lên 0.980 nhưng CV tụt còn 0.807 (overfit); 290/300 mẫu thành support vector.
- C lớn cũng làm ranh giới bám dữ liệu hơn, nên chọn cặp (C, γ) cùng lúc trên lưới thang log bằng cross-validation trên train (mục 11).

Mặc định `gamma="scale"` của scikit-learn đặt `γ = 1/(d·Var(X))`, với `Var(X)` là phương sai của **mọi phần tử** trong X train; sau `StandardScaler` thì `Var(X) ≈ 1` nên `γ ≈ 1/d` (0.5 trong ví dụ trên). Lựa chọn `gamma="auto"` đặt `γ = 1/d`.

## 8. Kernel Perceptron

### 8.1. Perceptron viết theo các mẫu

Ở mục 2.1, mỗi lần cập nhật cộng `η·yᵢxᵢ` vào w. Bắt đầu từ `w = 0`, gọi `αᵢ` là **số lần** mẫu i kích hoạt cập nhật, thì luôn có:

```
w = η Σᵢ αᵢyᵢxᵢ        b = η Σᵢ αᵢyᵢ
f(x) = η (Σᵢ αᵢyᵢ xᵢᵀx + Σᵢ αᵢyᵢ)
```

Bỏ η (không đổi nhãn dự đoán, mục 2.1) và bỏ bias như docstring bài 5, còn `f(x) = Σᵢ αᵢyᵢ xᵢᵀx`: dữ liệu chỉ xuất hiện qua tích vô hướng. Thay bằng kernel:

```
f(x) = Σᵢ αᵢ yᵢ K(xᵢ, x)
Huấn luyện: duyệt i = 1..n;  nếu yᵢ · Σⱼ αⱼyⱼK(xⱼ, xᵢ) ≤ 0  thì  αᵢ ← αᵢ + 1
```

Đây là Perceptron không bias chạy trong không gian φ, nhưng chỉ lưu n số αᵢ thay vì vector w có `d_φ` (có thể vô hạn) phần tử. Lúc đầu mọi `αᵢ = 0` nên `f = 0`, và điều kiện `≤ 0` làm mẫu đầu tiên luôn được cập nhật (như mục 2.1).

- αᵢ cùng vai trò hệ số của mẫu i như trong SVM đối ngẫu (mục 6.3), nhưng ở đây là số nguyên đếm lỗi, không có cận trên C, và thuật toán không tìm lề lớn nhất.
- Muốn có bias, cộng hằng số 1 vào kernel (`K + 1` tương ứng thêm một đặc trưng luôn bằng 1 vào φ). Bài 5 làm đúng docstring, **không** có bias; RBF đủ linh hoạt cho dữ liệu hình tròn của test.

### 8.2. Ví dụ số một chiều

Ba điểm ở mục 6.1: `x = [−1, 0, 1]`, `y = [+1, −1, +1]`, RBF với `γ = 1`. Ma trận kernel (ô `[i, j]` là `exp(−(xᵢ − xⱼ)²)`, đếm từ 1):

```
K = [[1,      0.3679, 0.0183],
     [0.3679, 1,      0.3679],
     [0.0183, 0.3679, 1     ]]
```

| Epoch | i | `f(xᵢ) = Σⱼ αⱼyⱼK[j, i]` | `yᵢ·f(xᵢ) ≤ 0`? | α sau bước |
|---|---|---|---|---|
| 1 | 1 | 0 | có | [1, 0, 0] |
| 1 | 2 | 0.3679 | có (`−0.3679`) | [1, 1, 0] |
| 1 | 3 | `0.0183 − 0.3679 = −0.3496` | có | [1, 1, 1] |
| 2 | 1 | `1 − 0.3679 + 0.0183 = 0.6504` | không | [1, 1, 1] |
| 2 | 2 | `0.3679 − 1 + 0.3679 = −0.2642` | không (`0.2642`) | [1, 1, 1] |
| 2 | 3 | 0.6504 | không | [1, 1, 1] |

Epoch 2 không có lỗi nên α không đổi nữa: `α = [1, 1, 1]`. Dự đoán điểm mới t bằng `f(t) = e^{−(t+1)²} − e^{−t²} + e^{−(t−1)²}`:

| t | −1.5 | −0.5 | 0 | 0.5 | 1.5 | 3 |
|---|---|---|---|---|---|---|
| f(t) | 0.6753 | 0.1054 | −0.2642 | 0.1054 | 0.6753 | 0.0182 |
| nhãn | +1 | +1 | −1 | +1 | +1 | +1 |

Vùng đoán −1 là khoảng quanh 0, từ khoảng −0.412 tới 0.412: hai ngưỡng, điều Perceptron tuyến tính trên trục số không làm được. Ở xa mọi điểm train (t = 3), mọi `K` gần 0 nên `f` gần 0 và dấu của nó gần như tuỳ hứng: kernel RBF không ngoại suy được xa dữ liệu.

### 8.3. Quy ước bài 5 (`KernelPerceptron`) và chi phí

- `fit`: `alpha` là mảng `(n,)` khởi tạo 0; tính ma trận kernel `n × n` **một lần** trước vòng lặp bằng `rbf_kernel` của bài 4 (với RBF, ma trận đối xứng nên `K[j, i] = K[i, j]`). Duyệt mẫu theo thứ tự, điều kiện `≤ 0`, mỗi lần sai cộng đúng 1 vào `alpha[i]`.
- Docstring nói lặp `n_epochs` epoch; dừng sớm khi một epoch không lỗi cũng cho cùng α, vì từ đó α không đổi nữa.
- `predict(X_new)` cần X, y của tập train và `alpha`, nên `fit` phải giữ lại chúng (tên thuộc tính tuỳ bạn). Cần ma trận kernel giữa n mẫu train và `n_new` điểm mới, rồi cộng có trọng số `αᵢyᵢ` theo chiều của mẫu train; nhớ shape là `(n, n_new)` hay `(n_new, n)` tuỳ thứ tự bạn truyền vào `rbf_kernel`. Kết quả shape `(n_new,)`, gồm −1, +1 với quy ước 0 → +1.
- `fit` phải **`return self`** (test gọi `KernelPerceptron(...).fit(X, y).predict(X)`).
- Test dùng `make_circles` (hai vòng tròn đồng tâm, train và test sinh riêng), `gamma = 2.0`, 20 epoch; đòi `predict` trả shape `(số điểm test,)`, accuracy test > 0.95 và lớn hơn accuracy của Perceptron tuyến tính cộng 0.2.
- Chi phí: ma trận kernel tốn `n²` ô bộ nhớ (n = 100000 điểm cần `10¹⁰` ô × 8 byte = 80 GB); mỗi epoch `O(n²)`; dự đoán `n_new` điểm tốn `O(n·n_new·d)`. Kernel SVM có cùng giới hạn, nên kernel method hợp với n vừa và nhỏ.

## 9. Ưu, nhược, khi nào dùng

- Ưu: mạnh với dữ liệu vừa và nhỏ, số chiều cao; nghiệm toàn cục (bài toán lồi); kernel linh hoạt.
- Nhược: huấn luyện kernel SVM O(n²)–O(n³) → không hợp n > ~100k; cần chuẩn hoá; không ra xác suất trực tiếp (cần Platt scaling); khó diễn giải với kernel phi tuyến.

**Platt scaling** là fit thêm một logistic regression một biến trên điểm `f(x)` để đổi nó thành xác suất (`SVC(probability=True)`, chậm hơn vì dùng cross-validation nội bộ). Từ scikit-learn 1.9, tham số `probability` bị deprecate (sẽ bỏ ở 1.11) và gọi nó sinh `FutureWarning`; cách thay thế là `CalibratedClassifierCV(SVC(), ensemble=False)` trong `sklearn.calibration`. Với nhiều lớp, `SVC` huấn luyện một mô hình cho mỗi cặp lớp (one-vs-one), `LinearSVC` một mô hình cho mỗi lớp (one-vs-rest, module 02, mục 6).

**Nên dùng khi:** dữ liệu văn bản hoặc số chiều cao, thưa (SVM tuyến tính); n vừa phải (vài trăm tới vài chục nghìn) với ranh giới phi tuyến (RBF).

**Không nên dùng khi:** n rất lớn với kernel phi tuyến (dùng SVM tuyến tính, hoặc cây và boosting ở module 05–06); cần xác suất đã hiệu chỉnh tốt (logistic regression, module 02).

## 10. Lỗi hay gặp

| Lỗi | Vì sao sai | Cách tránh |
|---|---|---|
| Nhãn 0/1 thay vì −1/+1 | `mᵢ = yᵢf(xᵢ)` bằng 0 với mọi mẫu lớp 0, hinge và cập nhật Perceptron sai | đổi `y = 2y − 1` |
| Dùng thẳng `np.sign` | `np.sign(0) = 0`, không phải nhãn hợp lệ | quy ước 0 → +1 (mục 1.1) |
| Perceptron dùng `< 0` | khởi tạo 0 nên mọi `mᵢ = 0`, không bao giờ cập nhật | điều kiện `≤ 0` (mục 2.1) |
| Không học b | dữ liệu xa gốc không tách được | cập nhật b (Perceptron), tính `∇_b J` (bài 3) |
| Gradient bài 3 không chia n, thiếu `λw`, hoặc phạt cả b | gradient sai thang đo, dễ phân kỳ; lệch nghiệm của test | đúng công thức mục 5.2 |
| Nhầm chiều giữa C và λ | `λ = 1/(nC)`: C lớn là regularization **nhẹ** | mục 4.2 |
| Không chuẩn hoá trước SVM, RBF | đặc trưng thang lớn lấn át khoảng cách và tích vô hướng | `StandardScaler` trong `Pipeline` |
| Chọn C, γ theo tập test | điểm test lạc quan, không còn là "dữ liệu mới" | cross-validation trên train (mục 11) |

## 11. scikit-learn

Đoạn dưới chạy được nguyên văn và sinh bảng ở mục 7.3. Mọi bước chọn mô hình chỉ dùng tập train (cross-validation 5-fold), tập test chỉ dùng một lần ở cuối. `StandardScaler` nằm trong pipeline nên mean, std chỉ học từ phần dữ liệu đang được fit.

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

X, y = make_moons(n_samples=400, noise=0.3, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

# 1) Ảnh hưởng của gamma, chỉ đo trên train (acc train và 5-fold CV)
for gamma in (0.01, 0.1, 1, 10, 100):
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma=gamma))
    cv_acc = cross_val_score(model, X_train, y_train, cv=5).mean()
    model.fit(X_train, y_train)
    print("gamma", gamma, "| acc train", round(model.score(X_train, y_train), 3),
          "| acc CV", round(cv_acc, 3), "| số SV", int(model[-1].n_support_.sum()))

# 2) Chọn (C, gamma) trên lưới thang log bằng CV trên train
clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
grid = GridSearchCV(clf, {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.01, 0.1, 1, 10]}, cv=5)
grid.fit(X_train, y_train)
print("chọn", grid.best_params_, "| acc CV", round(grid.best_score_, 3))

# n lớn, tuyến tính: LinearSVC hoặc SGDClassifier(loss="hinge")
lam = 0.01
for name, lin in [("LinearSVC", LinearSVC(C=1.0)),
                  ("SGD hinge", SGDClassifier(loss="hinge", alpha=lam, random_state=0))]:
    cv_lin = cross_val_score(make_pipeline(StandardScaler(), lin), X_train, y_train, cv=5).mean()
    print(name, "| acc CV", round(cv_lin, 3))

# 3) Đo test đúng một lần với mô hình đã chọn
print("acc test", round(grid.score(X_test, y_test), 3))
```

Kết quả: grid search chọn `C = 1`, `γ = 1` với acc CV 0.907; hai mô hình tuyến tính chỉ đạt khoảng 0.84 vì ranh giới thật là đường cong; mô hình đã chọn đạt 0.92 trên test.

Ánh xạ sang bài tập:

- `SVC(kernel="linear", C=1/(n·λ))` tối thiểu đúng hàm J của bài 3 (b không bị phạt); test bài 3 dùng chính quan hệ này để tạo nghiệm tham chiếu.
- `SGDClassifier(loss="hinge", alpha=λ)` tối thiểu `(1/n)Σ hinge + alpha·½‖w‖²`, nên `alpha` đóng vai λ; nó cập nhật theo từng mẫu thay vì cả batch.
- `LinearSVC` mặc định dùng **bình phương** hinge (`loss="squared_hinge"`) và phạt cả intercept, nên nghiệm lệch một chút so với bài 3.

---

## Câu hỏi ôn tập

1. Support vector là gì? Xoá một điểm không phải support vector thì sao?
2. Tăng C ảnh hưởng thế nào tới lề và số support vector?
3. Vì sao SVM phải chuẩn hoá đặc trưng?
4. Kernel RBF tương ứng với không gian đặc trưng bao nhiêu chiều?
5. So sánh hinge loss và logistic loss.

<details><summary>Đáp án</summary>

1. Điểm nằm trên lề hoặc vi phạm lề (αᵢ > 0). Xoá điểm khác không đổi nghiệm.
2. C tăng → phạt vi phạm nặng hơn → lề hẹp hơn, thường ít support vector hơn, nguy cơ overfit.
3. Lề và kernel RBF dựa trên khoảng cách/tích vô hướng — đặc trưng thang lớn lấn át.
4. Vô hạn chiều (khai triển Taylor của exp).
5. Cả hai là xấp xỉ lồi của 0-1 loss. Hinge = 0 khi margin ≥ 1 → nghiệm thưa (chỉ support vectors). Logistic khả vi mọi nơi, luôn dương, cho xác suất có ý nghĩa.
</details>

**Câu hỏi thêm**

6. Trên dữ liệu tách được, Perceptron và SVM lề cứng đều cho ranh giới đúng hết tập train. Khác nhau ở đâu, và khi dữ liệu không tách được thì mỗi thuật toán ra sao?
7. Vì sao Kernel Perceptron chỉ cần lưu α và dữ liệu train mà không cần lưu w?

<details><summary>Đáp án câu hỏi thêm</summary>

6. Perceptron dừng ở siêu phẳng tách đầu tiên tìm được, tuỳ thứ tự mẫu, có thể nằm sát một lớp (mục 2.2); SVM chọn siêu phẳng duy nhất có lề rộng nhất (mục 3.2). Khi không tách được, Perceptron không bao giờ hết lỗi và w dao động, kết quả tuỳ lúc dừng; SVM lề cứng vô nghiệm, còn SVM lề mềm vẫn có nghiệm nhờ slack.
7. w nằm trong không gian φ có thể vô hạn chiều (RBF), không lưu được. Nhưng `w = Σ αᵢyᵢφ(xᵢ)`, nên `f(x) = Σ αᵢyᵢK(xᵢ, x)` tính được từ α, nhãn và dữ liệu train qua kernel.
</details>

## Bài tính tay

**B1.** w = [1, −1], b = 0. Tính margin `y(wᵀx + b)` và hinge loss cho: (x=[2, 0], y=+1), (x=[0.5, 0], y=+1), (x=[1, 2], y=+1), (x=[0, 3], y=−1).

**B2.** Độ rộng lề hình học với w = [3, 4]?

**B3.** Tính `K_RBF(x, z)` với x = [1, 0], z = [0, 1], γ = 0.5.

<details><summary>Đáp án</summary>

**B1.** margin = 2, 0.5, −1, 3 → hinge = 0, 0.5, 2, 0. Điểm 2 nằm trong lề (đúng nhưng chưa đủ tự tin), điểm 3 bị phân loại sai.

**B2.** ‖w‖ = 5 → lề = 2/5 = 0.4.

**B3.** ‖x − z‖² = 2 → exp(−1) ≈ 0.368.
</details>

Chú thích B1: hàm `hinge_loss` của bài 1 lấy trung bình bốn hinge này, `(0 + 0.5 + 2 + 0)/4 = 0.625`, rồi cộng `(λ/2)‖w‖² = (λ/2)·2 = λ`; test kiểm đúng hai trường hợp `λ = 0` (0.625) và `λ = 2` (2.625). Chú thích B2: đáp án hiểu `(w, b)` đã được chuẩn hoá như mục 3.1, tức điểm gần nhất có margin đúng bằng 1; nếu chưa chuẩn hoá thì `2/‖w‖` không phải độ rộng lề.

**B4.** Chạy Perceptron (`η = 1`, bắt đầu `w = (0, 0)`, `b = 0`) một epoch trên ba mẫu theo thứ tự: mẫu 1 `(2, 1)` nhãn +1, mẫu 2 `(1, 3)` nhãn −1, mẫu 3 `(0, 1)` nhãn −1. Ghi w, b sau từng mẫu. Hết epoch 1, mẫu nào còn bị coi là sai?

**B5.** SVM tuyến tính trên ba mẫu `(1, 0)` nhãn +1, `(0, 1)` nhãn +1, `(−1, −1)` nhãn −1, với `λ = 0.2`, `η = 0.5`, đang ở `w = (0.5, 0)`, `b = 0`. Tính các margin, tập V, sub-gradient của J (mục 5.2), rồi w, b sau một bước. J trước và sau bước bằng bao nhiêu?

<details><summary>Đáp án B4–B5</summary>

**B4.** Mẫu 1: `f = 0`, `m = 0 ≤ 0` → `w = (2, 1)`, `b = 1`. Mẫu 2: `f = 2 + 3 + 1 = 6`, `m = −6` → `w = (2, 1) − (1, 3) = (1, −2)`, `b = 0`. Mẫu 3: `f = 0 − 2 + 0 = −2`, `m = 2 > 0` → không đổi. Hết epoch 1: `w = (1, −2)`, `b = 0`. Mẫu 1 có `f = 2 − 2 + 0 = 0`, `m = 0`: nằm đúng trên ranh giới nên vẫn bị coi là sai (điều kiện `≤ 0`), epoch 2 sẽ cập nhật tiếp. (Chạy tiếp, Perceptron dừng ở `w = (4, −3)`, `b = 1` sau epoch 4.)

**B5.** `f = Xw + b = [0.5, 0, −0.5]`, margin `m = [0.5, 0, 0.5]`, cả ba < 1 nên V gồm cả ba mẫu. `Σ_{V} yᵢxᵢ = (1, 0) + (0, 1) − (−1, −1) = (2, 2)`. `∇_w J = 0.2·(0.5, 0) − (2, 2)/3 ≈ (−0.5667, −0.6667)`; `∇_b J = −(1 + 1 − 1)/3 = −1/3`. Sau một bước: `w = (0.5, 0) − 0.5·∇_w J ≈ (0.7833, 0.3333)` (đúng bằng `(47/60, 1/3)`), `b = 0 + 0.5/3 = 1/6 ≈ 0.1667`. J trước: `0.1·0.25 + (0.5 + 1 + 0.5)/3 ≈ 0.6917`; sau: margin mới `[0.95, 0.5, 0.95]`, `J ≈ 0.0725 + 0.2 = 0.2725` (số hạng đầu là `0.1·‖w‖²`).
</details>

## Bài tập lập trình (`exercises.py`)

| Bài | Hàm/Lớp | Ý chính | Đọc mục |
|---|---|---|---|
| 1 | `hinge_loss(w, b, X, y, lam)` | J = `(lam/2)‖w‖²` + hinge **trung bình**, trả một số | 1.1, 4.2, 4.3 |
| 2 | `Perceptron` | w, b khởi tạo 0, điều kiện `≤ 0`, cập nhật cả b, dừng sớm, sign 0 → +1, `fit` trả về `self` | 1.1, 2.1, 2.2, 2.4 |
| 3 | `LinearSVM` — sub-gradient descent (batch toàn bộ) | sub-gradient có `1/n`, chọn 0 tại `m = 1`; lưu `self.w (d,)`, `self.b`, `self.loss_history`; `fit` trả về `self` | 4.2, 5.1, 5.2, 5.4, 5.5 |
| 4 | `rbf_kernel(A, B, gamma)` | ma trận `(n_A, n_B)` bằng vector hoá, kẹp ≥ 0 trước exp | 7.1, 7.2 |
| 5 | `KernelPerceptron` với RBF — phân loại dữ liệu hình tròn | α đếm lỗi, không bias, dùng `rbf_kernel`, giữ dữ liệu train cho `predict`, `fit` trả về `self` | 6.1, 6.2, 8.1, 8.2, 8.3 |

Chấm bài: `python run.py 07`. Làm bài 1 trước (J của bài 1 là thứ bài 3 tối thiểu); làm bài 4 trước bài 5 (docstring bài 5 dùng `rbf_kernel`).
