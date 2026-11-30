# 07 — Perceptron & Support Vector Machine

## 1. Perceptron (1958)

Phân loại tuyến tính `ŷ = sign(wᵀx + b)`, y ∈ {−1, +1}. Luật học: với mỗi mẫu bị sai (`y(wᵀx + b) ≤ 0`): `w ← w + ηyx`, `b ← b + ηy`. Hội tụ nếu dữ liệu tách được tuyến tính, nhưng nghiệm tuỳ thứ tự mẫu — mọi siêu phẳng tách được đều "tốt như nhau". SVM chọn siêu phẳng **tốt nhất**.

## 2. SVM lề cứng (hard margin)

Khoảng cách từ điểm tới siêu phẳng: `|wᵀx + b| / ‖w‖`. Chuẩn hoá để điểm gần nhất có `y(wᵀx + b) = 1` → lề = `2/‖w‖`. Tối đa lề ⇔:

```
min ½‖w‖²    s.t.  yᵢ(wᵀxᵢ + b) ≥ 1  ∀i
```

Các điểm nằm đúng trên lề là **support vectors** — chỉ chúng quyết định siêu phẳng; xoá các điểm khác không thay đổi gì.

## 3. SVM lề mềm (soft margin) & hinge loss

Cho phép vi phạm với biến slack ξᵢ:

```
min ½‖w‖² + C Σ ξᵢ    s.t.  yᵢ(wᵀxᵢ + b) ≥ 1 − ξᵢ, ξᵢ ≥ 0
```

Tương đương bài toán không ràng buộc:

```
min  (λ/2)‖w‖² + (1/n) Σ max(0, 1 − yᵢ(wᵀxᵢ + b))      (hinge loss, λ ≈ 1/(nC))
```

- **C lớn** (λ nhỏ): phạt vi phạm nặng → lề hẹp, dễ overfit.
- **C nhỏ** (λ lớn): lề rộng, chấp nhận lỗi, regularization mạnh.

Sub-gradient của hinge với một mẫu (margin `mᵢ = yᵢ(wᵀxᵢ + b)`):
- nếu `mᵢ < 1`: `∂/∂w = λw − yᵢxᵢ`, `∂/∂b = −yᵢ`
- ngược lại: `∂/∂w = λw`, `∂/∂b = 0`

So sánh loss: hinge = 0 khi mẫu đúng và nằm ngoài lề (không quan tâm nữa); logistic loss luôn > 0 (luôn muốn tự tin hơn). → SVM chỉ phụ thuộc support vectors, cho ra nghiệm thưa.

## 4. Kernel trick

Bài toán đối ngẫu (dual) chỉ phụ thuộc tích vô hướng `xᵢᵀxⱼ`:

```
max Σαᵢ − ½ ΣΣ αᵢαⱼyᵢyⱼ xᵢᵀxⱼ    s.t. 0 ≤ αᵢ ≤ C, Σαᵢyᵢ = 0
f(x) = Σ αᵢ yᵢ K(xᵢ, x) + b       (αᵢ > 0 chỉ với support vectors)
```

Thay `xᵢᵀxⱼ` bằng kernel `K(xᵢ, xⱼ) = φ(xᵢ)ᵀφ(xⱼ)` = tích vô hướng trong không gian đặc trưng nhiều chiều (có khi vô hạn chiều) mà **không cần tính φ**.

| Kernel | Công thức | |
|---|---|---|
| Linear | `xᵀz` | d lớn (văn bản) |
| Polynomial | `(γxᵀz + r)^p` | tương tác bậc p |
| RBF (Gaussian) | `exp(−γ‖x − z‖²)` | Mặc định cho phi tuyến |
| Sigmoid | `tanh(γxᵀz + r)` | ít dùng |

RBF: γ lớn → mỗi điểm ảnh hưởng vùng hẹp → ranh giới ngoằn ngoèo (overfit). γ nhỏ → gần tuyến tính. Tinh chỉnh (C, γ) bằng grid search trên thang log.

## 5. Ưu / nhược

- Ưu: mạnh với dữ liệu vừa và nhỏ, số chiều cao; nghiệm toàn cục (bài toán lồi); kernel linh hoạt.
- Nhược: huấn luyện kernel SVM O(n²)–O(n³) → không hợp n > ~100k; cần chuẩn hoá; không ra xác suất trực tiếp (cần Platt scaling); khó diễn giải với kernel phi tuyến.

## 6. scikit-learn

```python
from sklearn.svm import SVC, LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
# n lớn, tuyến tính: LinearSVC hoặc SGDClassifier(loss="hinge")
```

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

## Bài tính tay

**B1.** w = [1, −1], b = 0. Tính margin `y(wᵀx + b)` và hinge loss cho: (x=[2, 0], y=+1), (x=[0.5, 0], y=+1), (x=[1, 2], y=+1), (x=[0, 3], y=−1).

**B2.** Độ rộng lề hình học với w = [3, 4]?

**B3.** Tính `K_RBF(x, z)` với x = [1, 0], z = [0, 1], γ = 0.5.

<details><summary>Đáp án</summary>

**B1.** margin = 2, 0.5, −1, 3 → hinge = 0, 0.5, 2, 0. Điểm 2 nằm trong lề (đúng nhưng chưa đủ tự tin), điểm 3 bị phân loại sai.

**B2.** ‖w‖ = 5 → lề = 2/5 = 0.4.

**B3.** ‖x − z‖² = 2 → exp(−1) ≈ 0.368.
</details>

## Bài tập lập trình

| Bài | Hàm/Lớp |
|---|---|
| 1 | `hinge_loss(w, b, X, y, lam)` |
| 2 | `Perceptron` |
| 3 | `LinearSVM` — sub-gradient descent (mini-batch toàn bộ) |
| 4 | `rbf_kernel(A, B, gamma)` |
| 5 | `KernelPerceptron` với RBF — phân loại dữ liệu hình tròn |
