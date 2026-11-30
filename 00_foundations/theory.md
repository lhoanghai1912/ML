# 00 — Nền tảng: NumPy, đại số tuyến tính, giải tích, xác suất

## 1. Bài toán học máy là gì

Cho dữ liệu `X` (ma trận `n × d`: n mẫu, d đặc trưng) và nhãn `y`. Ta chọn một **mô hình** `f(x; θ)` có tham số `θ`, một **hàm mất mát** `L(θ)` đo độ sai, rồi **tối ưu** `θ* = argmin L(θ)`.

Ba thành phần lặp lại ở mọi thuật toán:

| Thành phần | Ví dụ |
|---|---|
| Mô hình (hypothesis) | `ŷ = Xw + b`, cây quyết định, mạng nơ-ron |
| Hàm mất mát | MSE, cross-entropy, hinge |
| Thuật toán tối ưu | Công thức đóng, gradient descent, tìm kiếm tham lam, EM |

Thuật ngữ cần thuộc:

- **Train / validation / test**: train để học, validation để chọn siêu tham số, test chỉ dùng một lần cuối cùng.
- **Overfitting**: train tốt, test tệ (mô hình học thuộc nhiễu). **Underfitting**: cả hai đều tệ.
- **Bias–variance**: lỗi kỳ vọng = bias² + variance + nhiễu không giảm được. Mô hình đơn giản → bias cao; phức tạp → variance cao.
- **Siêu tham số** (hyperparameter): do người chọn trước khi học (k trong KNN, độ sâu cây, learning rate). **Tham số**: do mô hình học (w, b).
- **Data leakage**: thông tin từ tập test lọt vào lúc huấn luyện (ví dụ chuẩn hoá bằng mean của toàn bộ dữ liệu). Lỗi nghiêm trọng và phổ biến nhất.

## 2. Đại số tuyến tính tối thiểu

- Tích vô hướng: `a·b = Σ aᵢbᵢ = ‖a‖‖b‖cos θ`.
- Chuẩn: `‖a‖₂ = √(Σ aᵢ²)`, `‖a‖₁ = Σ|aᵢ|`.
- Nhân ma trận `(n×d)(d×k) = (n×k)`. Luôn kiểm tra shape trước khi viết code.
- Chuyển vị: `(AB)ᵀ = BᵀAᵀ`.
- Ma trận khả nghịch, hạng, trị riêng/vector riêng: `Av = λv`. Ma trận hiệp phương sai đối xứng → có trị riêng thực và vector riêng trực giao (nền của PCA).
- Khoảng cách Euclid bình phương vectorize: `‖a − b‖² = ‖a‖² + ‖b‖² − 2a·b`.

## 3. Giải tích tối thiểu

- Đạo hàm riêng, gradient `∇f = [∂f/∂x₁, …, ∂f/∂x_d]` — hướng tăng nhanh nhất của f.
- Quy tắc chuỗi: `d/dx f(g(x)) = f'(g(x))·g'(x)` — đây là toàn bộ backpropagation.
- Gradient hay gặp:
  - `∇_w (wᵀx) = x`
  - `∇_w ‖Xw − y‖² = 2Xᵀ(Xw − y)`
  - `σ'(z) = σ(z)(1 − σ(z))` với sigmoid `σ(z) = 1/(1+e^{−z})`
- **Gradient số** (kiểm tra đạo hàm): `∂f/∂xᵢ ≈ (f(x + εeᵢ) − f(x − εeᵢ)) / 2ε`, với ε ≈ 1e-5. Sai số O(ε²).

## 4. Gradient Descent

```
khởi tạo θ
lặp:
    θ ← θ − η · ∇L(θ)
```

- `η` (learning rate) quá lớn → phân kỳ; quá nhỏ → chậm.
- **Batch GD** dùng cả tập; **SGD** dùng 1 mẫu; **mini-batch** dùng 32–256 mẫu (chuẩn trong thực tế).
- **Momentum**: `v ← βv + ∇L`, `θ ← θ − ηv` — đi nhanh hơn trong thung lũng hẹp.
- **Adam**: kết hợp momentum + chia cho căn bậc hai trung bình gradient² — mặc định tốt cho mạng nơ-ron.
- Chuẩn hoá đặc trưng (standardize) giúp GD hội tụ nhanh hơn nhiều vì mặt mất mát bớt "dẹt".

## 5. Xác suất & thống kê tối thiểu

- Kỳ vọng, phương sai: `Var(X) = E[X²] − E[X]²`.
- Phân phối Bernoulli, Categorical, Gaussian `N(μ, σ²)`.
- Định lý Bayes: `P(A|B) = P(B|A)P(A) / P(B)`.
- **Maximum Likelihood (MLE)**: chọn θ làm dữ liệu quan sát "có khả năng nhất". Lấy log để biến tích thành tổng.
  - MLE với nhiễu Gaussian ⇒ tối thiểu MSE (linear regression).
  - MLE với Bernoulli ⇒ tối thiểu cross-entropy (logistic regression).
- **Softmax ổn định số**: `softmax(z) = softmax(z − max z)` — trừ max trước khi `exp` để tránh tràn số.

## 6. NumPy cần thuộc

```python
X.shape, X.T, X @ w, X.mean(axis=0), X.std(axis=0)
np.argmax(P, axis=1), np.bincount(labels), np.unique(y, return_counts=True)
X[mask], X[idx], np.where(cond, a, b)
broadcasting: X - X.mean(axis=0)   # (n,d) - (d,)
keepdims=True để giữ chiều: z - z.max(axis=1, keepdims=True)
rng = np.random.default_rng(0); rng.permutation(n)
```

Quy tắc: tránh vòng lặp Python trên từng mẫu khi có thể vectorize.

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

## Bài tính tay

**B1.** Cho `f(x, y) = x² + 3xy + y²`. Tính `∇f` tại (1, 2). Một bước GD với η = 0.1 từ (1, 2) cho điểm nào?

**B2.** Tung đồng xu 10 lần được 7 ngửa. Ước lượng MLE của p (xác suất ngửa) là bao nhiêu? Chứng minh.

**B3.** Tính `softmax([1, 2, 3])` (làm tròn 3 chữ số).

<details><summary>Đáp án</summary>

**B1.** `∂f/∂x = 2x + 3y = 8`, `∂f/∂y = 3x + 2y = 7`. ∇f = (8, 7). Điểm mới = (1 − 0.8, 2 − 0.7) = (0.2, 1.3).

**B2.** `log L(p) = 7 log p + 3 log(1−p)`. Đạo hàm: `7/p − 3/(1−p) = 0 ⇒ p = 0.7`.

**B3.** `e¹, e², e³ ≈ 2.718, 7.389, 20.086`, tổng 30.193 → (0.090, 0.245, 0.665).
</details>

## Bài tập lập trình (`exercises.py`)

| Bài | Hàm | Kỹ năng |
|---|---|---|
| 1 | `standardize(X_train, X_test)` | broadcasting, tránh leakage |
| 2 | `train_test_split(X, y, test_size, seed)` | hoán vị chỉ số |
| 3 | `one_hot(y, n_classes)` | fancy indexing |
| 4 | `softmax(Z)` | ổn định số, keepdims |
| 5 | `numerical_gradient(f, x)` | sai phân trung tâm |
| 6 | `gradient_descent(grad, x0, lr, n_iters)` | vòng lặp tối ưu |
| 7 | `pairwise_sq_distances(A, B)` | vectorize khoảng cách |
