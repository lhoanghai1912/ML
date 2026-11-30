# 01 — Linear Regression, Polynomial, Ridge, Lasso

## 1. Trực giác

Tìm siêu phẳng `ŷ = w₁x₁ + … + w_dx_d + b` sao cho tổng bình phương khoảng cách dọc từ điểm dữ liệu tới siêu phẳng nhỏ nhất.

Mẹo: thêm cột 1 vào X (`X̃ = [1, X]`) để gộp b vào w: `ŷ = X̃w`.

## 2. Hàm mất mát

```
MSE(w) = (1/n) Σ (yᵢ − ŷᵢ)² = (1/n) ‖X̃w − y‖²
∇MSE   = (2/n) X̃ᵀ(X̃w − y)
```

Vì sao bình phương? MLE dưới giả định `y = Xw + ε`, `ε ~ N(0, σ²)` cho đúng hàm này. Bình phương cũng khả vi và lồi → một nghiệm toàn cục.

## 3. Hai cách giải

**Công thức đóng (Normal Equation)** — cho ∇ = 0:

```
w = (X̃ᵀX̃)⁻¹ X̃ᵀ y
```

- Độ phức tạp O(nd² + d³). Nhanh khi d nhỏ (< vài nghìn).
- Trong code dùng `np.linalg.lstsq` hoặc `solve`, **không** dùng `inv` (kém ổn định số).
- Khi các cột tương quan mạnh (đa cộng tuyến), X̃ᵀX̃ gần suy biến → nghiệm dao động lớn. Ridge giải quyết.

**Gradient Descent** — lặp `w ← w − η∇MSE`. Dùng khi n hoặc d rất lớn, hoặc dữ liệu đến dạng luồng. Cần chuẩn hoá đặc trưng.

## 4. Polynomial Regression

Tạo đặc trưng `[x, x², …, x^p]` rồi vẫn dùng linear regression (tuyến tính theo **tham số**, không phải theo x). Bậc p cao → overfit: train MSE giảm mãi, validation MSE giảm rồi tăng (hình chữ U) — minh hoạ bias–variance kinh điển.

## 5. Regularization

| | Hàm mất mát | Tác dụng |
|---|---|---|
| Ridge (L2) | `‖X̃w − y‖² + α‖w‖₂²` | Co nhỏ đều mọi trọng số, ổn định khi đa cộng tuyến |
| Lasso (L1) | `(1/2n)‖X̃w − y‖² + α‖w‖₁` | Đưa nhiều trọng số về **đúng 0** → chọn đặc trưng |
| Elastic Net | kết hợp | Khi có nhóm đặc trưng tương quan và muốn thưa |

Ridge có công thức đóng: `w = (X̃ᵀX̃ + αI')⁻¹X̃ᵀy`, với `I'` là ma trận đơn vị nhưng phần tử ứng với bias = 0 (**không phạt bias**). Lasso không có công thức đóng (|w| không khả vi tại 0) → giải bằng coordinate descent.

Vì sao L1 tạo nghiệm thưa? Vùng ràng buộc `‖w‖₁ ≤ t` là hình thoi có đỉnh nằm trên trục; đường đồng mức của MSE thường chạm đỉnh trước → các toạ độ khác = 0.

Regularization **bắt buộc** chuẩn hoá đặc trưng trước, nếu không thì phạt không công bằng giữa các đặc trưng khác đơn vị.

## 6. Đánh giá

- MSE, RMSE (cùng đơn vị với y), MAE (ít nhạy với ngoại lai).
- `R² = 1 − SS_res/SS_tot`, với `SS_res = Σ(y − ŷ)²`, `SS_tot = Σ(y − ȳ)²`. R² = 1 hoàn hảo, 0 = bằng dự đoán trung bình, < 0 = tệ hơn trung bình.

## 7. Giả định & lỗi hay gặp

- Giả định: quan hệ tuyến tính, sai số độc lập, phương sai đồng nhất, không đa cộng tuyến nặng.
- Nhạy với ngoại lai (bình phương phóng đại sai số lớn) → cân nhắc Huber loss / MAE.
- Đừng ngoại suy xa ngoài miền dữ liệu, nhất là với đa thức bậc cao.

## 8. scikit-learn

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
model = make_pipeline(PolynomialFeatures(3), StandardScaler(), Ridge(alpha=1.0))
model.fit(X_train, y_train); model.score(X_test, y_test)  # R²
```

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

## Bài tính tay

**B1.** Dữ liệu: x = [1, 2, 3], y = [2, 4, 5]. Tìm w, b của đường thẳng OLS. (Gợi ý: `w = Σ(x−x̄)(y−ȳ)/Σ(x−x̄)²`, `b = ȳ − w x̄`.)

**B2.** Với kết quả B1, tính MSE và R².

<details><summary>Đáp án</summary>

**B1.** x̄ = 2, ȳ = 11/3. Σ(x−x̄)(y−ȳ) = (−1)(−5/3) + 0 + (1)(4/3) = 3. Σ(x−x̄)² = 2. w = 1.5, b = 11/3 − 3 = 2/3 ≈ 0.667.

**B2.** ŷ = [2.167, 3.667, 5.167], sai số = [−0.167, 0.333, −0.167], SS_res = 0.0278 + 0.111 + 0.0278 = 0.1667. MSE = 0.0556. SS_tot = (5/3)² + (1/3)² + (4/3)² = 4.667. R² = 1 − 0.1667/4.667 ≈ 0.964.
</details>

## Bài tập lập trình

| Bài | Hàm/Lớp | |
|---|---|---|
| 1 | `add_bias(X)` | thêm cột 1 |
| 2 | `fit_normal_equation(X, y)` | công thức đóng |
| 3 | `LinearRegressionGD` | GD, lưu lịch sử loss |
| 4 | `polynomial_features(x, degree)` | tạo đặc trưng |
| 5 | `ridge_closed_form(X, y, alpha)` | không phạt bias |
| 6 | `r2_score(y, y_pred)` | đánh giá |
