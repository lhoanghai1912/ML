# 06 — Ensemble: Bagging, Random Forest, AdaBoost, Gradient Boosting

## 1. Ý tưởng chung

Kết hợp nhiều mô hình yếu thành một mô hình mạnh.

| | Bagging / Random Forest | Boosting |
|---|---|---|
| Huấn luyện | Song song, độc lập | Tuần tự, mô hình sau sửa lỗi mô hình trước |
| Mô hình gốc | Cây sâu (bias thấp, variance cao) | Cây nông / stump (bias cao, variance thấp) |
| Giảm chủ yếu | **Variance** | **Bias** |
| Nhạy nhiễu | Ít | Nhiều hơn (cố khớp cả điểm nhiễu) |

## 2. Bagging (Bootstrap Aggregating)

1. Lặp B lần: lấy **mẫu bootstrap** (n mẫu có hoàn lại), huấn luyện một mô hình.
2. Dự đoán: bỏ phiếu (phân loại) / trung bình (hồi quy).

Vì sao hiệu quả? Trung bình B biến ngẫu nhiên có phương sai σ², tương quan ρ: `Var = ρσ² + (1−ρ)σ²/B`. Tăng B làm giảm số hạng thứ hai; giảm tương quan ρ giữa các cây giảm số hạng đầu.

Mỗi mẫu bootstrap chứa khoảng **63.2%** mẫu duy nhất (`1 − (1 − 1/n)^n → 1 − 1/e`). 36.8% còn lại là **out-of-bag (OOB)** → đánh giá miễn phí, không cần tập validation.

## 3. Random Forest

Bagging cây + **tại mỗi node chỉ xét ngẫu nhiên `max_features` đặc trưng** (mặc định √d cho phân loại). Mục đích: giảm tương quan ρ giữa các cây (nếu có một đặc trưng rất mạnh, mọi cây bagging đều chia nó đầu tiên).

- Siêu tham số chính: `n_estimators` (càng nhiều càng tốt, chỉ tốn thời gian), `max_features`, `max_depth`, `min_samples_leaf`.
- Gần như không cần tinh chỉnh, không cần chuẩn hoá, ít overfit khi tăng số cây. Baseline mạnh cho dữ liệu bảng.

## 4. AdaBoost (nhị phân, nhãn y ∈ {−1, +1})

```
w_i = 1/n
lặp t = 1..T:
    huấn luyện h_t trên dữ liệu với trọng số w
    ε_t = Σ w_i · 1[h_t(x_i) ≠ y_i]            (lỗi có trọng số, w đã chuẩn hoá)
    α_t = ½ ln((1 − ε_t) / ε_t)                  (mô hình càng tốt → tiếng nói càng lớn)
    w_i ← w_i · exp(−α_t y_i h_t(x_i)); chuẩn hoá Σw = 1   (mẫu sai được tăng trọng số)
dự đoán: sign( Σ α_t h_t(x) )
```

AdaBoost tương đương tối thiểu hoá **exponential loss** `Σ exp(−y F(x))` theo kiểu cộng dần.

## 5. Gradient Boosting

Tổng quát hoá boosting cho hàm mất mát khả vi bất kỳ:

```
F_0(x) = argmin_c Σ L(y_i, c)         (MSE → mean(y))
lặp m = 1..M:
    r_i = −∂L/∂F(x_i)                    (pseudo-residual; với MSE: r_i = y_i − F(x_i))
    khớp cây hồi quy h_m vào (x_i, r_i)
    F_m = F_{m−1} + η · h_m               (η = learning rate / shrinkage)
```

- η nhỏ (0.01–0.1) + nhiều cây → tổng quát hoá tốt hơn. Dùng early stopping trên validation.
- `subsample < 1` (stochastic gradient boosting) thêm ngẫu nhiên, giảm overfit.
- Phân loại: dùng log-loss, cây khớp `y − σ(F)`.
- **XGBoost / LightGBM / CatBoost**: thêm đạo hàm bậc 2, regularization trên lá, histogram binning, xử lý giá trị thiếu, đặc trưng phân loại. Thường là lựa chọn số 1 cho dữ liệu bảng.

## 6. Stacking & Voting

- **Hard voting**: bỏ phiếu nhãn. **Soft voting**: trung bình xác suất (thường tốt hơn).
- **Stacking**: một meta-model (thường logistic) học cách kết hợp dự đoán out-of-fold của các base model.

## 7. scikit-learn

```python
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier
rf = RandomForestClassifier(n_estimators=300, oob_score=True, n_jobs=-1, random_state=0).fit(X, y)
rf.oob_score_, rf.feature_importances_
gb = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=500, early_stopping=True)
```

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
5. L = ½(y − F)², ∂L/∂F = −(y − F) → gradient âm = y − F.
</details>

## Bài tính tay

**B1.** AdaBoost với 5 mẫu trọng số đều 0.2. Stump đầu tiên sai đúng 1 mẫu. Tính ε₁, α₁, và trọng số mới (đã chuẩn hoá) của mẫu sai và mẫu đúng.

**B2.** Gradient boosting MSE, y = [3, 5, 10], η = 0.5. F₀ = ? Residual vòng 1? Giả sử cây h₁ dự đoán đúng residual, F₁ = ?

<details><summary>Đáp án</summary>

**B1.** ε₁ = 0.2, α₁ = ½ ln(0.8/0.2) = ½ ln 4 ≈ 0.693. Mẫu sai: 0.2·e^{0.693} = 0.4; mẫu đúng: 0.2·e^{−0.693} = 0.1. Tổng = 0.4 + 4·0.1 = 0.8. Chuẩn hoá: mẫu sai 0.5, mỗi mẫu đúng 0.125. (Sau mỗi vòng, mẫu sai chiếm đúng 50% trọng số.)

**B2.** F₀ = 6. Residual = [−3, −1, 4]. F₁ = 6 + 0.5·[−3, −1, 4] = [4.5, 5.5, 8].
</details>

## Bài tập lập trình

Dùng cây của sklearn làm mô hình gốc để tập trung vào logic ensemble.

| Bài | Hàm/Lớp |
|---|---|
| 1 | `bootstrap_sample(n, rng)` → (idx, oob_mask) |
| 2 | `RandomForestClassifier` — bagging + max_features, `oob_score_` |
| 3 | `AdaBoostClassifier` — stump, nhãn {−1, +1} |
| 4 | `GradientBoostingRegressor` — MSE, shrinkage |
