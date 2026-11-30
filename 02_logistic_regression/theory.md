# 02 — Logistic Regression & Metrics phân loại

## 1. Trực giác

Linear regression cho ra số bất kỳ; ta cần xác suất ∈ (0, 1). Ép đầu ra qua **sigmoid**:

```
z = wᵀx + b
p = σ(z) = 1 / (1 + e^{−z})     # P(y = 1 | x)
dự đoán: ŷ = 1 nếu p ≥ 0.5
```

Ranh giới quyết định `wᵀx + b = 0` là **tuyến tính**. Logistic regression là một mô hình phân loại tuyến tính (tên "regression" là do lịch sử).

`z` chính là log-odds: `log(p / (1−p)) = wᵀx + b`. Tăng `xⱼ` thêm 1 đơn vị nhân odds lên `e^{wⱼ}` — đây là cách diễn giải hệ số.

## 2. Hàm mất mát: Binary Cross-Entropy

```
L = −(1/n) Σ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ]
∇_w L = (1/n) Xᵀ(p − y)        ∇_b L = mean(p − y)
```

- Đến từ MLE với y ~ Bernoulli(p).
- Lồi theo w → GD hội tụ về nghiệm toàn cục.
- Không dùng MSE: MSE + sigmoid không lồi, gradient biến mất khi dự đoán sai mạnh.
- Gradient có dạng giống hệt linear regression: (dự đoán − thật) × đặc trưng.
- Khi tính log, kẹp p vào `[ε, 1−ε]` để tránh `log(0)`.

Nếu dữ liệu tách tuyến tính hoàn toàn, ‖w‖ → ∞ khi tối ưu. Regularization L2 (tham số `C = 1/α` trong sklearn) giữ w hữu hạn.

## 3. Nhiều lớp

- **One-vs-Rest**: huấn luyện K mô hình nhị phân.
- **Softmax regression** (multinomial): `P(y=k|x) = softmax(Wx + b)_k`, loss = categorical cross-entropy `−Σ log p_{i, yᵢ}`. Gradient: `Xᵀ(P − Y_onehot) / n`. Chính là lớp cuối của mạng nơ-ron phân loại.

## 4. Metrics phân loại

Confusion matrix (nhị phân, lớp 1 = positive):

|  | Dự đoán 0 | Dự đoán 1 |
|---|---|---|
| **Thật 0** | TN | FP |
| **Thật 1** | FN | TP |

| Metric | Công thức | Ý nghĩa |
|---|---|---|
| Accuracy | (TP+TN)/n | Sai lệch khi dữ liệu mất cân bằng |
| Precision | TP/(TP+FP) | Trong những cái báo positive, bao nhiêu đúng? (quan trọng khi FP đắt: lọc spam) |
| Recall (Sensitivity) | TP/(TP+FN) | Bắt được bao nhiêu positive thật? (quan trọng khi FN đắt: chẩn đoán ung thư) |
| F1 | 2PR/(P+R) | Trung bình điều hoà P và R |
| ROC-AUC | Diện tích dưới đường TPR–FPR | Xác suất mô hình xếp một positive ngẫu nhiên cao hơn một negative ngẫu nhiên; không phụ thuộc ngưỡng |
| PR-AUC | Diện tích dưới đường Precision–Recall | Tốt hơn ROC-AUC khi positive rất hiếm |

Ngưỡng 0.5 không bắt buộc: hạ ngưỡng → recall ↑, precision ↓.

**AUC theo thứ hạng** (Mann–Whitney): xếp hạng điểm số tăng dần (hạng từ 1, điểm bằng nhau lấy hạng trung bình),
`AUC = (Σ hạng của positive − n₊(n₊+1)/2) / (n₊ · n₋)`.

## 5. Ưu / nhược

- Ưu: nhanh, ra xác suất, dễ diễn giải hệ số, baseline mạnh cho dữ liệu bảng và văn bản (TF-IDF).
- Nhược: ranh giới tuyến tính (cần tự tạo đặc trưng phi tuyến), nhạy với đặc trưng tương quan và chưa chuẩn hoá.

## 6. scikit-learn

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
clf = LogisticRegression(C=1.0, max_iter=1000).fit(X_train, y_train)
proba = clf.predict_proba(X_test)[:, 1]
print(classification_report(y_test, clf.predict(X_test)), roc_auc_score(y_test, proba))
```

---

## Câu hỏi ôn tập

1. Dữ liệu 99% âm, 1% dương. Mô hình luôn đoán âm có accuracy bao nhiêu? Nên dùng metric gì?
2. Hệ số w₃ = 0.7. Diễn giải?
3. Vì sao không dùng MSE cho logistic regression?
4. Một mô hình có AUC = 0.5 nghĩa là gì? AUC = 0.2?
5. Bài toán phát hiện gian lận thẻ: ưu tiên precision hay recall? Tại sao?

<details><summary>Đáp án</summary>

1. 99%. Dùng precision/recall/F1 của lớp dương, PR-AUC, hoặc balanced accuracy.
2. Tăng x₃ thêm 1 đơn vị (giữ các biến khác cố định) nhân odds của lớp 1 lên e^0.7 ≈ 2.01 lần.
3. MSE + sigmoid cho hàm mất mát không lồi, có vùng phẳng nên gradient gần 0 khi mô hình sai tự tin → học rất chậm.
4. 0.5 = ngẫu nhiên. 0.2 = xếp hạng ngược (đảo dấu điểm số sẽ thành 0.8) — thường là bug đảo nhãn.
5. Thường ưu tiên recall (bỏ sót gian lận rất đắt), nhưng giữ precision chấp nhận được để không khoá thẻ nhầm quá nhiều. Chọn ngưỡng theo chi phí thực tế.
</details>

## Bài tính tay

**B1.** w = [2, −1], b = 0.5, x = [1, 3]. Tính p và nhãn dự đoán.

**B2.** y_true = [1, 0, 1, 1, 0, 0, 1, 0], y_pred = [1, 0, 0, 1, 1, 0, 1, 0]. Tính TP, FP, FN, TN, precision, recall, F1.

**B3.** Điểm số [0.1, 0.4, 0.35, 0.8], nhãn [0, 0, 1, 1]. Tính AUC.

<details><summary>Đáp án</summary>

**B1.** z = 2 − 3 + 0.5 = −0.5, p = 1/(1+e^{0.5}) ≈ 0.378 → nhãn 0.

**B2.** TP=3, FP=1, FN=1, TN=3. Precision = 0.75, Recall = 0.75, F1 = 0.75.

**B3.** Các cặp (positive, negative): (0.35 vs 0.1) đúng, (0.35 vs 0.4) sai, (0.8 vs 0.1) đúng, (0.8 vs 0.4) đúng → 3/4 = 0.75.
</details>

## Bài tập lập trình

| Bài | Hàm/Lớp |
|---|---|
| 1 | `sigmoid(z)` ổn định số |
| 2 | `binary_cross_entropy(y, p)` |
| 3 | `LogisticRegressionGD` (có L2 tuỳ chọn) |
| 4 | `confusion_matrix(y_true, y_pred)` |
| 5 | `precision_recall_f1(y_true, y_pred)` |
| 6 | `roc_auc(y_true, scores)` |
