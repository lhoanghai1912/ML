# 03 — K-Nearest Neighbors & Cross-Validation

## 1. Trực giác

"Hãy cho tôi biết hàng xóm của bạn là ai." Để dự đoán điểm mới x:

1. Tính khoảng cách từ x tới **mọi** điểm train.
2. Lấy k điểm gần nhất.
3. Phân loại: bỏ phiếu đa số. Hồi quy: trung bình nhãn.

KNN là **lazy learner**: `fit` chỉ lưu dữ liệu, mọi công việc dồn vào `predict`. Mô hình **phi tham số** — độ phức tạp tăng theo dữ liệu.

## 2. Khoảng cách

| Tên | Công thức | Khi dùng |
|---|---|---|
| Euclid (L2) | `√Σ(aᵢ−bᵢ)²` | Mặc định |
| Manhattan (L1) | `Σ|aᵢ−bᵢ|` | Dữ liệu dạng lưới, ít nhạy ngoại lai |
| Minkowski | `(Σ|aᵢ−bᵢ|^p)^{1/p}` | Tổng quát hoá L1, L2 |
| Cosine | `1 − a·b/(‖a‖‖b‖)` | Văn bản, embedding |
| Hamming | số vị trí khác nhau | Dữ liệu phân loại |

**Bắt buộc chuẩn hoá đặc trưng**: thu nhập (triệu) sẽ lấn át tuổi (chục) nếu không scale.

## 3. Chọn k

- k nhỏ (k = 1): ranh giới gồ ghề, variance cao, overfit. Train accuracy luôn = 100% với k = 1.
- k lớn: ranh giới mượt, bias cao. k = n → luôn đoán lớp đa số.
- Phân loại nhị phân: chọn k lẻ để tránh hoà. Chọn k bằng cross-validation.
- **Weighted KNN**: trọng số phiếu = 1/khoảng cách.

## 4. Lời nguyền số chiều (curse of dimensionality)

Khi d lớn, mọi điểm gần như cách đều nhau → "láng giềng gần nhất" mất ý nghĩa. Thể tích tăng theo hàm mũ nên cần số mẫu tăng theo hàm mũ. KNN hiệu quả khi d nhỏ (< ~20) hoặc sau khi giảm chiều (PCA).

## 5. Độ phức tạp

- Train O(1), predict O(n·d) mỗi điểm. Bộ nhớ O(n·d).
- Tăng tốc: KD-Tree, Ball-Tree (d nhỏ), Approximate NN (FAISS, HNSW) cho d lớn — nền của vector database.

## 6. K-Fold Cross-Validation

```
Chia dữ liệu thành K phần (fold) bằng nhau.
Với i = 1..K: train trên K−1 fold, đánh giá trên fold i.
Điểm CV = trung bình K điểm (báo thêm độ lệch chuẩn).
```

- K = 5 hoặc 10 phổ biến. K = n là Leave-One-Out.
- **Stratified K-Fold**: giữ tỉ lệ lớp trong mỗi fold (dùng cho phân loại).
- Dữ liệu chuỗi thời gian: dùng TimeSeriesSplit, không xáo trộn.
- Mọi bước tiền xử lý (scaler, chọn đặc trưng) phải nằm **trong** vòng CV (dùng Pipeline) để tránh leakage.

## 7. scikit-learn

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
grid = GridSearchCV(pipe, {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 15]}, cv=5)
grid.fit(X, y); grid.best_params_
```

---

## Câu hỏi ôn tập

1. Vì sao train accuracy của 1-NN luôn 100%? Điều này có ý nghĩa gì?
2. Dữ liệu có 2 đặc trưng: tuổi (18–70) và lương (5–200 triệu). Điều gì xảy ra nếu không chuẩn hoá?
3. KNN có phù hợp với 1 triệu mẫu, 1000 chiều, cần dự đoán thời gian thực không?
4. Vì sao fit StandardScaler trên toàn bộ dữ liệu trước khi cross-validation là sai?

<details><summary>Đáp án</summary>

1. Mỗi điểm train có láng giềng gần nhất là chính nó (khoảng cách 0). Train accuracy vô nghĩa với KNN — phải dùng validation/CV.
2. Khoảng cách gần như chỉ phụ thuộc lương; tuổi bị bỏ qua.
3. Không phù hợp nguyên bản: predict O(n·d) quá chậm, d lớn gây curse of dimensionality. Cần giảm chiều + ANN index, hoặc chọn mô hình khác.
4. Mean/std chứa thông tin của fold validation → điểm CV lạc quan. Đưa scaler vào Pipeline để nó được fit lại trên từng fold train.
</details>

## Bài tính tay

Train: A(1,1) lớp 0, B(2,1) lớp 0, C(4,3) lớp 1, D(5,4) lớp 1, E(3,2) lớp 1. Điểm mới x = (2, 2).

**B1.** Tính khoảng cách Euclid từ x tới mọi điểm. Dự đoán với k = 1 và k = 3.

<details><summary>Đáp án</summary>

d(A) = √2 ≈ 1.414, d(B) = 1, d(C) = √5 ≈ 2.236, d(D) = √13 ≈ 3.606, d(E) = 1.
k = 1: hoà giữa B (0) và E (1) — tuỳ cách xử lý hoà (sklearn lấy điểm xuất hiện trước → B → lớp 0).
k = 3: B, E, A → lớp 0, 1, 0 → dự đoán lớp 0.
</details>

## Bài tập lập trình

| Bài | Hàm/Lớp |
|---|---|
| 1 | `euclidean_distances(A, B)` vectorize |
| 2 | `KNNClassifier` (bỏ phiếu, hoà → nhãn nhỏ nhất) |
| 3 | `KNNRegressor` |
| 4 | `k_fold_indices(n, k, seed)` |
| 5 | `cross_val_score(model_factory, X, y, k)` |
