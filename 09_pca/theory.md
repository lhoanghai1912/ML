# 09 — PCA & SVD (giảm chiều)

## 1. Vì sao giảm chiều

- Trực quan hoá (về 2–3 chiều).
- Giảm nhiễu, chống curse of dimensionality, tăng tốc mô hình phía sau.
- Nén dữ liệu, loại bỏ đặc trưng tương quan mạnh (đa cộng tuyến).

## 2. Trực giác PCA

Tìm các hướng trực giao mà dữ liệu **trải rộng nhất** (phương sai lớn nhất). Chiếu dữ liệu lên k hướng đầu tiên. Tương đương: tìm không gian con k chiều sao cho **lỗi tái tạo** (khoảng cách bình phương từ điểm tới hình chiếu) nhỏ nhất.

## 3. Thuật toán

```
1. Center: X_c = X − mean(X)          (bắt buộc; thường chuẩn hoá luôn nếu đặc trưng khác đơn vị)
2. Hiệp phương sai: C = X_cᵀX_c / (n − 1)        (d × d)
3. Trị riêng/vector riêng của C: C v = λ v, sắp λ giảm dần
4. Thành phần chính (components) = k vector riêng đầu, W (d × k)
5. Chiếu: Z = X_c W                    (n × k)
6. Tái tạo: X̂ = Z Wᵀ + mean
```

- λᵢ = phương sai của dữ liệu theo hướng vᵢ.
- **Explained variance ratio** = λᵢ / Σλ. Chọn k sao cho tổng tích luỹ ≥ 90–95%, hoặc theo scree plot.

## 4. PCA qua SVD (cách dùng trong thực tế)

```
X_c = U S Vᵀ        (U: n×r, S: đường chéo, Vᵀ: r×d)
```

- Hàng của `Vᵀ` = thành phần chính.
- `λᵢ = sᵢ² / (n − 1)`.
- `Z = X_c V_k = U_k S_k`.
- Ổn định số hơn tính C rồi phân rã trị riêng, và không cần tạo ma trận d × d.
- Dấu của mỗi vector riêng là tuỳ ý (v và −v đều đúng) → khi so sánh kết quả, cố định quy ước dấu.

SVD còn là nền của: hệ gợi ý (matrix factorization), LSA trong xử lý văn bản, nén ảnh, pseudo-inverse.

## 5. Lưu ý

- PCA tuyến tính → không mở được cấu trúc phi tuyến (Swiss roll). Dùng Kernel PCA, t-SNE, UMAP, autoencoder.
- PCA không dùng nhãn → hướng phương sai lớn chưa chắc phân tách lớp tốt (khi đó dùng LDA).
- Thành phần chính khó diễn giải (tổ hợp mọi đặc trưng gốc).
- Fit PCA **chỉ trên train**, rồi transform test (tránh leakage).
- **t-SNE / UMAP** chỉ để trực quan hoá: khoảng cách giữa các cụm và kích thước cụm trên hình không có ý nghĩa định lượng.

## 6. scikit-learn

```python
from sklearn.decomposition import PCA
pca = PCA(n_components=0.95)          # giữ 95% phương sai
Z = pca.fit_transform(X_train_scaled)
pca.explained_variance_ratio_, pca.n_components_
```

---

## Câu hỏi ôn tập

1. Vì sao phải center dữ liệu trước PCA?
2. Hai đặc trưng: chiều cao (cm) và cân nặng (tấn). Không chuẩn hoá thì thành phần chính đầu sẽ ra sao?
3. Có 100 đặc trưng, 3 thành phần đầu giải thích 98% phương sai. Điều đó nói gì về dữ liệu?
4. PCA có giúp tăng accuracy của phân loại không?

<details><summary>Đáp án</summary>

1. PCA tìm hướng phương sai quanh mean. Không center thì hướng đầu tiên chủ yếu trỏ về phía mean thay vì hướng trải rộng.
2. Gần như trùng trục chiều cao vì số đo theo cm có phương sai lớn hơn rất nhiều so với số đo theo tấn.
3. Dữ liệu gần như nằm trên một không gian con 3 chiều — các đặc trưng tương quan rất mạnh.
4. Có thể (giảm nhiễu, giảm overfit) hoặc không (mất thông tin phân biệt nằm ở hướng phương sai nhỏ). Phải kiểm chứng bằng cross-validation.
</details>

## Bài tính tay

Dữ liệu 2D đã center: (−2, −2), (−1, −1), (0, 0), (1, 1), (2, 2), cộng (1, −1), (−1, 1).

**B1.** Tính ma trận hiệp phương sai (chia n − 1). Tìm trị riêng, vector riêng và explained variance ratio.

<details><summary>Đáp án</summary>

n = 7. Σx² = 4+1+0+1+4+1+1 = 12, Σy² = 12, Σxy = 4+1+0+1+4−1−1 = 8. C = [[2, 4/3], [4/3, 2]].
Trị riêng: 2 ± 4/3 → λ₁ = 10/3, λ₂ = 2/3. Vector riêng: v₁ = (1, 1)/√2, v₂ = (1, −1)/√2.
Explained variance ratio: 10/12 ≈ 0.833, 2/12 ≈ 0.167.
</details>

## Bài tập lập trình

| Bài | Hàm/Lớp |
|---|---|
| 1 | `covariance_matrix(X)` |
| 2 | `PCA` qua SVD: fit, transform, inverse_transform, explained_variance_ratio_ |
| 3 | `n_components_for_variance(ratios, threshold)` |
| 4 | `reconstruction_error(X, X_hat)` |
