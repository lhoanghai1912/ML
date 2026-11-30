# 08 — Phân cụm: K-Means, DBSCAN, Gaussian Mixture (EM)

Học không giám sát: không có nhãn, tìm cấu trúc nhóm trong dữ liệu. Ứng dụng: phân khúc khách hàng, nén ảnh (lượng tử hoá màu), tiền xử lý, phát hiện bất thường.

## 1. K-Means

Mục tiêu: tối thiểu **inertia** (tổng bình phương khoảng cách trong cụm):

```
J = Σᵢ ‖xᵢ − μ_{c(i)}‖²
```

Thuật toán Lloyd:
```
khởi tạo K tâm μ
lặp đến khi hội tụ:
    Gán:     c(i) = argmin_k ‖xᵢ − μ_k‖²
    Cập nhật: μ_k = mean{xᵢ : c(i) = k}
```

- Mỗi bước không tăng J → luôn hội tụ, nhưng tới **cực tiểu cục bộ**. Chạy nhiều lần (`n_init`) lấy kết quả J nhỏ nhất.
- **K-Means++** khởi tạo: tâm đầu ngẫu nhiên; mỗi tâm tiếp theo chọn điểm x với xác suất ∝ D(x)² (bình phương khoảng cách tới tâm gần nhất đã chọn). Tâm trải đều → hội tụ nhanh và tốt hơn.
- Độ phức tạp mỗi vòng O(n·K·d).
- Giả định ngầm: cụm hình cầu, kích thước tương đương. Thất bại với cụm dài, lồng nhau (hình trăng khuyết, vòng tròn), mật độ khác nhau. Cần chuẩn hoá.

**Chọn K**:
- **Elbow**: vẽ J theo K, chọn điểm "khuỷu tay".
- **Silhouette**: với mỗi điểm, `a` = khoảng cách trung bình tới điểm cùng cụm, `b` = khoảng cách trung bình nhỏ nhất tới cụm khác; `s = (b − a)/max(a, b)` ∈ [−1, 1]. Trung bình càng cao càng tốt.
- Kiến thức nghiệp vụ.

## 2. DBSCAN

Cụm = vùng **mật độ cao** liên thông. Hai tham số: `eps` (bán kính), `min_samples`.

- **Core point**: có ≥ min_samples điểm (tính cả chính nó) trong bán kính eps.
- **Border point**: không phải core nhưng nằm trong eps của một core.
- **Noise**: còn lại (nhãn −1).

```
với mỗi điểm chưa thăm p:
    nếu p là core: tạo cụm mới, BFS mở rộng qua các core lân cận,
                  gán mọi điểm với tới được (core + border) vào cụm
```

- Ưu: không cần biết K, tìm được cụm hình dạng bất kỳ, tự phát hiện nhiễu.
- Nhược: khó chọn eps (dùng đồ thị k-distance: sắp xếp khoảng cách tới láng giềng thứ min_samples, chọn eps ở khuỷu), kém khi các cụm có mật độ rất khác nhau (→ HDBSCAN), kém ở số chiều cao.

## 3. Gaussian Mixture Model & EM

Dữ liệu sinh từ K Gaussian: `p(x) = Σ_k π_k N(x; μ_k, Σ_k)`. Gán **mềm**: mỗi điểm có xác suất thuộc từng cụm.

**Expectation–Maximization**:
```
E-step: responsibility  r_ik = π_k N(xᵢ; μ_k, Σ_k) / Σ_j π_j N(xᵢ; μ_j, Σ_j)
M-step: N_k = Σᵢ r_ik
        π_k = N_k / n
        μ_k = Σᵢ r_ik xᵢ / N_k
        Σ_k = Σᵢ r_ik (xᵢ − μ_k)(xᵢ − μ_k)ᵀ / N_k   (+ reg·I cho ổn định)
```

- Log-likelihood `Σᵢ log Σ_k π_k N(xᵢ; μ_k, Σ_k)` không giảm qua mỗi vòng EM.
- Tính E-step trong log-space với **log-sum-exp** để tránh underflow.
- K-Means là trường hợp giới hạn của GMM: Σ_k = σ²I với σ → 0 (gán cứng).
- Chọn K bằng BIC/AIC. GMM bắt được cụm hình elip, kích thước khác nhau.

**EM là thuật toán tổng quát** cho mô hình có biến ẩn: HMM (Baum–Welch), dữ liệu thiếu, topic models.

## 4. Phân cụm phân cấp (Agglomerative)

Bắt đầu mỗi điểm một cụm, lặp gộp hai cụm gần nhất. Linkage: single (min), complete (max), average, **Ward** (tăng phương sai ít nhất). Kết quả là dendrogram — cắt ở độ cao bất kỳ để được số cụm mong muốn. O(n²) bộ nhớ.

## 5. scikit-learn

```python
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, adjusted_rand_score
km = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X); km.inertia_
gmm = GaussianMixture(n_components=4, covariance_type="full").fit(X); gmm.bic(X)
```

---

## Câu hỏi ôn tập

1. Vì sao inertia luôn giảm khi tăng K? Có nên chọn K làm inertia nhỏ nhất?
2. Dữ liệu hai hình trăng khuyết lồng nhau: K-Means hay DBSCAN?
3. Khác biệt gán cứng (K-Means) và gán mềm (GMM)?
4. Vì sao K-Means cần chạy nhiều lần với khởi tạo khác nhau?
5. Điểm noise trong DBSCAN có phải luôn là lỗi dữ liệu?

<details><summary>Đáp án</summary>

1. Thêm tâm chỉ có thể làm khoảng cách tới tâm gần nhất giảm hoặc giữ nguyên. K = n cho inertia 0 — vô nghĩa. Dùng elbow/silhouette.
2. DBSCAN — K-Means chỉ tạo được ranh giới tuyến tính (Voronoi) giữa các tâm.
3. Cứng: mỗi điểm thuộc đúng 1 cụm. Mềm: xác suất thuộc từng cụm, phản ánh độ bất định ở vùng chồng lấn.
4. Thuật toán chỉ hội tụ tới cực tiểu cục bộ phụ thuộc khởi tạo.
5. Không — có thể là bất thường đáng quan tâm (gian lận), hoặc eps/min_samples chưa phù hợp.
</details>

## Bài tính tay

Điểm 1D: [1, 2, 3, 10, 11, 12]. K = 2, tâm khởi tạo μ₁ = 1, μ₂ = 3.

**B1.** Chạy K-Means tới hội tụ. Ghi lại gán cụm và tâm mỗi vòng. Inertia cuối?

**B2.** DBSCAN với eps = 1.5, min_samples = 2 trên cùng dữ liệu cộng thêm điểm 20. Kết quả?

<details><summary>Đáp án</summary>

**B1.** Vòng 1: gán {1, 2} → μ₁, {3, 10, 11, 12} → μ₂ (2 cách đều 1 và 3, chọn tâm có chỉ số nhỏ). Cập nhật μ₁ = 1.5, μ₂ = 9. Vòng 2: {1, 2, 3} và {10, 11, 12}, μ₁ = 2, μ₂ = 11. Vòng 3: không đổi → hội tụ. Inertia = (1 + 0 + 1)·2 = 4.

**B2.** Cụm 0 = {1, 2, 3}, cụm 1 = {10, 11, 12}, điểm 20 = noise (−1).
</details>

## Bài tập lập trình

| Bài | Hàm/Lớp |
|---|---|
| 1 | `kmeans_plus_plus_init(X, k, rng)` |
| 2 | `KMeans` (Lloyd, n_init, inertia_) |
| 3 | `silhouette_score(X, labels)` |
| 4 | `DBSCAN` |
| 5 | `GaussianMixture` (EM, full covariance, log-sum-exp) |
