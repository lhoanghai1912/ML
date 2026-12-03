# 08 — Phân cụm: K-Means, DBSCAN, Gaussian Mixture (EM)

## Học xong module này bạn làm được gì

- Phát biểu bài toán phân cụm, hiểu vì sao kết quả phụ thuộc thang đo và vì sao số hiệu cụm không có ý nghĩa cố định.
- Dẫn được vì sao thuật toán Lloyd không làm tăng inertia; cài K-Means với khởi tạo K-Means++ và chạy nhiều lần (`n_init`).
- Chọn số cụm bằng elbow và Silhouette, tính Silhouette bằng tay.
- Hiểu DBSCAN qua ba loại điểm core, border, noise; biết vì sao thứ tự duyệt quyết định nhãn của điểm biên.
- Hiểu Gaussian Mixture và thuật toán EM, tính E-step trong không gian log bằng log-sum-exp, `slogdet`, `solve`.
- Làm hết 5 bài trong `exercises.py`.

## Cần biết trước

- NumPy: `shape`, `axis`, broadcasting, `argmin`/`argmax`, mặt nạ boolean (module 00, mục 6).
- Khoảng cách Euclid và ma trận khoảng cách giữa mọi cặp điểm (module 00, mục 2).
- Phương sai, hiệp phương sai, định lý Bayes, mật độ Gauss nhiều chiều, log-sum-exp, ma trận hiệp phương sai `C = (1/n)·X_cᵀX_c` (module 00, mục 5).
- Các ô **Nhắc lại** trong bài tóm tắt đúng phần cần dùng.

## Bảng ký hiệu

| Ký hiệu | Nghĩa | Shape | Trong code |
|---|---|---|---|
| `n`, `d` | số mẫu, số đặc trưng | số | `X.shape` |
| `X` | ma trận dữ liệu, hàng i là mẫu thứ i | `(n, d)` | `X` |
| `xᵢ` | mẫu thứ i (hàng i của X) | `(d,)` | `X[i]` |
| `i` | chỉ số mẫu, đếm từ 0 như trong code | | |
| `K` | số cụm (số thành phần của GMM) | số | `n_clusters`, `n_components`, tham số `k` của bài 1 |
| `k` | chỉ số cụm, đếm từ 0: cụm 0, cụm 1, …, cụm K−1 | | |
| `μ_k` | tâm cụm k (K-Means) hoặc trung bình thành phần k (GMM) | `(d,)` | hàng k của `cluster_centers_`, `means_` |
| `zᵢ` | nhãn cụm của mẫu i, một số trong 0…K−1 | số | `labels_[i]` |
| `G_k` | tập chỉ số các mẫu thuộc cụm k: `{i : zᵢ = k}`; `\|G_k\|` là số phần tử | | `labels == k` |
| `‖u‖` | độ dài Euclid `√(Σⱼ uⱼ²)`; `‖xᵢ − μ_k‖` là khoảng cách Euclid | số | |
| `J` | inertia: tổng bình phương khoảng cách tới tâm cụm của mình | số | `inertia_` |
| `D(x)` | khoảng cách từ x tới tâm **gần nhất** trong các tâm đã chọn (K-Means++) | số | |
| `a(i)`, `b(i)`, `s(i)` | ba đại lượng của Silhouette (mục 3.2) | số | |
| `eps`, `min_samples` | bán kính và ngưỡng số láng giềng của DBSCAN | số | `eps`, `min_samples` |
| `w_k` | trọng số thành phần k của GMM, `w_k ≥ 0`, `Σ_k w_k = 1` | `(K,)` cả bộ | `weights_` |
| `C_k` | ma trận hiệp phương sai của thành phần k | `(d, d)` | `covariances_[k]`, cả bộ `(K, d, d)` |
| `𝒩(x; μ, C)` | mật độ Gauss nhiều chiều (module 00 viết `N`, ở đây viết `𝒩` để khỏi lẫn với `N_k`) | số | |
| `rᵢₖ` | responsibility: xác suất mẫu i thuộc thành phần k; xếp thành ma trận R | R: `(n, K)` | `predict_proba(X)` |
| `N_k` | `Σᵢ rᵢₖ`, "số mẫu mềm" của thành phần k | số | |
| `ℓ`, `L̄` | log-likelihood của cả bộ dữ liệu; `L̄ = ℓ/n` là log-likelihood trung bình | số | `log_likelihood_history` lưu `L̄` |
| `I` | ma trận đơn vị `(d, d)`: đường chéo bằng 1, ô khác bằng 0 | `(d, d)` | `np.eye(d)` |
| `reg` | số dương nhỏ cộng vào đường chéo hiệp phương sai | số | `reg` |

Trong bài, `log` là logarit tự nhiên (ln). Chữ `j` chỉ dùng cho chỉ số đặc trưng.

## Mục lục

1. Bài toán phân cụm
2. K-Means
3. Chọn số cụm: elbow và Silhouette
4. DBSCAN
5. Gaussian Mixture và EM
6. Phân cụm phân cấp (Agglomerative)
7. So sánh và khi nào dùng
8. Lỗi hay gặp
9. scikit-learn

Cuối file: câu hỏi ôn tập, bài tính tay, bảng bài tập lập trình.

---

## 1. Bài toán phân cụm

### 1.1. Học không giám sát và ví dụ chạy suốt bài

Học không giám sát: không có nhãn, tìm cấu trúc nhóm trong dữ liệu. Ứng dụng: phân khúc khách hàng, nén ảnh (lượng tử hoá màu), tiền xử lý, phát hiện bất thường.

Ở module 01–07, mỗi mẫu có nhãn y và ta học cách đoán y. Ở đây chỉ có X. **Phân cụm** (clustering) chia n mẫu thành các nhóm sao cho mẫu trong cùng nhóm "giống nhau" hơn mẫu khác nhóm. Kết quả là một vector nhãn `z (n,)`; ba thuật toán trong module khác nhau ở chỗ hiểu "giống nhau" thế nào:

- **K-Means**: gần cùng một tâm.
- **DBSCAN**: nối được với nhau qua một vùng dày đặc điểm.
- **Gaussian Mixture**: cùng được sinh ra từ một phân phối Gauss.

**Ví dụ chạy suốt bài.** Sáu điểm một chiều (d = 1), mắt thường thấy ngay hai nhóm:

```
x = [1, 2, 3, 10, 11, 12]

  o  o  o                    o  o  o
--+--+--+--+--+--+--+--+--+--+--+--+--> x
  1  2  3  4  5  6  7  8  9 10 11 12
```

Một chiều để tính được bằng tay; mọi công thức trong bài viết cho d bất kỳ.

### 1.2. Khoảng cách, chuẩn hoá và nhãn cụm không có thứ tự

> **Nhắc lại — khoảng cách Euclid** (chi tiết: module 00, mục 2). `‖a − b‖ = √(Σⱼ (aⱼ − bⱼ)²)`. Để tính bình phương khoảng cách giữa mọi cặp hàng của hai ma trận cùng d cột mà không cần vòng lặp, dùng đẳng thức `‖a − b‖² = ‖a‖² + ‖b‖² − 2a·b` cùng broadcasting; kết quả có thể ra số âm rất nhỏ do làm tròn, nên kẹp về ≥ 0 trước khi lấy căn.

Cả ba thuật toán dựa trên khoảng cách Euclid, nên chúng **nhạy với thang đo** giống KNN (module 03). Một khách hàng có tuổi (20–60) và thu nhập (hàng chục triệu đồng): đổi đơn vị thu nhập từ triệu sang nghìn đồng làm cột thu nhập lớn gấp 1000 lần và át hẳn cột tuổi, cụm tìm được đổi theo. Vì vậy thường **chuẩn hoá** từng cột `(x − mean)/std` trước khi phân cụm (module 00, mục 1). Bài tập không yêu cầu chuẩn hoá bên trong các lớp; test dùng dữ liệu cùng thang đo sẵn.

**Số hiệu cụm không có ý nghĩa cố định.** Cùng một cách chia `{1, 2, 3}` và `{10, 11, 12}` có thể được ghi là `z = [0, 0, 0, 1, 1, 1]` hay `z = [1, 1, 1, 0, 0, 0]`. Hai kết quả này là một. Vì vậy khi so hai cách phân cụm, người ta dùng chỉ số không phụ thuộc tên nhãn như **Adjusted Rand Index** (ARI: bằng 1 khi hai cách chia trùng nhau hoàn toàn, quanh 0 khi khớp không hơn ngẫu nhiên), và test K-Means so **tập** tâm đã sắp xếp chứ không so từng vị trí.

## 2. K-Means

### 2.1. Hàm mục tiêu: inertia

K-Means đại diện mỗi cụm bằng một **tâm** `μ_k` và đòi mỗi điểm gần tâm cụm của mình. Mục tiêu: tối thiểu **inertia** (tổng bình phương khoảng cách trong cụm):

```
J = Σᵢ ‖xᵢ − μ_{c(i)}‖²
```

Ở công thức gốc trên, `c(i)` là cụm của điểm i; bài này viết là `zᵢ`, nên `J = Σᵢ ‖xᵢ − μ_{zᵢ}‖²`. J phụ thuộc hai nhóm biến: nhãn `z` và các tâm `μ_0, …, μ_{K−1}`. Thuộc tính `inertia_` của bài 2 chính là J (tổng, **không** chia n, khoảng cách **bình phương**).

Ví dụ: với `z = [0, 0, 0, 1, 1, 1]`, `μ_0 = 2`, `μ_1 = 11`, mỗi nhóm đóng góp `1² + 0² + 1² = 2`, nên `J = 4`.

### 2.2. Thuật toán Lloyd và vì sao J không tăng

Tối thiểu J đồng thời theo z và μ là bài toán khó (số cách chia n điểm thành K nhóm tăng theo hàm mũ). Thuật toán **Lloyd** tối ưu luân phiên: giữ μ cố định tối ưu z, rồi giữ z cố định tối ưu μ.

Thuật toán Lloyd:
```
khởi tạo K tâm μ
lặp đến khi hội tụ:
    Gán:     c(i) = argmin_k ‖xᵢ − μ_k‖²
    Cập nhật: μ_k = mean{xᵢ : c(i) = k}
```

Vì sao mỗi bước đều không làm J tăng:

- **Bước gán.** μ cố định, J là tổng các số hạng riêng rẽ theo từng i, nên chọn `zᵢ` riêng cho từng điểm. Số hạng của điểm i nhỏ nhất khi `zᵢ` là tâm gần nhất. Mỗi số hạng giảm hoặc giữ nguyên, nên J không tăng.
- **Bước cập nhật.** z cố định, J tách thành tổng theo từng cụm `Σ_{i∈G_k} ‖xᵢ − μ_k‖²`. Với một cụm, đạo hàm theo `μ_k` là `−2 Σ_{i∈G_k} (xᵢ − μ_k)`; cho bằng 0 được `μ_k = (1/|G_k|) Σ_{i∈G_k} xᵢ`, tức **trung bình** của cụm. Hàm này là tổng các parabol theo từng toạ độ (hệ số bậc hai `|G_k| > 0`), nên điểm đó là cực tiểu. Điều kiện: cụm **không rỗng**; cụm rỗng không có trung bình (mục 2.5).

Kết luận:

- Mỗi bước không tăng J → luôn hội tụ, nhưng tới **cực tiểu cục bộ**. Chạy nhiều lần (`n_init`) lấy kết quả J nhỏ nhất.

"Hội tụ" ở đây có nghĩa: số cách gán là hữu hạn và J không tăng, nên (với quy tắc phá hoà cố định, ví dụ chọn tâm có chỉ số nhỏ nhất khi cách đều) thuật toán dừng sau hữu hạn vòng ở một trạng thái mà gán lại không đổi gì. Trạng thái đó chưa chắc là J nhỏ nhất toàn cục.

> **Nhắc lại — argmin và phá hoà.** `np.argmin(a)` trả về chỉ số của phần tử nhỏ nhất; nếu nhiều phần tử cùng nhỏ nhất, nó trả về chỉ số **đầu tiên**. Trên ma trận bình phương khoảng cách `(n, K)`, `argmin` theo `axis=1` cho nhãn mọi điểm cùng lúc, và điểm cách đều hai tâm được gán cho tâm có chỉ số nhỏ hơn.

Độ phức tạp mỗi vòng O(n·K·d): mỗi điểm tính khoảng cách tới K tâm, mỗi khoảng cách tốn d phép tính.

### 2.3. Ví dụ số và cực tiểu cục bộ

Chạy Lloyd trên ví dụ chạy suốt bài, K = 2, khởi tạo **xấu** `μ_0 = 1`, `μ_1 = 2` (hai tâm cùng nằm trong nhóm trái):

| Vòng | Tâm đang dùng | Gán | J với nhãn mới và tâm đang dùng | Tâm mới |
|---|---|---|---|---|
| 1 | (1, 2) | `{1}`, `{2, 3, 10, 11, 12}` | 246 | (1, 7.6) |
| 2 | (1, 7.6) | `{1, 2, 3}`, `{10, 11, 12}` | 41.68 | (2, 11) |
| 3 | (2, 11) | `{1, 2, 3}`, `{10, 11, 12}` | 4 | (2, 11), không đổi: dừng |

Ở vòng 2, điểm 2 cách tâm 1 một đơn vị và cách tâm 7.6 đúng 5.6 đơn vị, nên đổi sang cụm 0; điểm 3 cũng vậy. Dù khởi tạo xấu, ví dụ này vẫn tới đáp án tốt nhất `J = 4`.

**Không phải lúc nào cũng may như vậy.** Bốn điểm hai chiều là bốn góc hình chữ nhật dài 4, cao 1, K = 2:

```
   (0,1) o-------------------o (4,1)
         |                   |
   (0,0) o-------------------o (4,0)
```

| Khởi tạo | Kết quả dừng | J |
|---|---|---|
| `(0, 0.5)` và `(4, 0.5)` | trái / phải | 4 · 0.25 = **1** |
| `(2, 0)` và `(2, 1)` | dưới / trên | 4 · 4 = **16** |

Với cách chia "dưới / trên", điểm `(0, 0)` cách tâm `(2, 0)` là 2 và cách tâm `(2, 1)` là √5, nên gán lại không đổi gì: Lloyd dừng ở một **cực tiểu cục bộ** tệ gấp 16 lần. Đó là lý do cần khởi tạo tốt (mục 2.4) và chạy nhiều lần (mục 2.5).

### 2.4. Khởi tạo K-Means++ (bài 1)

Khởi tạo bằng K điểm ngẫu nhiên hay rơi vào tình huống hai tâm cùng một nhóm. **K-Means++** cố tình chọn các tâm xa nhau:

- **K-Means++** khởi tạo: tâm đầu ngẫu nhiên; mỗi tâm tiếp theo chọn điểm x với xác suất ∝ D(x)² (bình phương khoảng cách tới tâm gần nhất đã chọn). Tâm trải đều → hội tụ nhanh và tốt hơn.

"∝" đọc là "tỉ lệ với": xác suất chọn điểm i là

```
P(chọn i) = D(xᵢ)² / Σ_t D(x_t)²          (t chạy qua mọi n điểm)
```

Mẫu số làm các xác suất cộng lại bằng 1. Điểm đã là tâm có `D = 0` nên không bao giờ bị chọn lại.

**Ví dụ số.** Chạy trên ví dụ chạy suốt bài với K = 3, giả sử tâm đầu là điểm 1:

| x | 1 | 2 | 3 | 10 | 11 | 12 | Tổng |
|---|---|---|---|---|---|---|---|
| D(x)² (tâm đã chọn: 1) | 0 | 1 | 4 | 81 | 100 | 121 | 307 |
| Xác suất | 0 | 0.003 | 0.013 | 0.264 | 0.326 | 0.394 | 1 |

Xác suất tâm thứ hai rơi vào nhóm phải là `302/307 ≈ 0.984`. Nếu dùng xác suất ∝ D (không bình phương), D = `[0, 1, 2, 9, 10, 11]`, tổng 33, xác suất đó chỉ còn `30/33 ≈ 0.909`: bình phương đẩy mạnh hơn về phía điểm xa. Giả sử tâm thứ hai là 11. D(x) giờ là khoảng cách tới tâm **gần hơn** trong hai tâm `{1, 11}`:

```
D(x)² = [0, 1, 4, 1, 0, 1],  tổng 7,  xác suất = [0, 1/7, 4/7, 1/7, 0, 1/7]
```

Tâm thứ ba nhiều khả năng là điểm 3 (4/7), nơi đang xa mọi tâm nhất.

Quy ước bài 1 (docstring): tâm đầu là `X[rng.integers(n)]`; mỗi tâm sau chọn chỉ số bằng `rng.choice(n, p=...)` với `p` là vector xác suất ở trên, shape `(n,)`, tổng bằng 1; kết quả là mảng `(K, d)` gồm các **hàng của X** (test kiểm mỗi tâm trùng một điểm dữ liệu). Vài điểm cần để ý:

- `D(x)` là khoảng cách tới tâm **gần nhất** trong mọi tâm đã chọn, không phải tới tâm vừa chọn. Với ma trận bình phương khoảng cách `(n, số tâm đã chọn)`, lấy `min` theo `axis=1`.
- Phải bình phương: test `test_kmeanspp_d2` lặp nhiều seed trên dữ liệu ba điểm và kiểm tần suất chọn hai điểm gần nhau đủ nhỏ, đúng như xác suất ∝ D² cho ra; dùng ∝ D thì tần suất này lớn gần gấp 10 lần và test báo lỗi.
- Mọi số ngẫu nhiên lấy từ `rng` được truyền vào, không tạo generator mới, để kết quả lặp lại được theo seed.
- Điều kiện: dữ liệu phải có ít nhất K điểm khác nhau. Nếu mọi D bằng 0 khi chưa đủ K tâm, mẫu số bằng 0 và `p` thành `nan`.

### 2.5. Lớp KMeans: n_init, cụm rỗng, điều kiện dừng (bài 2)

Docstring bài 2 quy định:

- `fit(X)` chạy `n_init` lần; mỗi lần khởi tạo bằng K-Means++ (bài 1) rồi lặp gán/cập nhật tối đa `max_iter` vòng, **dừng sớm** khi tâm mới gần như trùng tâm cũ (`np.allclose`). Giữ lần chạy có inertia nhỏ nhất.
- Sau `fit` có ba thuộc tính: `cluster_centers_ (K, d)`, `labels_ (n,)`, `inertia_` (số thực). Ba thứ này phải **khớp nhau**: `labels_` là nhãn tâm gần nhất theo đúng `cluster_centers_` cuối cùng, `inertia_` tính theo đúng nhãn và tâm đó. Test kiểm `predict(X)` trả về đúng `labels_`.
- `predict(X)` trả về nhãn của tâm gần nhất, shape `(n,)`, như bước gán.
- `fit` phải **`return self`**: test gọi nối chuỗi `KMeans(...).fit(X).predict(X)` và `KMeans(...).fit(X).inertia_`. Thiếu dòng này, `fit` trả về `None` và test báo `AttributeError`.

**Một `rng` dùng nối tiếp cho cả `n_init` lần.** Docstring ghi: tạo `rng = np.random.default_rng(seed)` **một lần** và dùng tiếp nối cho mọi lần chạy. Lý do: nếu mỗi lần chạy lại tạo generator mới từ cùng `seed`, cả `n_init` lần cho **cùng** một khởi tạo, `n_init = 20` chẳng khác `n_init = 1`. Đoạn dưới minh hoạ trên số ngẫu nhiên thường:

```python
import numpy as np

same = [np.random.default_rng(7).integers(100) for _ in range(3)]   # tạo lại generator mỗi lần
rng = np.random.default_rng(7)
chained = [rng.integers(100) for _ in range(3)]                       # một generator dùng tiếp
print(same[0] == same[1] == same[2], chained[0] == chained[1] == chained[2])   # True False
```

Test `test_kmeans_n_init` dựng 8 cụm tách rời, nơi một lần chạy hay kẹt cực tiểu cục bộ, và kiểm `n_init = 20` cho inertia không tệ hơn lần chạy tốt nhất trong 30 lần `n_init = 1`; tạo lại generator mỗi lần thì không đạt.

**Cụm rỗng giữ tâm cũ.** Sau bước gán, có thể có tâm không được điểm nào chọn (ví dụ một tâm nằm xa mọi điểm). Trung bình của tập rỗng không xác định: `np.mean` trên mảng rỗng trả về `nan` kèm cảnh báo, và `nan` lan ra làm hỏng các vòng sau. Quy ước bài 2: tâm của cụm rỗng **giữ nguyên** vị trí cũ. (scikit-learn chọn cách khác: chuyển tâm đó tới điểm đang xa tâm của nó nhất.)

**Điều kiện dừng.** `np.allclose(a, b)` trả về `True` khi mọi cặp phần tử chênh nhau không quá một sai số nhỏ (mặc định `1e-8 + 1e-5·|b|`). So bằng `==` trên số thực có thể không bao giờ đúng do làm tròn; `max_iter` chặn trường hợp không dừng.

### 2.6. Giả định ngầm và giới hạn

- Độ phức tạp mỗi vòng O(n·K·d).
- Giả định ngầm: cụm hình cầu, kích thước tương đương. Thất bại với cụm dài, lồng nhau (hình trăng khuyết, vòng tròn), mật độ khác nhau. Cần chuẩn hoá.

Vì mỗi điểm theo tâm gần nhất, ranh giới giữa hai tâm là **đường trung trực** của đoạn nối chúng (với d = 2; tổng quát là siêu phẳng). Không gian bị chia thành các ô lồi gọi là **ô Voronoi**. Hai hình trăng khuyết lồng nhau không thể tách bằng một đường thẳng, nên K-Means cắt ngang cả hai:

```
 Dữ liệu thật (2 hình trăng)        K-Means, K = 2 (cắt bằng đường thẳng)
      aaaaaa                              aaaa|bb
    aa      aa                          aa    |  bb
   a     bb   a                        a     a|b   b
          b    b                              |b    b
           bb  bb                             | bb  bb
             bbbb                             |   bbbb
```

Hình phải giữ nguyên vị trí các điểm của hình trái, nhưng chữ là cụm K-Means gán: mọi điểm bên trái đường `|` thuộc cụm a, mọi điểm bên phải thuộc cụm b. Đầu trăng a bên phải và đầu trăng b bên trái bị gán sai cụm.

Ngoài ra: điểm ngoại lai kéo tâm lệch (trung bình nhạy với giá trị cực đoan); cụm có kích thước rất khác nhau bị cắt sai vì ranh giới luôn nằm giữa hai tâm. GMM (mục 5) bỏ được giả định cụm tròn, DBSCAN (mục 4) bỏ được giả định cụm lồi.

## 3. Chọn số cụm: elbow và Silhouette

K-Means và GMM cần biết trước K. Không có nhãn nên không có "accuracy" để chọn; ta dùng các chỉ số chỉ dựa vào X và nhãn cụm.

**Chọn K**:
- **Elbow**: vẽ J theo K, chọn điểm "khuỷu tay".
- **Silhouette**: với mỗi điểm, `a` = khoảng cách trung bình tới điểm cùng cụm, `b` = khoảng cách trung bình nhỏ nhất tới cụm khác; `s = (b − a)/max(a, b)` ∈ [−1, 1]. Trung bình càng cao càng tốt.
- Kiến thức nghiệp vụ.

### 3.1. Elbow

Inertia nhỏ nhất **luôn giảm (hoặc giữ nguyên) khi tăng K**: lấy lời giải tốt nhất với K cụm, thêm một tâm đặt trùng một điểm bất kỳ thì không điểm nào xa tâm gần nhất hơn trước. Với K = n, mỗi điểm một tâm, J = 0. Vì vậy không chọn K làm J nhỏ nhất, mà tìm chỗ J **thôi giảm mạnh**: thêm cụm sau chỗ đó chỉ là chia nhỏ một nhóm thật. Trên đồ thị J theo K, chỗ đó trông như khuỷu tay. Bảng ở mục 3.3 có ví dụ số. Nhược điểm: nhiều bộ dữ liệu thật không có khuỷu rõ, và đọc khuỷu là cảm tính.

### 3.2. Silhouette (bài 3)

Silhouette chấm từng điểm: điểm có nằm gọn trong cụm của mình và xa các cụm khác không. Với điểm i thuộc cụm `zᵢ`:

```
a(i) = (1/(|G_{zᵢ}| − 1)) · Σ_{t ∈ G_{zᵢ}, t ≠ i} ‖xᵢ − x_t‖           TB khoảng cách tới các điểm KHÁC cùng cụm
b(i) = min_{k ≠ zᵢ} (1/|G_k|) · Σ_{t ∈ G_k} ‖xᵢ − x_t‖                 TB tới cụm khác gần nhất
s(i) = (b(i) − a(i)) / max(a(i), b(i))                                 nếu |G_{zᵢ}| ≥ 2
s(i) = 0                                                               nếu |G_{zᵢ}| = 1
Silhouette = (1/n) Σᵢ s(i)
```

- **Mẫu số `|G_{zᵢ}| − 1`.** Tổng trong `a(i)` bỏ chính điểm i (khoảng cách 0), nên chỉ còn `|G_{zᵢ}| − 1` số hạng. Chia cho `|G_{zᵢ}|` sẽ kéo `a(i)` nhỏ đi sai. Ví dụ điểm 1 trong cụm `{1, 2, 3}`: đúng là `(1 + 2)/2 = 1.5`; chia 3 được 1, sai.
- **Cụm một phần tử.** Khi đó không có "điểm khác cùng cụm", `a(i)` không xác định. Quy ước (docstring bài 3, giống scikit-learn): `s(i) = 0`. Điểm đó vẫn được tính trong trung bình chia n.
- **Khoảng cách Euclid thường, không bình phương** (khác inertia). Nếu tính qua ma trận bình phương khoảng cách thì kẹp ≥ 0 rồi lấy căn.
- **Miền giá trị.** a, b ≥ 0 nên `|b − a| ≤ max(a, b)`, do đó `s(i) ∈ [−1, 1]`. `s(i)` gần 1: điểm gần cụm mình hơn hẳn cụm khác; gần 0: điểm nằm trên ranh giới; âm: điểm gần cụm khác hơn, nhiều khả năng bị gán sai.
- **Điều kiện.** Cần ít nhất 2 cụm để có `b(i)`; scikit-learn còn đòi số cụm không quá n − 1 và báo lỗi nếu vi phạm. Mẫu số `max(a, b)` chỉ bằng 0 khi điểm i trùng toạ độ với mọi điểm liên quan, trường hợp bài tập không gặp.

Test so kết quả với `sklearn.metrics.silhouette_score` trên dữ liệu 4 cụm với cả nhãn đúng và nhãn ngẫu nhiên, và trên một bộ có cụm một phần tử. Chi phí: cần khoảng cách giữa mọi cặp điểm, bộ nhớ `O(n²)`.

### 3.3. Ví dụ số và cách đọc

**Silhouette từng điểm**, ví dụ chạy suốt bài với `z = [0, 0, 0, 1, 1, 1]`:

| Điểm | a(i) | b(i) | s(i) |
|---|---|---|---|
| 1 | (1 + 2)/2 = 1.5 | (9 + 10 + 11)/3 = 10 | (10 − 1.5)/10 = 0.85 |
| 2 | (1 + 1)/2 = 1 | (8 + 9 + 10)/3 = 9 | 8/9 ≈ 0.889 |
| 3 | (2 + 1)/2 = 1.5 | (7 + 8 + 9)/3 = 8 | 6.5/8 = 0.8125 |

Ba điểm bên phải đối xứng nên có cùng ba giá trị. Silhouette = `(0.85 + 0.889 + 0.8125)·2/6 ≈ 0.850`.

Thêm điểm 20 thành một cụm riêng (`z = [0, 0, 0, 1, 1, 1, 2]`): điểm 20 có `s = 0` theo quy ước; điểm 12 giờ có `b = min(10, 8) = 8` (cụm `{20}` gần hơn), `s = (8 − 1.5)/8 = 0.8125`. Silhouette = `(0.85 + 2·0.889 + 3·0.8125 + 0)/7 ≈ 0.724`.

Nhãn xen kẽ vô lý `z = [0, 1, 0, 1, 0, 1]`: điểm 2 nằm cùng cụm với 10 và 12, `a = (8 + 10)/2 = 9`, `b = (1 + 1 + 9)/3 ≈ 3.667`, `s ≈ −0.593`. Silhouette cả bộ ≈ −0.111: âm báo hiệu cách chia tệ.

**Elbow và Silhouette theo K** trên ví dụ chạy suốt bài (mỗi dòng là một cách chia có J nhỏ nhất; với K = 3, 4, 5 có nhiều cách chia cùng J, bảng chọn một cách):

| K | Cách chia | J | Silhouette |
|---|---|---|---|
| 1 | `{1, 2, 3, 10, 11, 12}` | 125.5 | không xác định |
| 2 | `{1, 2, 3}`, `{10, 11, 12}` | 4 | 0.850 |
| 3 | `{1}`, `{2, 3}`, `{10, 11, 12}` | 2.5 | 0.504 |
| 4 | `{1}`, `{2, 3}`, `{10}`, `{11, 12}` | 1 | 0.167 |
| 5 | `{1}`, `{2}`, `{3}`, `{10}`, `{11, 12}` | 0.5 | 0.083 |
| 6 | mỗi điểm một cụm | 0 | không xác định |

```
    J
125.5 +  *
      |
      |
    4 +      *
  2.5 +          *
    1 +              *
  0.5 +                  *
    0 +                      *
      +--+---+---+---+---+---+--> K
         1   2   3   4   5   6
```

(Trục tung không theo tỉ lệ.) Từ K = 1 sang K = 2, J giảm 121.5; sau đó mỗi bước chỉ giảm thêm nhiều nhất 1.5. Đường gần như phẳng sau K = 2: khuỷu ở K = 2. Silhouette cao nhất cũng ở K = 2. Hai cách đồng ý; khi chúng không đồng ý, xét thêm ý nghĩa nghiệp vụ (ví dụ bộ phận marketing chỉ xử lý được 3–5 phân khúc khách hàng).

## 4. DBSCAN

Cụm = vùng **mật độ cao** liên thông. Hai tham số: `eps` (bán kính), `min_samples`.

### 4.1. Core, border, noise

**Láng giềng** của điểm i là mọi điểm t có `‖xᵢ − x_t‖ <= eps`, **tính cả chính i** (khoảng cách 0). Dấu `<=` quan trọng: điểm cách đúng `eps` vẫn là láng giềng.

- **Core point**: có ≥ min_samples điểm (tính cả chính nó) trong bán kính eps.
- **Border point**: không phải core nhưng nằm trong eps của một core.
- **Noise**: còn lại (nhãn −1).

Hai core là láng giềng của nhau thì cùng cụm; cụm là tập core "nối được" với nhau qua chuỗi core láng giềng, cộng các border bám vào chúng. Border không tự mở rộng cụm: một border có thể nằm cạnh một điểm khác không thuộc cụm mà không kéo điểm đó vào.

```
          |<-eps->|
  ●   ●   ●       ○                       ×
--+-------+-------+-------+-------+-------+--> x
  0       1       2       3       4       5
  └────── cụm 0 ──────┘                 noise

● core: đủ min_samples láng giềng
○ border: không đủ, nhưng ở trong eps của một core
× noise: không core, không cạnh core nào
```

Toạ độ (một chiều): `x = [0, 0.5, 1, 2, 5]`, `eps = 1`, `min_samples = 3`. Số láng giềng tính cả chính nó: điểm 0 có 3 (0, 0.5, 1), điểm 0.5 có 3 (0, 0.5, 1), điểm 1 có 4 (0, 0.5, 1, 2), điểm 2 có 2 (1, 2), điểm 5 có 1. Vậy 0, 0.5, 1 là core; 2 là border (thiếu láng giềng nhưng cách core 1 đúng `eps`, dấu `<=` giữ nó lại); 5 là noise.

### 4.2. Thuật toán và quy ước của bài 4

```
với mỗi điểm chưa thăm p:
    nếu p là core: tạo cụm mới, BFS mở rộng qua các core lân cận,
                  gán mọi điểm với tới được (core + border) vào cụm
```

**BFS** (Breadth-First Search, duyệt theo chiều rộng) dùng một **hàng đợi**: lấy phần tử ở đầu, xét các láng giềng của nó, đưa phần tử mới vào cuối, lặp tới khi hàng đợi rỗng. Trong Python, `collections.deque` có `append` (thêm vào cuối) và `popleft` (lấy ở đầu), cả hai O(1).

Docstring bài 4 chốt các chi tiết mà pseudocode trên còn bỏ ngỏ:

- Duyệt i theo thứ tự `0, 1, …, n−1`. Gặp một core **chưa có nhãn** thì tạo cụm mới. Cụm đánh số `0, 1, 2, …` theo thứ tự được phát hiện.
- Trong BFS: gán nhãn cụm hiện tại cho mọi láng giềng **chưa có cụm**; chỉ những láng giềng là **core** mới được đưa tiếp vào hàng đợi để mở rộng.
- Điểm không bao giờ được gán giữ nhãn −1 (noise).
- `fit(X)` lưu kết quả vào `self.labels_` shape `(n,)` và phải **`return self`**: test gọi `DBSCAN(...).fit(X).labels_`.
- **DBSCAN không có `predict`.** Cụm được định nghĩa qua chính các điểm đã thấy; muốn gán điểm mới phải quyết định quy tắc riêng (ví dụ theo core gần nhất trong vòng `eps`), nên cả bài tập lẫn scikit-learn chỉ có `fit` (và `fit_predict`, trả thẳng nhãn).

Tính láng giềng một lần cho mọi điểm từ ma trận khoảng cách `(n, n)` (module 00, mục 2). Nếu dùng bình phương khoảng cách thì so với `eps²`: hai số không âm nên `‖u‖ <= eps` tương đương `‖u‖² <= eps²`.

Test `test_dbscan_moons` so **từng nhãn** với `sklearn.cluster.DBSCAN` trên hai hình trăng khuyết. Muốn khớp tuyệt đối thì phải theo đúng quy ước ở trên, kể cả thứ tự đánh số cụm và cách gán điểm biên (mục 4.3).

### 4.3. Ví dụ số: điểm biên và thứ tự duyệt

**Ví dụ 1.** Ví dụ chạy suốt bài thêm điểm 20: `x = [1, 2, 3, 10, 11, 12, 20]`, `eps = 1.5`, `min_samples = 3`.

| Điểm | Láng giềng (`<= 1.5`) | Số láng giềng | Loại |
|---|---|---|---|
| 1 | 1, 2 | 2 | không core |
| 2 | 1, 2, 3 | 3 | core |
| 3 | 2, 3 | 2 | không core |
| 10 | 10, 11 | 2 | không core |
| 11 | 10, 11, 12 | 3 | core |
| 12 | 11, 12 | 2 | không core |
| 20 | 20 | 1 | không core |

Duyệt theo thứ tự: điểm 1 không core, bỏ qua. Điểm 2 là core chưa có nhãn: tạo cụm 0, gán 1, 2, 3; điểm 1 và 3 không core nên không mở rộng tiếp. Điểm 3 đã có nhãn. Điểm 10 không core. Điểm 11 là core chưa có nhãn: tạo cụm 1, gán 10, 11, 12. Điểm 20 không ở trong eps của core nào: noise. Kết quả `[0, 0, 0, 1, 1, 1, −1]`; 1, 3, 10, 12 là border.

**Ví dụ 2: border nằm giữa hai cụm.** `x = [0, 0.5, 1, 2, 3, 3.5, 4]`, `eps = 1`, `min_samples = 4`:

- Điểm 1 có láng giềng `{0, 0.5, 1, 2}` (cách 2 đúng bằng 1 = eps, vẫn tính): 4, core.
- Điểm 3 có láng giềng `{2, 3, 3.5, 4}`: 4, core.
- Điểm 2 có láng giềng `{1, 2, 3}`: 3, **không** core, nhưng nằm trong eps của **cả hai** core.
- Các điểm còn lại có 3 láng giềng, không core.

Duyệt từ trái sang: core 1 gặp trước, tạo cụm 0 gồm `{0, 0.5, 1, 2}`. Tới core 3, điểm 2 đã có nhãn nên giữ nguyên; cụm 1 là `{3, 3.5, 4}`. Kết quả `[0, 0, 0, 0, 1, 1, 1]`.

Nếu đưa **cùng các điểm** theo thứ tự ngược `[4, 3.5, 3, 2, 1, 0.5, 0]`, core 3 được gặp trước và điểm 2 về cụm của nhóm phải. Core và noise không phụ thuộc thứ tự; chỉ border nằm giữa hai cụm thì phụ thuộc. Với `eps = 0.999`, điểm 1 mất láng giềng 0 và 2, không còn core nào, mọi điểm thành noise: kết quả rất nhạy với `eps`.

### 4.4. Chọn eps, ưu và nhược

- Ưu: không cần biết K, tìm được cụm hình dạng bất kỳ, tự phát hiện nhiễu.
- Nhược: khó chọn eps (dùng đồ thị k-distance: sắp xếp khoảng cách tới láng giềng thứ min_samples, chọn eps ở khuỷu), kém khi các cụm có mật độ rất khác nhau (→ HDBSCAN), kém ở số chiều cao.

Đồ thị k-distance: với mỗi điểm, tính khoảng cách tới láng giềng thứ `min_samples` (đếm cả chính nó như ở trên), sắp xếp tăng dần rồi vẽ. Điểm trong cụm có giá trị nhỏ và đều; điểm nhiễu tạo đoạn tăng vọt ở cuối; chọn eps quanh chỗ bắt đầu tăng vọt. `min_samples` thường chọn từ khoảng `2d` trở lên; lớn hơn thì ít noise giả nhưng cụm nhỏ dễ biến mất.

"Mật độ rất khác nhau": một eps vừa cho cụm thưa thì nuốt các cụm dày đứng gần nhau, còn eps vừa cho cụm dày thì biến cụm thưa thành noise. Ở số chiều cao, mọi khoảng cách gần bằng nhau (module 03, mục 8) nên khái niệm "vùng dày" mất ý nghĩa. Độ phức tạp với ma trận khoảng cách đầy đủ là `O(n²)` thời gian và bộ nhớ; scikit-learn dùng cây KD/Ball để tìm láng giềng nhanh hơn ở số chiều thấp.

## 5. Gaussian Mixture và EM

### 5.1. Mô hình hỗn hợp: gán mềm

K-Means gán **cứng**: điểm 6.5, nằm giữa hai nhóm, vẫn phải thuộc hẳn một cụm. **Gaussian Mixture Model** (GMM) gán **mềm**: mỗi điểm có xác suất thuộc từng cụm, và mỗi cụm là một phân phối Gauss có hình elip riêng.

GMM giả sử dữ liệu được **sinh ra** theo hai bước: chọn thành phần k với xác suất `w_k`, rồi lấy x từ phân phối Gauss `𝒩(μ_k, C_k)` của thành phần đó. Mật độ của x là tổng có trọng số:

```
p(x) = Σ_k w_k · 𝒩(x; μ_k, C_k)          w_k ≥ 0,  Σ_k w_k = 1,  C_k đối xứng, xác định dương
```

(Nhiều sách viết `p(x) = Σ_k π_k N(x; μ_k, Σ_k)`; bài này đổi `π_k` thành `w_k` để khỏi lẫn với số π trong `log(2π)`, và `Σ_k` thành `C_k` để khỏi lẫn với dấu tổng.) Thành phần mà điểm i thực sự đến từ là một **biến ẩn**: không quan sát được, chỉ suy ra được xác suất.

> **Nhắc lại — Gauss nhiều chiều** (chi tiết: module 00, mục 5). Với x, μ shape `(d,)` và C `(d, d)` đối xứng, **xác định dương** (`vᵀCv > 0` với mọi `v ≠ 0`, khi đó C khả nghịch và `det C > 0`):
> `log 𝒩(x; μ, C) = −½ [ d·log(2π) + log det C + (x − μ)ᵀ C⁻¹ (x − μ) ]`.
> Số hạng cuối là bình phương **khoảng cách Mahalanobis**. Khi d = 1, C là phương sai σ² và công thức thành `−½ log(2πσ²) − (x − μ)²/(2σ²)`.

> **Nhắc lại — ma trận hiệp phương sai** (chi tiết: module 00, mục 5). Với `X_c = X − x̄` (trừ trung bình từng cột), ma trận hiệp phương sai là `X_cᵀX_c` chia n (`ddof=0`) hoặc chia n − 1 (`ddof=1`), shape `(d, d)`; ô `[j, j]` là phương sai cột j, ô `[j, j′]` là hiệp phương sai hai cột. Ô ngoài đường chéo khác 0 nghĩa là đám mây điểm là elip **nghiêng**.

Mỗi thành phần GMM có `C_k` riêng, nên bắt được cụm elip dài, nghiêng, to nhỏ khác nhau, điều K-Means không làm được.

### 5.2. E-step: responsibility theo định lý Bayes

Nếu biết các tham số `w, μ, C`, xác suất điểm `xᵢ` đến từ thành phần k là, theo định lý Bayes (module 00, mục 5), tiên nghiệm `w_k` nhân likelihood `𝒩(xᵢ; μ_k, C_k)` rồi chia tổng:

```
rᵢₖ = w_k 𝒩(xᵢ; μ_k, C_k) / Σ_{k'} w_{k'} 𝒩(xᵢ; μ_{k'}, C_{k'})          (k' chạy qua K thành phần)
```

`rᵢₖ` gọi là **responsibility** (thành phần k "chịu trách nhiệm" bao nhiêu cho điểm i). Mỗi hàng của R `(n, K)` không âm và cộng lại bằng 1; test kiểm `predict_proba(X).sum(1)` bằng 1. Nhãn cứng là `argmax_k rᵢₖ`.

### 5.3. M-step: trung bình và hiệp phương sai có trọng số

Ngược lại, nếu biết R, ta ước lượng lại tham số như khi có nhãn, chỉ khác là mỗi điểm góp vào thành phần k theo trọng số `rᵢₖ`:

```
N_k = Σᵢ rᵢₖ                                               "số mẫu mềm" của thành phần k
w_k = N_k / n
μ_k = (1/N_k) Σᵢ rᵢₖ xᵢ                                     trung bình có trọng số, (d,)
C_k = (1/N_k) Σᵢ rᵢₖ (xᵢ − μ_k)(xᵢ − μ_k)ᵀ + reg·I          dùng μ_k MỚI vừa tính, (d, d)
```

`(xᵢ − μ_k)(xᵢ − μ_k)ᵀ` là **tích ngoài**: vector cột `(d, 1)` nhân vector hàng `(1, d)` cho ma trận `(d, d)` có ô `[j, j′]` bằng `(x_{ij} − μ_{kj})(x_{ij′} − μ_{kj′})`. Nếu mọi `rᵢₖ` bằng 0 hoặc 1, các công thức trên đúng là trung bình và hiệp phương sai (chia số điểm, `ddof=0`) của từng nhóm.

**Dạng ma trận** (ý tưởng vector hoá). Vector N `(K,)` là tổng theo cột của R. `RᵀX` có shape `(K, n) @ (n, d) = (K, d)`, hàng k là `Σᵢ rᵢₖ xᵢ`; chia hàng k cho `N_k` được mọi μ_k. Với `Δ_k = X − μ_k` (broadcasting, `(n, d)`), nhân hàng i của `Δ_k` với `rᵢₖ` rồi nhân trái với `Δ_kᵀ` cho `Σᵢ rᵢₖ (xᵢ − μ_k)(xᵢ − μ_k)ᵀ`, shape `(d, n) @ (n, d) = (d, d)`.

Ba điểm cần để ý ở bài 5:

- **Chia `N_k`**, không chia n hay `N_k − 1`. Test `test_gmm_full_covariance` so `C_k` của cụm lớn với hiệp phương sai **chia n** của chính cụm đó (`np.cov(A.T, bias=True)`).
- **Hiệp phương sai đầy đủ.** Test sinh một cụm elip nghiêng có hiệp phương sai ngoài đường chéo 3.5 và kiểm ô `[0, 1]` tìm được gần 3.5. Chỉ tính phương sai từng cột (ma trận đường chéo) sẽ ra ô đó bằng 0.
- **`reg·I`.** `Σᵢ rᵢₖ(vᵀ(xᵢ − μ_k))² ≥ 0` nên phần trước `reg·I` là nửa xác định dương; cộng `reg·I` làm `vᵀC_kv ≥ reg·‖v‖² > 0` với mọi `v ≠ 0`, tức C_k xác định dương, khả nghịch, `det C_k > 0`. Không có nó, một thành phần có thể co lại quanh một điểm (hoặc quanh các điểm nằm trên một đường thẳng), `det C_k → 0`, mật độ tại đó → ∞ và log-likelihood tăng vô hạn mà mô hình vô nghĩa.

Nếu một thành phần gần như không nhận điểm nào, `N_k` gần 0 và phép chia cho `N_k` không ổn định; dữ liệu của test không rơi vào trường hợp này, nhưng khi tự thử với K lớn nên để ý.

<details><summary>Vì sao M-step là các công thức trên (dẫn μ_k; w_k và C_k chấp nhận)</summary>

Giữ R cố định, M-step làm lớn nhất

```
Q = Σᵢ Σ_k rᵢₖ [ log w_k + log 𝒩(xᵢ; μ_k, C_k) ]
```

Đây là log-likelihood "như thể biết nhãn", mỗi điểm đếm vào thành phần k với trọng số `rᵢₖ`.

1. Chỉ số hạng `−½ rᵢₖ (xᵢ − μ_k)ᵀC_k⁻¹(xᵢ − μ_k)` chứa μ_k. Với A đối xứng, gradient của `uᵀAu` theo u là `2Au` (module 00, mục 3); đặt `u = xᵢ − μ_k` thì đạo hàm theo μ_k đổi dấu. Gradient của Q theo μ_k là `Σᵢ rᵢₖ C_k⁻¹(xᵢ − μ_k)`.
2. Cho bằng 0, nhân trái hai vế với C_k: `Σᵢ rᵢₖ (xᵢ − μ_k) = 0`, tức `μ_k = Σᵢ rᵢₖ xᵢ / N_k` (cần `N_k > 0`).
3. `w_k`: chỉ còn `Σ_k N_k log w_k` với ràng buộc `Σ_k w_k = 1`; lời giải là `w_k = N_k / Σ_k N_k = N_k / n` (chấp nhận, không chứng minh; trực giác: tỉ lệ số mẫu mềm).
4. `C_k`: lời giải là hiệp phương sai có trọng số chia `N_k`, tổng quát của MLE phương sai chia n (module 00, mục 5 dẫn trường hợp một chiều không trọng số). Chấp nhận, không chứng minh.
</details>

### 5.4. Thuật toán EM và ví dụ số

Gặp vòng luẩn quẩn: biết tham số thì tính được R (E-step), biết R thì tính được tham số (M-step). **Expectation–Maximization** (EM) cứ luân phiên hai bước, giống Lloyd luân phiên gán và cập nhật:

**Expectation–Maximization**:
```
E-step: responsibility  r_ik = π_k N(xᵢ; μ_k, Σ_k) / Σ_j π_j N(xᵢ; μ_j, Σ_j)
M-step: N_k = Σᵢ r_ik
        π_k = N_k / n
        μ_k = Σᵢ r_ik xᵢ / N_k
        Σ_k = Σᵢ r_ik (xᵢ − μ_k)(xᵢ − μ_k)ᵀ / N_k   (+ reg·I cho ổn định)
```

(Khối trên giữ ký hiệu sách: `π_k` là `w_k`, `Σ_k` là `C_k`, `N(…)` là `𝒩(…)`, chỉ số `j` ở mẫu số là `k'` của mục 5.2.)

Khởi tạo theo docstring bài 5: `means_` là K hàng **khác nhau** của X chọn ngẫu nhiên (`rng.choice(n, K, replace=False)`); mọi `C_k` bằng ma trận hiệp phương sai của toàn bộ X cộng `reg·I`; mọi `w_k = 1/K`. Hiệp phương sai lúc khởi tạo theo kiểu `np.cov`: mặc định chia **n − 1** và coi mỗi **hàng** là một biến, nên với X `(n, d)` phải đưa vào `X.T` (hoặc `rowvar=False`). Như vậy khởi tạo chia n − 1, còn M-step chia `N_k`; đó là quy ước của bài, chênh lệch chỉ ảnh hưởng điểm xuất phát.

**Ví dụ số** trên ví dụ chạy suốt bài, K = 2. Giả sử khởi tạo chọn được điểm 2 và 11: `μ = (2, 11)`; phương sai của x chia n − 1 là `125.5/5 = 25.1` cho cả hai thành phần (bỏ qua `reg` rất nhỏ); `w = (0.5, 0.5)`.

E-step vòng 1. Hai thành phần cùng phương sai và cùng trọng số, nên `w_k` và hệ số `1/√(2π·25.1)` triệt tiêu trong tỉ số:

```
rᵢ₀ / rᵢ₁ = exp( [(xᵢ − 11)² − (xᵢ − 2)²] / (2 · 25.1) )
x = 1:  (100 − 1)/50.2 = 1.972,  rᵢ₀ = 1/(1 + e^{−1.972}) ≈ 0.878
```

| x | 1 | 2 | 3 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|
| rᵢ₀ | 0.878 | 0.834 | 0.778 | 0.222 | 0.166 | 0.122 |
| rᵢ₁ | 0.122 | 0.166 | 0.222 | 0.778 | 0.834 | 0.878 |

Phương sai khởi tạo lớn nên gán còn rất "mềm": điểm 10 vẫn thuộc thành phần 0 với xác suất 0.222.

M-step vòng 1: `N_0 = 0.878 + 0.834 + 0.778 + 0.222 + 0.166 + 0.122 = 3` (đối xứng), `w = (0.5, 0.5)`, `μ_0 = Σ rᵢ₀xᵢ / 3 ≈ 3.464`, `μ_1 ≈ 9.536`, phương sai mới của cả hai ≈ 11.698. Hai trung bình đã dịch về phía hai nhóm, phương sai giảm một nửa.

Lặp tiếp, log-likelihood trung bình `L̄` (mục 5.5) tại mỗi E-step:

| Vòng | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| L̄ | −3.0492 | −2.8623 | −2.6733 | −2.0516 | −1.9094 | −1.9094 |

Vòng 6 cải thiện dưới `tol = 1e-6` nên dừng. Kết quả: `μ = (2, 11)`, phương sai mỗi thành phần `2/3` (cộng `reg`), `w = (0.5, 0.5)`, R gần như toàn 0 và 1. Phương sai `2/3` chính là phương sai chia n của `{1, 2, 3}`.

**EM có thể dừng sớm ở vùng phẳng.** Nếu khởi tạo chọn được điểm 2 và 3 (cùng nhóm trái), cả hai thành phần ban đầu gần như giống nhau; EM dừng sau 3 vòng với `μ ≈ (6.05, 6.89)`, phương sai ≈ 20.7, `L̄ ≈ −2.939`, kém xa −1.909: hai thành phần gần trùng nhau và cùng phủ cả bộ dữ liệu, cải thiện mỗi vòng nhỏ hơn `tol = 1e-6` nên điều kiện dừng kích hoạt. Điểm này **không** phải cực đại cục bộ: nó nằm trên vùng gần như phẳng quanh một **điểm yên ngựa** (điểm mà theo vài hướng ℓ giảm, nhưng theo hướng tách hai thành phần ra thì ℓ vẫn tăng được, chỉ rất chậm). Với `tol = 1e-15`, EM tiếp tục bò qua vùng phẳng, rồi thoát ra và tới `μ = (2, 11)`, `L̄ ≈ −1.909` sau tổng cộng 103 vòng. Ngoài trường hợp này, EM cũng có thể hội tụ tới một cực đại cục bộ thật, kém hơn cực đại toàn cục. Như K-Means, cách chữa là khởi tạo tốt hơn (scikit-learn mặc định khởi tạo GMM bằng kết quả K-Means) hoặc chạy nhiều lần (`n_init`). Bài 5 chỉ chạy một lần; test dùng dữ liệu và seed mà một lần là đủ.

### 5.5. Log-likelihood, vì sao EM không làm nó giảm, khi nào dừng

Log-likelihood của cả bộ dữ liệu dưới GMM:

```
ℓ = Σᵢ log p(xᵢ) = Σᵢ log Σ_k w_k 𝒩(xᵢ; μ_k, C_k)          L̄ = ℓ / n
```

`log` của một **tổng** không tách được thành tổng các log, nên đạo hàm của ℓ theo μ_k chứa chính `rᵢₖ`, không giải ra công thức đóng như MLE của một Gauss. EM tránh khó khăn này: cố định R thì Q ở mục 5.3 có công thức đóng.

- Log-likelihood `Σᵢ log Σ_k π_k N(xᵢ; μ_k, Σ_k)` không giảm qua mỗi vòng EM.

(Viết theo ký hiệu của bài: ℓ ở trên.) Chấp nhận, không chứng minh. Trực giác: tại tham số hiện tại, Q (cộng một hằng số) là một **cận dưới** của ℓ chạm đúng ℓ tại điểm đó; M-step đẩy cận dưới lên nên ℓ cũng lên theo. Mệnh đề đúng cho EM chuẩn, khi M-step là cực đại chính xác (`reg = 0`). Cộng `reg·I` làm M-step lệch rất nhẹ khỏi cực đại đó; với `reg = 1e-6` trên dữ liệu của test, sự sụt (nếu có) nhỏ hơn nhiều so với ngưỡng `1e-8` mà `test_gmm` cho phép. Điều này cần `reg` rất nhỏ so với phương sai dữ liệu (dữ liệu của test có phương sai mỗi cột cỡ 5–6, gấp hàng triệu lần `reg`). Nếu dữ liệu chưa chuẩn hoá có phương sai cỡ `reg` (ví dụ các cột có phương sai `1e-6`), `reg·I` không còn là chỉnh nhẹ và `L̄` có thể giảm quá `1e-8` giữa hai vòng. Test kiểm từng cặp giá trị liền nhau trong `log_likelihood_history` không giảm quá `1e-8`.

Quy ước bài 5 về lịch sử và điều kiện dừng:

- Mỗi vòng, giá trị lưu vào `self.log_likelihood_history` là **L̄** (trung bình theo n điểm, không phải tổng), tính **ở E-step**, tức với tham số trước khi M-step của vòng đó cập nhật. Đây cũng là lý do ví dụ ở mục 5.4 ghi vòng 1 là −3.0492, ứng với tham số khởi tạo.
- Dừng khi cải thiện giữa hai giá trị liền nhau nhỏ hơn `tol` (cần ít nhất hai giá trị), hoặc khi hết `max_iter` vòng. Dùng trung bình thay cho tổng giúp `tol` không phụ thuộc số mẫu.
- EM hội tụ tới một điểm dừng của ℓ, có thể là cực đại cục bộ; với `tol` lớn nó còn có thể dừng sớm ở vùng phẳng gần điểm yên ngựa, như ví dụ khởi tạo `μ = (2, 3)` ở mục 5.4.

### 5.6. Tính trong không gian log: slogdet, solve, log-sum-exp

- Tính E-step trong log-space với **log-sum-exp** để tránh underflow.

Tính thẳng `𝒩(xᵢ; μ_k, C_k)` rồi chia như mục 5.2 hỏng ở hai chỗ. (**Underflow**: số quá nhỏ bị làm tròn về 0.)

**Mật độ tràn về 0.** Một điểm cách xa mọi thành phần có log-mật độ cỡ −800: `exp(−800)` làm tròn về 0 trong `float64`, nên tử và mẫu của `rᵢₖ` đều bằng 0, `0/0 = nan`. Vì vậy E-step làm việc với **log**:

```
Aᵢₖ = log w_k + log 𝒩(xᵢ; μ_k, C_k)              ma trận A (n, K)
log p(xᵢ) = LSE(Aᵢ₀, …, Aᵢ,K−1)                  log-sum-exp theo hàng
log rᵢₖ = Aᵢₖ − log p(xᵢ)                        rồi exp để ra R
```

> **Nhắc lại — log-sum-exp** (chi tiết: module 00, mục 5). `LSE(a) = log Σ exp(aₜ) = a_max + log Σ exp(aₜ − a_max)` với `a_max` là phần tử lớn nhất. Sau khi trừ `a_max`, số mũ lớn nhất bằng 0 nên tổng ≥ 1, không tràn số và không `log 0`.

Ví dụ một hàng `A = [−800, −805]`: tính thẳng `exp` cho `[0, 0]`; theo LSE, `log p = −800 + log(1 + e^{−5}) ≈ −799.9933` và `r = [exp(−800 + 799.9933), exp(−805 + 799.9933)] ≈ [0.9933, 0.0067]`. Trên ma trận `(n, K)`, lấy max và tổng theo `axis=1` với `keepdims=True` để broadcast đúng với `(n, K)` (module 00, mục 6). `L̄` là trung bình theo i của `log p(xᵢ)`, có sẵn từ cùng phép tính.

**Định thức tràn số.** `det C` là tích các trị riêng, dễ tràn về 0 hoặc ∞ khi d lớn. `np.linalg.slogdet(C)` trả về cặp (dấu, `log |det C|`) mà không tính det trước; với C xác định dương, dấu bằng 1. **Không lập `C⁻¹`**: `np.linalg.solve(C, B)` giải hệ `CU = B`, tức cho `U = C⁻¹B`, chính xác hơn và B có thể có nhiều cột (mỗi cột một vế phải), nên giải một lần cho nhiều điểm. Ví dụ trên ma trận khác ví dụ của bài:

```python
import numpy as np

C = 0.001 * np.eye(120)                   # 120 chiều, mỗi trị riêng 0.001
print(np.linalg.det(C))                   # 0.0: 0.001^120 = 1e-360 tràn về 0
sign, logdet = np.linalg.slogdet(C)
print(sign, round(logdet, 2))             # 1.0 -828.93 = 120·log(0.001)

C2 = np.array([[2.0, 0.0], [0.0, 0.5]])
u = np.array([1.0, 1.0])                  # u = x − μ, ví dụ ở module 00 mục 5
print(u @ np.linalg.solve(C2, u))         # 2.5: bình phương khoảng cách Mahalanobis
```

### 5.7. Lớp GaussianMixture trong bài tập (bài 5)

Tóm tắt những gì test đọc:

- `fit(X)` khởi tạo như mục 5.4, lặp E-step rồi M-step tới khi dừng (mục 5.5), và phải **`return self`**: test gọi `GaussianMixture(...).fit(X).predict(X)`.
- Sau `fit`: `weights_ (K,)`, `means_ (K, d)`, `covariances_ (K, d, d)`, `log_likelihood_history` (list các L̄).
- `predict_proba(X)`: ma trận R `(n, K)` tính bằng E-step với tham số đã học; `predict(X)`: `argmax` theo hàng, shape `(n,)`.
- Test so `predict` với nhãn thật bằng ARI (không phụ thuộc tên nhãn, mục 1.2) và kiểm `weights_` gần `[1/3, 2/3]` sau khi sắp xếp.

**Quan hệ với K-Means.**

- K-Means là trường hợp giới hạn của GMM: Σ_k = σ²I với σ → 0 (gán cứng).

(Trong ký hiệu của bài: `C_k = σ²I` cho mọi k, các `w_k > 0` cố định.) Khi đó `log 𝒩(xᵢ; μ_k, σ²I) = hằng số − ‖xᵢ − μ_k‖²/(2σ²)`; σ càng nhỏ thì chênh lệch giữa các thành phần càng bị phóng đại, `rᵢₖ` tiến về 1 cho tâm gần nhất và 0 cho các tâm khác: đúng bước gán của Lloyd. M-step với R toàn 0 và 1 cho `μ_k` là trung bình cụm: đúng bước cập nhật.

**Chọn K.**

- Chọn K bằng BIC/AIC. GMM bắt được cụm hình elip, kích thước khác nhau.

**BIC** (Bayesian Information Criterion) `= −2ℓ + q·log n`, với q là số tham số tự do; **AIC** `= −2ℓ + 2q`. Thêm thành phần thường làm ℓ (cực đại) tăng (giống J giảm), nên phải phạt số tham số; chọn K có BIC (hoặc AIC) nhỏ nhất. Với hiệp phương sai đầy đủ, `q = (K − 1) + K·d + K·d(d + 1)/2` (trọng số, trung bình, nửa trên của mỗi ma trận đối xứng).

**EM là thuật toán tổng quát** cho mô hình có biến ẩn: HMM (Baum–Welch), dữ liệu thiếu, topic models.

## 6. Phân cụm phân cấp (Agglomerative)

Bắt đầu mỗi điểm một cụm, lặp gộp hai cụm gần nhất. Linkage: single (min), complete (max), average, **Ward** (tăng phương sai ít nhất). Kết quả là dendrogram — cắt ở độ cao bất kỳ để được số cụm mong muốn. O(n²) bộ nhớ.

**Linkage** là cách đo khoảng cách giữa hai **cụm**: single lấy cặp điểm gần nhất, complete lấy cặp xa nhất, average lấy trung bình mọi cặp, Ward gộp cặp cụm làm inertia tăng ít nhất (gần với mục tiêu của K-Means). **Dendrogram** là cây ghi lại thứ tự gộp, chiều cao mỗi nút là khoảng cách lúc gộp. Trên ví dụ chạy suốt bài với single linkage: gộp các cặp cách 1 trước (`{1, 2, 3}` và `{10, 11, 12}` hình thành ở độ cao 1), cuối cùng gộp hai nhóm ở độ cao 7 (khoảng cách 3 tới 10); cắt ở độ cao giữa 1 và 7 được 2 cụm. Module này không có bài tập về phần này.

## 7. So sánh và khi nào dùng

| | K-Means | DBSCAN | GMM | Agglomerative |
|---|---|---|---|---|
| Cần biết K | có | không (cần eps, min_samples) | có | có, hoặc ngưỡng cắt |
| Hình dạng cụm | cầu, lồi, cỡ tương đương | bất kỳ, liên thông | elip, cỡ khác nhau | tuỳ linkage |
| Gán | cứng | cứng, có noise (−1) | mềm (xác suất) | cứng |
| Gán điểm mới | `predict` | không có | `predict`, `predict_proba` | không có |
| Chi phí | `O(n·K·d)` mỗi vòng | `O(n²)` nếu dùng ma trận khoảng cách | `O(n·K·d²)` mỗi vòng, cộng `O(K·d³)` cho solve/slogdet | `O(n²)` bộ nhớ trở lên |
| Nhạy với | khởi tạo, ngoại lai, thang đo | eps, mật độ không đều, thang đo | khởi tạo, thang đo, d lớn (nhiều tham số) | thang đo, linkage |

- **K-Means**: baseline nhanh, n lớn, cụm gọn; nén ảnh, phân khúc thô.
- **DBSCAN**: không biết K, cụm hình dạng lạ, cần tách nhiễu (điểm GPS, phát hiện bất thường); số chiều thấp.
- **GMM**: cần xác suất thuộc cụm hoặc mật độ `p(x)` (điểm có `p(x)` thấp là bất thường), cụm elip chồng lấn.
- **Agglomerative**: n vừa phải, muốn xem cấu trúc nhiều mức qua dendrogram.

Mọi thuật toán đều trả về **một** cách chia ngay cả khi dữ liệu không có cụm thật; luôn kiểm bằng Silhouette, trực quan hoá (ví dụ sau khi giảm chiều bằng PCA, sẽ học ở module 09) và ý nghĩa nghiệp vụ.

## 8. Lỗi hay gặp

| Lỗi | Vì sao sai | Cách tránh |
|---|---|---|
| Không chuẩn hoá đặc trưng | cột đơn vị lớn át các cột khác | `StandardScaler` trong `Pipeline` (mục 9) |
| Chọn K làm inertia nhỏ nhất | J luôn giảm theo K, K = n cho J = 0 | elbow, Silhouette, BIC (mục 3, 5.7) |
| Tạo lại `default_rng(seed)` cho mỗi lần chạy trong `n_init` | mọi lần chạy giống nhau | một `rng`, dùng tiếp nối (mục 2.5) |
| K-Means++ lấy xác suất ∝ D, hoặc D tới tâm vừa chọn | sai định nghĩa, tâm kém trải đều | ∝ D², D tới tâm **gần nhất** (mục 2.4) |
| Lấy trung bình cụm rỗng | ra `nan`, hỏng các vòng sau | giữ tâm cũ (mục 2.5) |
| `labels_`/`inertia_` lấy từ trước lần cập nhật tâm cuối | không khớp `predict(X)` | tính theo tâm cuối cùng (mục 2.5) |
| Silhouette chia `\|G\|` thay vì `\|G\| − 1`, hoặc dùng khoảng cách bình phương | lệch scikit-learn | mục 3.2 |
| DBSCAN dùng `<` thay vì `<=`, không đếm chính điểm đó, hoặc mở rộng từ border | nhãn lệch scikit-learn | mục 4.1, 4.2 |
| GMM tính `exp` rồi chia | `0/0 = nan` khi điểm xa | log-sum-exp (mục 5.6) |
| GMM dùng `inv`, `det` | kém chính xác, det tràn số | `solve`, `slogdet` (mục 5.6) |
| Quên `reg·I`, hoặc chỉ tính phương sai từng cột | ma trận suy biến; mất hiệp phương sai ngoài đường chéo | mục 5.3 |
| Quên `return self` | test gọi nối chuỗi, báo `AttributeError` | mục 2.5, 4.2, 5.7 |

## 9. scikit-learn

Đoạn dưới chạy được nguyên văn. Phân cụm không có nhãn nên không có tập test để chọn mô hình: K được chọn bằng chỉ số tính từ X (Silhouette, BIC). Ở đây dữ liệu tự sinh có nhãn thật `y`, chỉ dùng **sau cùng** để minh hoạ bằng ARI (mục 1.2). Chuẩn hoá nằm trong `Pipeline` để `StandardScaler` và thuật toán phân cụm luôn đi cùng nhau.

```python
import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_blobs(n_samples=400, centers=4, cluster_std=1.0, random_state=1)
X[:, 1] *= 100                                   # cột 2 đổi đơn vị: lớn gấp 100 lần

# Chọn K bằng Silhouette; chuẩn hoá nằm trong Pipeline, KMeans là bước cuối
for K in range(2, 7):
    pipe = make_pipeline(StandardScaler(), KMeans(n_clusters=K, n_init=10, random_state=0))
    labels = pipe.fit_predict(X)
    Z = pipe[:-1].transform(X)                   # dữ liệu đã chuẩn hoá mà KMeans thấy
    print("K =", K, "inertia", round(pipe[-1].inertia_, 1), "silhouette", round(silhouette_score(Z, labels), 3))

# y chỉ dùng để minh hoạ sau khi đã chọn K = 4; phân cụm thật không có y
raw = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(X)
scaled = make_pipeline(StandardScaler(), KMeans(n_clusters=4, n_init=10, random_state=0)).fit_predict(X)
print("ARI không chuẩn hoá", round(adjusted_rand_score(y, raw), 3), "| có chuẩn hoá", round(adjusted_rand_score(y, scaled), 3))

Z = StandardScaler().fit_transform(X)
bic = {K: GaussianMixture(n_components=K, covariance_type="full", random_state=0).fit(Z).bic(Z) for K in range(1, 7)}
print("GMM: K có BIC nhỏ nhất =", min(bic, key=bic.get))
ward = AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(Z)
print("Ward ARI", round(adjusted_rand_score(y, ward), 3))

Xm, ym = make_moons(n_samples=300, noise=0.05, random_state=0)
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(Xm)
db = DBSCAN(eps=0.2, min_samples=5).fit(Xm).labels_
print("moons ARI: KMeans", round(adjusted_rand_score(ym, km), 3), "| DBSCAN", round(adjusted_rand_score(ym, db), 3),
      "| số cụm DBSCAN", db.max() + 1, "| noise", int((db == -1).sum()))
```

Kết quả và cách đọc:

```
K = 2 inertia 194.5 silhouette 0.701
K = 3 inertia 109.3 silhouette 0.541
K = 4 inertia 52.6 silhouette 0.628
K = 5 inertia 44.7 silhouette 0.557
K = 6 inertia 38.5 silhouette 0.516
ARI không chuẩn hoá 0.681 | có chuẩn hoá 0.917
GMM: K có BIC nhỏ nhất = 4
Ward ARI 0.893
moons ARI: KMeans 0.241 | DBSCAN 1.0 | số cụm DBSCAN 2 | noise 0
```

- Inertia giảm mạnh tới K = 4 rồi chậm hẳn: khuỷu ở K = 4. Silhouette lại cao nhất ở K = 2 (0.701), K = 4 đứng thứ hai: bốn cụm thật nằm thành hai cặp gần nhau, gộp mỗi cặp làm cụm "xa nhau" hơn. BIC của GMM chọn 4. Các chỉ số không phải lúc nào cũng đồng ý; xem nhiều chỉ số cùng lúc.
- Không chuẩn hoá, cột nhân 100 át cột kia và ARI chỉ 0.681.
- Trên hai hình trăng, K-Means cắt ngang (ARI 0.241, như hình ở mục 2.6), DBSCAN tách đúng hoàn toàn.
- `KMeans` có `n_init`, `init="k-means++"` (mặc định), thuộc tính `cluster_centers_`, `labels_`, `inertia_` như bài 2. `GaussianMixture` có `weights_`, `means_`, `covariances_`, `predict_proba`, `bic`, `aic`, `covariance_type` ("full", "diag", "tied", "spherical"). `DBSCAN` có `labels_`, `core_sample_indices_`, không có `predict`. HDBSCAN có sẵn ở `sklearn.cluster.HDBSCAN`.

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

Chú thích cho đáp án 1: câu đúng với inertia **nhỏ nhất** có thể đạt với mỗi K (mục 3.1). Một lần chạy K-Means cụ thể có thể kẹt cực tiểu cục bộ, nên inertia thực tế với K + 1 đôi khi lớn hơn với K.

## Bài tính tay

Điểm 1D: [1, 2, 3, 10, 11, 12]. K = 2, tâm khởi tạo μ₁ = 1, μ₂ = 3.

**B1.** Chạy K-Means tới hội tụ. Ghi lại gán cụm và tâm mỗi vòng. Inertia cuối?

**B2.** DBSCAN với eps = 1.5, min_samples = 2 trên cùng dữ liệu cộng thêm điểm 20. Kết quả?

<details><summary>Đáp án</summary>

**B1.** Vòng 1: gán {1, 2} → μ₁, {3, 10, 11, 12} → μ₂ (2 cách đều 1 và 3, chọn tâm có chỉ số nhỏ). Cập nhật μ₁ = 1.5, μ₂ = 9. Vòng 2: {1, 2, 3} và {10, 11, 12}, μ₁ = 2, μ₂ = 11. Vòng 3: không đổi → hội tụ. Inertia = (1 + 0 + 1)·2 = 4.

**B2.** Cụm 0 = {1, 2, 3}, cụm 1 = {10, 11, 12}, điểm 20 = noise (−1).
</details>

Chú thích: B1, B2 đánh số tâm từ 1 (μ₁, μ₂); trong code đó là cụm 0 và cụm 1. Ở B2, với `min_samples = 2` mọi điểm trong hai nhóm đều là core (mỗi điểm có ít nhất 2 láng giềng tính cả chính nó), khác ví dụ 1 ở mục 4.3.

**B3.** x = [0, 1, 4, 5], nhãn z = [0, 0, 1, 1]. Tính s(i) của từng điểm và Silhouette trung bình.

**B4.** GMM một chiều, K = 2, `w = (0.5, 0.5)`, `μ = (0, 4)`, cả hai phương sai bằng 2. Tính responsibility `r₀` của điểm x = 1 (xác suất thuộc thành phần có trung bình 0).

<details><summary>Đáp án B3–B4</summary>

**B3.** Điểm 0: a = 1, b = (4 + 5)/2 = 4.5, s = 3.5/4.5 = 7/9 ≈ 0.778. Điểm 1: a = 1, b = (3 + 4)/2 = 3.5, s = 2.5/3.5 = 5/7 ≈ 0.714. Hai điểm bên phải đối xứng. Silhouette = (7/9 + 5/7)/2 = 47/63 ≈ 0.746.

**B4.** Trọng số và phương sai bằng nhau nên triệt tiêu: `r₀/r₁ = exp([(1 − 4)² − (1 − 0)²]/(2·2)) = exp(2)`, `r₀ = e²/(1 + e²) ≈ 0.881`.
</details>

## Bài tập lập trình (`exercises.py`)

| Bài | Hàm/Lớp | Ý chính | Đọc mục |
|---|---|---|---|
| 1 | `kmeans_plus_plus_init(X, k, rng)` | tâm đầu `rng.integers`, các tâm sau `rng.choice` với xác suất ∝ D², D tới tâm gần nhất; trả `(K, d)` gồm các hàng của X | 1.2, 2.4 |
| 2 | `KMeans` (Lloyd, n_init, inertia_) | một `rng` nối tiếp cho `n_init` lần, dừng bằng `np.allclose`, cụm rỗng giữ tâm cũ, `labels_`/`inertia_` khớp tâm cuối, `fit` trả về `self` | 1.2, 2.1, 2.2, 2.3, 2.4, 2.5 |
| 3 | `silhouette_score(X, labels)` | khoảng cách Euclid không bình phương, mẫu số `\|G\| − 1`, cụm một phần tử cho s = 0 | 1.2, 3.2, 3.3 |
| 4 | `DBSCAN` | láng giềng `<= eps` tính cả chính nó, duyệt theo thứ tự, BFS chỉ mở rộng từ core, không có `predict`, `fit` trả về `self` | 1.2, 4.1, 4.2, 4.3 |
| 5 | `GaussianMixture` (EM, full covariance, log-sum-exp) | khởi tạo theo docstring, E-step trong log, M-step chia `N_k` cộng `reg·I`, lưu L̄ mỗi vòng, `fit` trả về `self` | 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7 |

Chấm bài: `python run.py 08`. Làm bài 1 trước vì bài 2 dùng lại nó. Bài 3 kiểm được kết quả bài 2.
