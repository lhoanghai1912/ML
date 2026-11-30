# 05 — Decision Tree (CART)

## 1. Trực giác

Chuỗi câu hỏi có/không: "Tuổi ≤ 30?" → "Thu nhập ≤ 15 triệu?" → … → lá chứa dự đoán. Cây chia không gian đặc trưng thành các hình hộp chữ nhật song song với trục.

## 2. Thuật toán (CART, tham lam, đệ quy)

```
build(node_data, depth):
    nếu dừng (thuần nhất / depth = max_depth / số mẫu < min_samples_split):
        trả về lá (lớp đa số, hoặc mean với hồi quy)
    với mọi đặc trưng j, mọi ngưỡng t (trung điểm giữa các giá trị liên tiếp đã sắp xếp):
        chia trái = {x_j ≤ t}, phải = {x_j > t}
        tính độ giảm impurity (information gain)
    chọn (j, t) tốt nhất; đệ quy trái/phải
```

Tìm cây tối ưu toàn cục là NP-khó → CART chọn tham lam từng bước.

## 3. Độ đo impurity

Với tỉ lệ lớp `p_k` trong node:

| Độ đo | Công thức | Ghi chú |
|---|---|---|
| Gini | `1 − Σ p_k²` | Mặc định sklearn, nhanh (không log) |
| Entropy | `−Σ p_k log₂ p_k` | ID3/C4.5; kết quả gần giống Gini |
| MSE (hồi quy) | `mean((y − ȳ)²)` | Cây hồi quy |

Node thuần (một lớp): Gini = 0, Entropy = 0. Nhị phân 50/50: Gini = 0.5, Entropy = 1.

**Information gain** (độ giảm impurity có trọng số):
```
IG = I(cha) − (n_L/n)·I(trái) − (n_R/n)·I(phải)
```

## 4. Chống overfit

Cây sâu không giới hạn học thuộc dữ liệu (mỗi lá một mẫu).

- **Pre-pruning**: `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_leaf_nodes`, `min_impurity_decrease`.
- **Post-pruning**: cost-complexity pruning (`ccp_alpha`) — xây cây đầy đủ rồi cắt các nhánh ít giá trị.

## 5. Ưu / nhược

- Ưu: dễ diễn giải (vẽ được), không cần chuẩn hoá, xử lý được đặc trưng hỗn hợp, nắm bắt tương tác phi tuyến, có feature importance.
- Nhược: variance rất cao (đổi vài mẫu → cây khác hẳn), ranh giới bậc thang, không ngoại suy được. → Giải pháp: ensemble (module 06).

Feature importance của cây = tổng độ giảm impurity (có trọng số số mẫu) mà đặc trưng đó mang lại. Thiên vị đặc trưng có nhiều giá trị khác nhau → cân nhắc permutation importance.

## 6. Độ phức tạp

Huấn luyện O(d · n log n · depth) với sắp xếp; dự đoán O(depth).

## 7. scikit-learn

```python
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=0).fit(X, y)
print(export_text(tree, feature_names=names)); tree.feature_importances_
```

---

## Câu hỏi ôn tập

1. Vì sao cây quyết định không cần chuẩn hoá đặc trưng?
2. Cây có train accuracy 100%, test 75%. Nên chỉnh siêu tham số nào?
3. Vì sao cây hồi quy không ngoại suy được ngoài miền giá trị y của train?
4. So sánh Gini và Entropy.

<details><summary>Đáp án</summary>

1. Phép chia chỉ so sánh `x_j ≤ t` — bất biến với mọi biến đổi đơn điệu của từng đặc trưng.
2. Giảm max_depth, tăng min_samples_leaf / min_samples_split, dùng ccp_alpha, hoặc chuyển sang Random Forest.
3. Mỗi lá dự đoán mean của các y train trong lá → đầu ra luôn nằm trong [min y_train, max y_train].
4. Gần như cho cùng cây trong đa số trường hợp. Gini nhanh hơn (không tính log); Entropy hơi ưu tiên các phép chia cân bằng hơn.
</details>

## Bài tính tay

10 mẫu: 6 lớp A, 4 lớp B. Một phép chia cho: trái 5 mẫu (5 A, 0 B), phải 5 mẫu (1 A, 4 B).

**B1.** Tính Gini của cha, trái, phải và information gain.

**B2.** Tính entropy của cha và information gain theo entropy.

<details><summary>Đáp án</summary>

**B1.** Gini cha = 1 − (0.36 + 0.16) = 0.48. Trái = 0. Phải = 1 − (0.04 + 0.64) = 0.32. IG = 0.48 − 0.5·0 − 0.5·0.32 = 0.32.

**B2.** H cha = −0.6 log₂0.6 − 0.4 log₂0.4 = 0.971. H trái = 0. H phải = −0.2 log₂0.2 − 0.8 log₂0.8 = 0.722. IG = 0.971 − 0.5·0.722 = 0.610.
</details>

## Bài tập lập trình

| Bài | Hàm/Lớp |
|---|---|
| 1 | `gini(y)`, `entropy(y)` |
| 2 | `information_gain(y, y_left, y_right, criterion)` |
| 3 | `best_split(X, y, criterion)` → (feature, threshold, gain) |
| 4 | `DecisionTreeClassifier` (max_depth, min_samples_split), `predict`, `depth()` |
