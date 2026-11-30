# 04 — Naive Bayes

## 1. Trực giác

Dùng định lý Bayes để tính xác suất mỗi lớp khi biết đặc trưng:

```
P(y = c | x) = P(x | y = c) · P(y = c) / P(x)
```

Giả định **"ngây thơ"**: các đặc trưng độc lập có điều kiện khi biết lớp:

```
P(x | y = c) = Π_j P(x_j | y = c)
```

Dự đoán: `ŷ = argmax_c [ log P(y=c) + Σ_j log P(x_j | y=c) ]` — bỏ qua P(x) vì như nhau cho mọi lớp. **Luôn làm việc trong log-space**: tích của hàng nghìn xác suất nhỏ sẽ underflow về 0.

Naive Bayes là mô hình **sinh** (generative: mô hình hoá P(x, y)), khác logistic regression là mô hình **phân biệt** (discriminative: mô hình hoá trực tiếp P(y|x)).

## 2. Các biến thể

| Biến thể | P(x_j \| y=c) | Dữ liệu |
|---|---|---|
| Gaussian NB | `N(x_j; μ_{cj}, σ²_{cj})` | Số thực liên tục |
| Multinomial NB | `θ_{cj}^{x_j}`, θ = tần suất từ j trong lớp c | Đếm từ (bag-of-words), TF-IDF |
| Bernoulli NB | `θ^{x}(1−θ)^{1−x}` | Đặc trưng nhị phân (từ có/không xuất hiện) |
| Complement NB | biến thể Multinomial | Văn bản mất cân bằng lớp |

**Gaussian NB** — học bằng MLE:
- `prior_c = n_c / n`
- `μ_{cj}` = mean của đặc trưng j trong lớp c, `σ²_{cj}` = variance (+ một lượng nhỏ `var_smoothing` để tránh chia 0).
- `log N(x; μ, σ²) = −½ log(2πσ²) − (x−μ)²/(2σ²)`

**Multinomial NB** — với Laplace (additive) smoothing α:
```
θ_{cj} = (N_{cj} + α) / (N_c + α·d)
```
`N_{cj}` = tổng số lần từ j xuất hiện trong các văn bản lớp c, `N_c = Σ_j N_{cj}`, d = kích thước từ vựng.
`log P(x|c) = Σ_j x_j log θ_{cj}` (bỏ hằng số đa thức).

**Vì sao cần smoothing?** Nếu từ "khuyến mãi" chưa từng xuất hiện trong lớp "không spam" ở tập train, θ = 0 → log = −∞ → một từ duy nhất phủ quyết mọi bằng chứng khác.

## 3. Ưu / nhược

- Ưu: cực nhanh (một lượt qua dữ liệu), cần ít dữ liệu, tốt cho văn bản (lọc spam, phân loại chủ đề), số chiều cao không thành vấn đề, dễ cập nhật online.
- Nhược: giả định độc lập hiếm đúng → xác suất dự đoán thường quá tự tin (calibration kém), dù nhãn dự đoán vẫn tốt. Không học được tương tác giữa đặc trưng.

## 4. scikit-learn

```python
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import make_pipeline
spam = make_pipeline(CountVectorizer(), MultinomialNB(alpha=1.0))
spam.fit(texts, labels)
```

---

## Câu hỏi ôn tập

1. Vì sao gọi là "naive"? Giả định đó sai thì mô hình còn dùng được không?
2. Vì sao cộng log thay vì nhân xác suất?
3. α = 0 trong Multinomial NB gây ra vấn đề gì?
4. Naive Bayes là generative hay discriminative? Hệ quả thực tế?

<details><summary>Đáp án</summary>

1. Vì giả định đặc trưng độc lập có điều kiện theo lớp. Thực tế thường sai (các từ tương quan), nhưng argmax vẫn thường đúng vì chỉ cần lớp đúng có điểm cao nhất, không cần xác suất chính xác.
2. Tránh underflow số thực và biến tích thành tổng (nhanh, ổn định).
3. Từ chưa thấy trong lớp c ở train cho θ = 0 → log P = −∞ → lớp c bị loại hoàn toàn bất kể bằng chứng khác.
4. Generative. Có thể sinh dữ liệu, xử lý thiếu đặc trưng tự nhiên, học tốt với ít dữ liệu; nhưng khi dữ liệu nhiều, mô hình discriminative (logistic) thường chính xác hơn.
</details>

## Bài tính tay

Dữ liệu email (đếm từ "free", "money", "meeting"):

| Email | free | money | meeting | Lớp |
|---|---|---|---|---|
| 1 | 2 | 1 | 0 | spam |
| 2 | 1 | 2 | 0 | spam |
| 3 | 0 | 0 | 2 | ham |
| 4 | 0 | 1 | 1 | ham |

**B1.** Với α = 1, tính θ cho từng lớp.

**B2.** Email mới: free=1, money=0, meeting=1. Phân loại (prior đều 0.5).

<details><summary>Đáp án</summary>

**B1.** Spam: N = [3, 3, 0], tổng 6 → θ = [(3+1)/9, (3+1)/9, (0+1)/9] = [4/9, 4/9, 1/9].
Ham: N = [0, 1, 3], tổng 4 → θ = [1/7, 2/7, 4/7].

**B2.** Spam: log 0.5 + log(4/9) + log(1/9) = −0.693 − 0.811 − 2.197 = −3.701.
Ham: log 0.5 + log(1/7) + log(4/7) = −0.693 − 1.946 − 0.560 = −3.199.
Ham lớn hơn → **ham**.
</details>

## Bài tập lập trình

| Bài | Lớp |
|---|---|
| 1 | `GaussianNB` — fit (prior, mean, var), `predict_log_proba` chưa chuẩn hoá (joint log-likelihood), `predict` |
| 2 | `MultinomialNB` — Laplace smoothing, `predict` |
