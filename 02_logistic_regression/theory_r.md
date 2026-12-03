# 02 — Logistic Regression & Metrics phân loại

File này là phần R đi kèm [`theory.md`](theory.md). Mở hai file cạnh nhau, đọc cùng số mục: khái niệm, công thức, ví dụ tính tay và hình nằm ở `theory.md`; ở đây chỉ có cách viết bằng R và những chỗ R khác Python. Bạn không cần biết NumPy; có thể bỏ qua các khối Python.

Mỗi khối R chạy độc lập: chép vào một file `.R` rồi gõ `Rscript ten_file.R`. Phần sau `# Kết quả:` là chữ in ra, đã chạy thật trên R 4.6.2. Chỉ dùng base R (và gói `stats` có sẵn). Riêng khối đọc `data/breast_cancer.csv` ở mục 14 phải chạy khi đang đứng ở thư mục gốc repo.

## Học xong module này bạn làm được gì

- Làm được các việc nêu ở mục cùng tên trong `theory.md`, bằng R: sigmoid ổn định số, binary cross-entropy, logistic regression bằng gradient descent, confusion matrix, precision/recall/F1, ROC-AUC, PR-AUC, chọn ngưỡng theo chi phí.
- Viết một lớp S3 hai bước có thêm một generic của riêng mình (`predict_proba`) và một đối số phụ cho `predict` (`threshold`).
- Tránh các bẫy base R hay gặp ở module này: số tràn không có cảnh báo, `pmax`, `matrix` điền theo cột, `table` bỏ lớp vắng mặt, `0 / 0`, `which`, `outer`.
- Chạy logistic regression có sẵn bằng `glm()` và đọc kết quả (mục 14).

## Cần biết trước

- [`00_foundations/theory_r.md`](../00_foundations/theory_r.md): ma trận, `%*%`, `drop()`, mặt nạ logic (mục 6.3), `pmax` (mục 2.6), `outer` (mục 6.2).
- [`01_linear_regression/theory_r.md`](../01_linear_regression/theory_r.md) mục 5.3: lớp S3 hai bước. Chỉ lấy lại cách viết lớp; riêng việc module 01 gộp bias vào `w[1]` thì **không** dùng ở đây.

## Bảng ký hiệu

Cột "Trong code" của `theory.md` đọc bên R như sau.

| Ký hiệu | Python trong `theory.md` | Viết trong R |
|---|---|---|
| `n`, `d` | `X.shape` | `nrow(X)`, `ncol(X)` |
| `w`, `b` | `self.w`, `self.b` | `object$w`, `object$b` (trong method); `model$w`, `model$b` (bên ngoài) |
| `z = Xw + b` | `X @ w + b` | `drop(X %*% w) + b` |
| `ȳ` | `y.mean()` | `mean(y)` |
| `‖w‖²` | `w @ w` | `sum(w^2)` |
| `p` | `predict_proba(X)` | `predict_proba(model, X)` |
| `ŷ` | `predict(X)` | `predict(model, X)` |
| `1[A]` | mảng True/False | vector `TRUE`/`FALSE`; `as.integer()` đổi thành 1/0 |
| `λ`, `η`, `ε`, `t` | `l2`, `lr`, `eps`, `threshold` | cùng tên |
| nhiều lớp `k = 0, …, K−1` | chỉ số từ 0 | R đếm từ 1: cột thứ k của ma trận là `P[, k + 1]` nếu nhãn bắt đầu từ 0 |

---

## 1. Bài toán phân loại nhị phân

Ví dụ sáu học sinh của `theory.md`. `lm()` (module 01, mục 12) cho thấy đường thẳng OLS vượt ra ngoài đoạn [0, 1]:

```r
x <- c(-3, -2, -1, 1, 2, 3)      # số giờ ôn, lệch khỏi trung bình lớp
y <- c(0, 1, 0, 1, 1, 1)         # 1 = đỗ
print(mean(y))                   # tỉ lệ positive
ols <- lm(y ~ x)
print(round(coef(ols), 4))
print(round(predict(ols, data.frame(x = c(-6, 6))), 3))   # không phải xác suất
# Kết quả:
# [1] 0.6666667
# (Intercept)           x 
#      0.6667      0.1429 
#      1      2 
# -0.190  1.524 
```

## 2. Sigmoid và log-odds

### 2.1. Mô hình logistic regression

R có sẵn hàm sigmoid tên là `plogis(z)` (hàm phân phối của phân phối logistic). **Đề bài 1 cấm dùng nó**; ở đây chỉ mượn để xem số, và sau khi tự viết xong bạn có thể dùng nó để đối chiếu, trừ vùng z cỡ −720: ở đó `plogis` trả 0 còn giá trị đúng cỡ 2e-313.

```r
z <- c(-2, 0, 2)
p <- plogis(z)
print(round(p, 3))
print(p >= 0.5)       # đoán lớp 1 khi p >= 0.5 ...
print(z >= 0)         # ... cũng là khi z >= 0
# Kết quả:
# [1] 0.119 0.500 0.881
# [1] FALSE  TRUE  TRUE
# [1] FALSE  TRUE  TRUE
```

### 2.2. Log-odds và cách đọc hệ số

Hàm ngược của sigmoid (logit) có sẵn tên là `qlogis(p)`. `exp()` và `log()` của R làm theo từng phần tử, `log` là logarit tự nhiên.

```r
p <- 0.8
print(p / (1 - p))            # odds
print(log(p / (1 - p)))       # log-odds
print(qlogis(p))              # cùng số đó
w <- 1.0027
b <- 1.4125
print(round(exp(w), 2))       # ôn thêm 1 giờ nhân odds lên chừng này lần
print(round(plogis(b), 3))    # xác suất đỗ của học sinh x = 0
# Kết quả:
# [1] 4
# [1] 1.386294
# [1] 1.386294
# [1] 2.73
# [1] 0.804
```

### 2.3. Ranh giới quyết định

Với một đặc trưng, ranh giới ở ngưỡng t là điểm `x` thoả `w x + b = qlogis(t)`:

```r
w <- 1.0027
b <- 1.4125
t_values <- c(0.5, 0.9)
print(round((qlogis(t_values) - b) / w, 3))   # đổi ngưỡng chỉ dời điểm ranh giới
# Kết quả:
# [1] -1.409  0.783
```

### 2.4. Tính sigmoid ổn định số (bài 1)

**R không cảnh báo khi tràn số.** NumPy in `RuntimeWarning`; R lặng lẽ cho `Inf`, `0` hoặc `NaN`:

```r
print(exp(709))
print(exp(710))                    # tràn: Inf
print(exp(720) / (1 + exp(720)))   # Inf / Inf
print(1 / (1 + exp(720)))          # đúng 0, nhưng giá trị thật khác 0
print(exp(-720))                   # R vẫn biểu diễn được số nhỏ cỡ này
# Kết quả:
# [1] 8.218407e+307
# [1] Inf
# [1] NaN
# [1] 0
# [1] 2.032231e-313
```

Vì không có cảnh báo để bắt, test bài 1 kiểm thẳng giá trị: `sigmoid(-720)` phải **lớn hơn 0** và **gần `exp(-720)`** với sai số tương đối 1e-6 (ở z âm cỡ này, mẫu số `1 + e^{z}` làm tròn thành đúng 1 nên σ(z) bằng `e^{z}`). Hai cách đúng ở `theory.md` viết sang R như sau.

**Cách một: mặt nạ logic.** Tạo sẵn vector kết quả, rồi tính mỗi công thức chỉ trên những phần tử thuộc nhánh của nó. Ví dụ kỹ thuật này trên một hàm khác (căn bậc hai giữ dấu):

```r
x <- c(4, -9, 16, -25)
pos <- x >= 0
out <- numeric(length(x))        # bốn số 0
out[pos] <- sqrt(x[pos])         # chỉ lấy căn các phần tử không âm
out[!pos] <- -sqrt(-x[!pos])     # nhánh còn lại
print(out)
# Kết quả:
# [1]  2 -3  4 -5
```

`ifelse(dieu_kien, a, b)` thì khác: nó tính `a` và `b` trên **toàn bộ** vector rồi mới chọn (giống `np.where`). Hàm nào có cảnh báo vẫn cảnh báo dù giá trị đó không được chọn:

```r
x <- c(4, -9)
print(tryCatch(ifelse(x >= 0, sqrt(x), 0), warning = conditionMessage))
# Kết quả:
# [1] "NaNs produced"
```

Riêng `exp` tràn số không sinh cảnh báo trong R, và giá trị `Inf`/`NaN` ở nhánh không được chọn bị bỏ đi, nên viết sigmoid bằng `ifelse` hai nhánh vẫn đúng và test chấp nhận.

**Cách hai: tính log không tràn.** `log1p(a)` là `log(1 + a)`, chính xác cả khi `a` rất nhỏ. R không có sẵn `logaddexp`; `log(eᵃ + eᶜ)` viết ổn định thành "số lớn hơn, cộng `log1p` của `exp(−khoảng cách)`":

```r
print(log(1 + 1e-20))    # 1 + 1e-20 bị làm tròn thành 1
print(log1p(1e-20))
a <- c(0, 0, 0)
v <- c(1000, -1000, 2)
print(pmax(a, v) + log1p(exp(-abs(a - v))))   # log(e^a + e^v), không tràn
print(log1p(exp(v)))                          # bọc thẳng exp vào log1p: vẫn tràn
# Kết quả:
# [1] 0
# [1] 1e-20
# [1] 1000.000000    0.000000    2.126928
# [1]      Inf 0.000000 2.126928
```

Dòng cuối là bẫy: `log1p` chỉ giúp khi đối số của nó nhỏ, không cứu được `exp` đã tràn thành `Inf`. Cách (b) ở đề bài 1 cho công thức toán của `log(1 + e^{−z})` ở dạng an toàn; từ công thức đó và khối trên, bạn tự viết code R.

**Làm tròn thành đúng 1.** Như NumPy, `σ(40)` bằng đúng 1 trong số thực máy tính, nên `1 − p` thành 0; đó là lý do bài 2 phải kẹp p:

```r
near_one <- plogis(40)
print(near_one == 1)
print(1 - near_one)
print(log(1 - near_one))
# Kết quả:
# [1] TRUE
# [1] 0
# [1] -Inf
```

## 3. Binary cross-entropy

### 3.1. Dẫn từ MLE

Không có gì riêng cho R; xem `theory.md`. Vì sao lấy log của tích thành tổng: `00_foundations/theory_r.md` mục 5.4.

### 3.2. Trực giác: −log của xác suất gán cho nhãn đúng

Bảng của `theory.md` tính trong một dòng:

```r
prob_correct <- c(0.99, 0.9, 0.5, 0.1, 0.01)
print(round(-log(prob_correct), 4))
# Kết quả:
# [1] 0.0101 0.1054 0.6931 2.3026 4.6052
```

### 3.3. Kẹp xác suất trước khi lấy log (bài 2)

R không có `np.clip`. Kẹp bằng cách ghép `pmax` (so từng phần tử, lấy số lớn hơn) và `pmin` (lấy số nhỏ hơn). Chữ `p` ở đầu nghĩa là "parallel": khác `max`/`min`, vốn gộp tất cả thành **một** số.

```r
print(log(0))
print(0 * log(0))                  # NaN, dù "lẽ ra" bằng 0
x <- c(-5, 0.3, 7)
print(pmin(pmax(x, 0), 1))         # kẹp vào [0, 1]
print(max(x, 0))                   # max chỉ trả một số
# Kết quả:
# [1] -Inf
# [1] NaN
# [1] 0.0 0.3 1.0
# [1] 7
```

Bẫy `dim`: kết quả của `pmax`/`pmin` lấy thuộc tính từ đối số **đầu**, nên đặt dữ liệu lên trước:

```r
P <- matrix(c(0, 0.5, 0.7, 1), nrow = 2)
print(dim(pmax(P, 0.1)))
print(dim(pmax(0.1, P)))
# Kết quả:
# [1] 2 2
# NULL
```

`mean(v)` là trung bình, `sum(v)` là tổng; bài 2 đòi trung bình.

### 3.4. Vì sao không dùng MSE

Hai gradient của mẫu "sai rất tự tin" trong `theory.md`:

```r
p <- plogis(-10)
y <- 1
print(signif(p, 3))
print(signif(p - y, 5))                      # gradient BCE theo z
print(signif(2 * (p - y) * p * (1 - p), 3))  # gradient MSE theo z
# Kết quả:
# [1] 4.54e-05
# [1] -0.99995
# [1] -9.08e-05
```

## 4. Gradient và tính lồi

### 4.1. Đạo hàm của loss một mẫu theo z

Không có gì riêng cho R; xem `theory.md`.

### 4.2. Gom thành vector

Về shape, R khác NumPy một điểm: phép `%*%` và `crossprod` **luôn** trả ma trận, kể cả khi chỉ có một cột. `crossprod(X, v)` là `t(X) %*% v`.

```r
X <- matrix(c(1, 0, 2,
              1, 0, 3), ncol = 2)   # 3 mẫu, 2 đặc trưng (matrix điền theo cột)
w <- c(0.5, -1)
b <- 2
z <- X %*% w + b                    # b là một số, được cộng vào mọi phần tử
print(dim(z))
print(drop(z))                      # drop: ma trận một cột thành vector
v <- c(1, -1, 0.5)                  # một vector bất kỳ dài n
print(crossprod(X, v))              # ma trận d x 1
print(drop(crossprod(X, v)))        # vector dài d
# Kết quả:
# [1] 3 1
# [1] 1.5 2.0 0.0
#      [,1]
# [1,]  2.0
# [2,]  2.5
# [1] 2.0 2.5
```

Nếu quên `drop`, các phép tính sau vẫn chạy nhưng `w` lặng lẽ thành ma trận `d × 1`. Test bài 3 kiểm `is.null(dim(model$w))`.

### 4.3. Tính lồi

Không có gì riêng cho R; xem `theory.md`.

### 4.4. Dữ liệu tách được hoàn toàn

Không có gì riêng cho R; mục 14 nói `glm` phản ứng thế nào khi gặp dữ liệu như vậy.

## 5. Gradient descent có L2

### 5.1. Hàm mục tiêu và gradient

`‖w‖²` là `sum(w^2)`. Bias `b` là biến riêng, không nằm trong `w`, nên không bị tính vào đó.

### 5.2. Quy ước bài 3 (`LogisticRegressionGD`)

Lớp S3 hai bước như module 01, mục 5.3, thêm hai điều:

1. `predict_proba` không có sẵn trong R, nên module khai thêm một generic: `predict_proba <- function(object, ...) UseMethod("predict_proba")`.
2. `predict` nhận thêm đối số `threshold` có giá trị mặc định. Gọi `predict(model, X, threshold = 0.3)`, đối số này đi thẳng tới method.

Ví dụ với một lớp khác bài tập: `BaseRate` luôn đoán xác suất bằng tỉ lệ positive của tập train, và trả nhãn bằng chữ.

```r
fit <- function(object, ...) UseMethod("fit")
predict_proba <- function(object, ...) UseMethod("predict_proba")

BaseRate <- function() structure(list(rate = NULL), class = "BaseRate")

fit.BaseRate <- function(object, X, y, ...) {
  object$rate <- mean(y)
  object                                      # trả bản đã fit
}
predict_proba.BaseRate <- function(object, X, ...) rep(object$rate, nrow(X))
predict.BaseRate <- function(object, X, threshold = 0.5, ...) {
  ifelse(predict_proba(object, X) >= threshold, "dương", "âm")
}

X <- matrix(1:5, ncol = 1)
model <- fit(BaseRate(), X, c(0, 1, 1, 0, 0))   # phải gán kết quả của fit
print(predict_proba(model, X[1:2, , drop = FALSE]))
print(predict(model, X[1:2, , drop = FALSE]))                    # threshold mặc định 0.5
print(predict(model, X[1:2, , drop = FALSE], threshold = 0.4))   # đúng bằng ngưỡng: ">=" tính là đạt
# Kết quả:
# [1] 0.4 0.4
# [1] "âm" "âm"
# [1] "dương" "dương"
```

**Nhãn phải là số.** So sánh trong R cho `TRUE`/`FALSE`. Chúng cộng và so bằng được như 1/0, nên lỗi dễ lọt: `TRUE == 1` là `TRUE`. Đề đòi số, nên đổi rõ ràng:

```r
flags <- c(0.9, 0.2, 0.5) >= 0.5
print(flags)
print(flags == c(1, 0, 1))     # so được với 1/0, nhưng vẫn không phải số
print(is.numeric(flags))
print(as.integer(flags))
# Kết quả:
# [1]  TRUE FALSE  TRUE
# [1] TRUE TRUE TRUE
# [1] FALSE
# [1] 1 0 1
```

**Vòng lặp `n_iters` bước.** Dùng `seq_len(n)`, không dùng `1:n`: khi `n = 0`, `1:n` đếm lùi từ 1 về 0 và chạy hai lần.

```r
n <- 0
print(1:n)
print(seq_len(n))
# Kết quả:
# [1] 1 0
# integer(0)
```

Khác Python:

| Python | R |
|---|---|
| `model.fit(X, y)` sửa `model`, `return self` | `model <- fit(model, X, y)`; dòng cuối của `fit.LogisticRegressionGD` là `object` |
| `self.w = np.zeros(d)`, `self.b = 0.0` | `numeric(ncol(X))` và `0`, cuối hàm gán `object$w`, `object$b` |
| `model.predict_proba(X)` | `predict_proba(model, X)` |
| `(p >= t).astype(int)` | so sánh rồi `as.integer()` |

### 5.3. Ví dụ số trên dữ liệu học sinh

Bảng w, b, J của `theory.md` không phụ thuộc ngôn ngữ. Sau khi làm xong bài 1 và 3, bạn tái hiện được nó bằng các lệnh ở phần "Bài tính tay" cuối file: `n_iters = 1` phải cho đúng hàng "Bước 1".

### 5.4. Learning rate và chuẩn hoá

Cận `η < 2/M` tính bằng `eigen()` (module 00, mục 2.5). Dữ liệu học sinh:

```r
x <- c(-3, -2, -1, 1, 2, 3)
Xt <- unname(cbind(1, x))               # thêm cột 1 chỉ để tính cận
print(crossprod(Xt))
eig_max <- max(eigen(crossprod(Xt), symmetric = TRUE, only.values = TRUE)$values)
M <- eig_max / (4 * nrow(Xt))           # λ = 0
print(round(M, 3))
print(round(2 / M, 3))                  # lr = 0.5 nằm dưới cận
# Kết quả:
#      [,1] [,2]
# [1,]    6    0
# [2,]    0   28
# [1] 1.167
# [1] 1.714
```

Chuẩn hoá phải dùng mean, std của train. Nhớ `sd()` và `scale()` của R chia n − 1, còn `StandardScaler` chia n (module 00, bài 1).

### 5.5. Liên hệ với tham số `C` của scikit-learn

Không có gì riêng cho R; xem `theory.md`. `glm` ở mục 14 không có tham số nào tương đương `C` vì nó không phạt.

## 6. Nhiều lớp: One-vs-Rest và softmax regression

Module này không có bài lập trình nhiều lớp. One-hot và softmax là bài 3, 4 của module 00.

### 6.1. One-vs-Rest

Khi đã có ma trận xác suất `n × K` (mỗi cột một mô hình con), `max.col` chọn cột lớn nhất của từng hàng. Kết quả là số thứ tự cột, đếm từ 1:

```r
P <- matrix(c(0.1, 0.7, 0.2,
              0.8, 0.3, 0.6), nrow = 2, byrow = TRUE)
print(max.col(P, ties.method = "first"))
print(rowSums(P))        # One-vs-Rest: các xác suất không cộng lại bằng 1
# Kết quả:
# [1] 2 1
# [1] 1.0 1.7
```

Ghi rõ `ties.method = "first"`: mặc định của `max.col` chọn **ngẫu nhiên** khi hoà.

### 6.2. Softmax regression

Shape đọc như `theory.md`: `Z <- Xt %*% W` là `n × K`, `softmax` làm theo từng hàng (module 00, mục 5.5).

### 6.3. Gradient của softmax cross-entropy

Ví dụ số một mẫu. Với số nhỏ thế này công thức thẳng đủ dùng; bản ổn định số là bài của module 00.

```r
z <- c(0, 1, 3)
P <- exp(z) / sum(exp(z))
Y <- c(1, 0, 0)                  # nhãn đúng là lớp đầu tiên (Python gọi là lớp 0, R là vị trí 1)
print(round(P, 4))
print(round(-log(P[1]), 4))
print(round(P - Y, 4))
print(round(sum(P - Y), 12))
# Kết quả:
# [1] 0.0420 0.1142 0.8438
# [1] 3.1698
# [1] -0.9580  0.1142  0.8438
# [1] 0
```

Với cả ma trận, gradient là `crossprod(Xt, P - Y) / n`, shape `(d+1, K)`.

## 7. Confusion matrix, precision, recall, F1

### 7.1. Confusion matrix (bài 4)

Đếm số vị trí thoả đồng thời hai điều kiện bằng `&` rồi `sum` (`TRUE` tính là 1). Dùng `&` (từng phần tử), không dùng `&&` (chỉ cho một giá trị).

```r
rain <- c(TRUE, TRUE, FALSE, FALSE)
cold <- c(TRUE, FALSE, TRUE, FALSE)
print(rain & cold)
print(sum(rain & !cold))     # số ngày mưa mà không lạnh
# Kết quả:
# [1]  TRUE FALSE FALSE FALSE
# [1] 1
```

Hai bẫy khi dựng ma trận kết quả. Một: `matrix()` mặc định điền **theo cột**:

```r
print(matrix(c(1, 2, 3, 4), nrow = 2))
print(matrix(c(1, 2, 3, 4), nrow = 2, byrow = TRUE))
# Kết quả:
#      [,1] [,2]
# [1,]    1    3
# [2,]    2    4
#      [,1] [,2]
# [1,]    1    2
# [2,]    3    4
```

Hai: `table()` chỉ đếm những giá trị **có mặt**, nên lớp vắng mặt biến mất khỏi bảng. `factor(..., levels = )` khai trước danh sách giá trị có thể có:

```r
pred <- c(1, 1, 1)
print(table(pred))                             # không có ô cho 0
print(table(factor(pred, levels = c(0, 1))))   # ô 0 vẫn có, đếm được 0
# Kết quả:
# pred
# 1 
# 3 
#
# 0 1 
# 0 3 
```

### 7.2. Precision, recall, F1, TPR, FPR (bài 5)

Lấy ô, tổng hàng, tổng cột của một ma trận. Ma trận dưới là kết quả của ví dụ bệnh nhân ở ngưỡng 0.5:

```r
cm <- matrix(c(4, 2,
               0, 4), nrow = 2, byrow = TRUE)
print(cm[1, 2])                  # hàng 1, cột 2
print(rowSums(cm))               # số mẫu thật âm, thật dương
print(colSums(cm))               # số mẫu bị đoán âm, đoán dương
print(sum(diag(cm)) / sum(cm))   # accuracy
# Kết quả:
# [1] 2
# [1] 6 4
# [1] 4 6
# [1] 0.8
```

Bài 5 trả **list có tên** `list(precision = , recall = , f1 = )` thay cho bộ ba của Python; người gọi lấy ra bằng `out$recall`.

### 7.3. Khi mẫu số bằng 0

R không báo lỗi và không cảnh báo khi chia cho 0. `NaN` sau đó làm `if` dừng:

```r
print(0 / 0)
print(3 / 0)
print(tryCatch(if (0 / 0 > 0) "có" else "không", error = conditionMessage))
# Kết quả:
# [1] NaN
# [1] Inf
# [1] "missing value where TRUE/FALSE needed"
```

Vì vậy kiểm mẫu số **trước** khi chia. `if (...) a else b` trong R là một biểu thức, gán thẳng kết quả vào biến được.

### 7.4. Ngưỡng tạo ra đánh đổi

Một ngưỡng là một mặt nạ logic trên vector điểm. Dùng mặt nạ đó chọn nhãn thật của nhóm bị đoán dương:

```r
s <- c(0.95, 0.85, 0.80, 0.70, 0.60, 0.55, 0.45, 0.30, 0.20, 0.10)
y <- c(1, 1, 0, 1, 0, 1, 0, 0, 0, 0)
flagged <- s >= 0.5
print(sum(flagged))     # số người bị đoán dương
print(y[flagged])       # nhãn thật của họ
# Kết quả:
# [1] 6
# [1] 1 1 0 1 0 1
```

## 8. ROC và ROC-AUC

### 8.1. Đường ROC

Không có gì riêng cho R; xem `theory.md`.

### 8.2. ROC-AUC và công thức cặp (bài 6)

So mọi cặp của hai vector: `outer(u, v, ">")`. **Đối số đầu xếp theo hàng**, đối số sau theo cột:

```r
u <- c(10, 20, 30)
v <- c(15, 25)
print(outer(u, v, ">"))          # ô [i, j] là u[i] > v[j]
print(dim(outer(v, u, ">")))     # đổi thứ tự đối số thì đổi hàng với cột
# Kết quả:
#       [,1]  [,2]
# [1,] FALSE FALSE
# [2,]  TRUE FALSE
# [3,]  TRUE  TRUE
# [1] 2 3
```

`sum()` của ma trận logic đếm số ô `TRUE`, `mean()` cho tỉ lệ. `outer` tốn bộ nhớ bằng tích hai độ dài, đủ cho bài tập.

### 8.3. Công thức thứ hạng (Mann–Whitney)

`rank()` của R mặc định cho điểm bằng nhau **hạng trung bình**, đúng loại công thức này cần:

```r
s <- c(0.3, 0.5, 0.5, 0.8, 0.9)
print(rank(s))
print(rank(s, ties.method = "first"))   # kiểu này KHÔNG dùng cho AUC
# Kết quả:
# [1] 1.0 2.5 2.5 4.0 5.0
# [1] 1 2 3 4 5
```

Nếu tự nhân `n₊ · n₋` với dữ liệu lớn: `length()` trả số nguyên, tích hai số nguyên vượt khoảng 2.1 tỉ thành `NA`; đổi một thừa số bằng `as.numeric()`.

## 9. Đường Precision–Recall và PR-AUC

### 9.1. Đường PR và mốc so sánh

Mốc của mô hình ngẫu nhiên là tỉ lệ positive, tức `mean(y)`.

### 9.2. Average precision (bài 7)

Các công cụ sắp xếp và lấy hiệu liên tiếp:

```r
s <- c(0.4, 0.9, 0.4, 0.7)
print(sort(s, decreasing = TRUE))
print(sort(unique(s), decreasing = TRUE))   # giá trị phân biệt, cao xuống thấp
print(order(s, decreasing = TRUE))          # order trả VỊ TRÍ, không phải giá trị
v <- c(0.25, 0.5, 0.5, 1)
print(diff(v))                              # ngắn hơn v một phần tử
print(diff(c(0, v)))                        # thêm 0 ở đầu: cùng độ dài với v
print(cumsum(c(1, 0, 1, 1)))                # tổng dồn
# Kết quả:
# [1] 0.9 0.7 0.4 0.4
# [1] 0.9 0.7 0.4
# [1] 2 4 1 3
# [1] 0.25 0.00 0.50
# [1] 0.25 0.25 0.00 0.50
# [1] 1 1 2 3
```

Một khác biệt với NumPy: `which()` **chỉ nhận vector logic**. `np.flatnonzero` nhận cả số; bên R phải viết điều kiện ra:

```r
d <- c(0, -2, 0, -1)
print(which(d != 0))                          # vị trí các phần tử khác 0
print(tryCatch(which(d), error = conditionMessage))
# Kết quả:
# [1] 2 4
# [1] "argument to 'which' is not logical"
```

### 9.3. Vì sao điểm bằng nhau phải đi chung một ngưỡng

`order()` giữ nguyên thứ tự ban đầu của các phần tử bằng nhau. Vì vậy một cách làm "đi từng mẫu sau khi sắp xếp" cho kết quả đổi theo thứ tự hàng trong dữ liệu, đúng lỗi mà `theory.md` mô tả; test bài 7 bắt lỗi này.

## 10. Chọn ngưỡng theo chi phí

### 10.1. Thử mọi ứng viên (bài 8)

Ngưỡng "toàn âm" có thể là `Inf` hoặc `max(scores) + 1`. `which.min` trả vị trí đầu tiên của số nhỏ nhất:

```r
s <- c(0.9, 0.8, 0.1)
print(s >= Inf)
print(s >= max(s) + 1)
v <- c(7, 3, 5, 3)
print(which.min(v))
print(v[which.min(v)])
# Kết quả:
# [1] FALSE FALSE FALSE
# [1] FALSE FALSE FALSE
# [1] 2
# [1] 3
```

**Bẫy nếu bạn muốn bỏ vòng lặp bằng `outer`.** Như mục 8.2, đối số đầu xếp theo hàng. Khi kết hợp ma trận với một vector, R lặp vector **dọc theo từng cột** (phần tử thứ i đi với hàng i), không theo chiều ngang như broadcasting của NumPy. Nếu vector dài bằng số cột, R vẫn tính mà không cảnh báo, và kết quả sai:

```r
M <- matrix(TRUE, nrow = 2, ncol = 3)    # 2 hàng, 3 cột
keep <- c(TRUE, FALSE, TRUE)             # ý định: mỗi cột một giá trị
print(M & keep)                          # SAI: keep chạy dọc theo cột
print(t(t(M) & keep))                    # chuyển vị, ghép, chuyển vị lại
# Kết quả:
#       [,1] [,2]  [,3]
# [1,]  TRUE TRUE FALSE
# [2,] FALSE TRUE  TRUE
#      [,1]  [,2] [,3]
# [1,] TRUE FALSE TRUE
# [2,] TRUE FALSE TRUE
```

Một vòng lặp qua các ứng viên tránh được toàn bộ chuyện này.

Bài 8 trả `list(threshold = , total_cost = )`.

### 10.2. Ngưỡng lý thuyết t* và điều kiện của nó

Chỉ là một phép chia: FN đắt gấp 5 lần FP thì `t* = 1 / (1 + 5)`. Điều kiện áp dụng xem `theory.md`.

## 11. Dữ liệu mất cân bằng và chọn metric

Dữ liệu 99% âm: accuracy của "luôn đoán 0", và trọng số lớp `n / (K · n_k)`:

```r
y <- c(rep(0, 99), 1)
print(mean(y == 0))                      # accuracy khi luôn đoán 0
n_k <- as.vector(table(y))               # số mẫu mỗi lớp: 0 rồi 1
print(round(length(y) / (2 * n_k), 3))
# Kết quả:
# [1] 0.99
# [1]  0.505 50.000
```

Chia dữ liệu theo tầng (stratify) là bài `stratified_split` của module 00b.

## 12. Ưu, nhược, khi nào dùng

Không có gì riêng cho R; xem `theory.md`.

## 13. Lỗi hay gặp

Các lỗi ở bảng cùng tên trong `theory.md` vẫn đúng, đọc theo R (thay `np.where` bằng "công thức chỉ an toàn một phía", thay `return self` bằng "dòng cuối là `object`"). Thêm các lỗi riêng của R:

| Lỗi | Chuyện gì xảy ra | Cách tránh |
|---|---|---|
| Tin rằng "không có cảnh báo" nghĩa là không tràn số | `exp` lớn cho `Inf`, rồi `0` hoặc `NaN` lặng lẽ | kiểm giá trị ở hai đầu (mục 2.4) |
| `fit(model, X, y)` không gán lại | `model` vẫn chưa fit | `model <- fit(model, X, y)` (mục 5.2) |
| Quên dòng `object` ở cuối `fit` | `fit` trả giá trị của dòng cuối, không phải mô hình | dòng cuối của method là `object` |
| Để `w`, `p` thành ma trận một cột | shape sai so với đề | `drop(...)` (mục 4.2) |
| `predict` trả `TRUE`/`FALSE` | nhãn không phải số | `as.integer(...)` (mục 5.2) |
| `for (k in 1:n)` khi `n` có thể bằng 0 | chạy hai lần | `seq_len(n)` |
| `max(p, eps)` thay `pmax(p, eps)` | cả vector thành một số | `pmax`, `pmin`, dữ liệu đứng đầu (mục 3.3) |
| `matrix(c(...), nrow = 2)` quên `byrow = TRUE` | hàng và cột đổi chỗ | thêm `byrow = TRUE` (mục 7.1) |
| `table()` khi một lớp vắng mặt | bảng thiếu hàng hoặc cột | khai `levels`, hoặc đếm bằng `sum` (mục 7.1) |
| Chia mà không kiểm mẫu số | `NaN` không có cảnh báo | `if` trước khi chia (mục 7.3) |
| `which(x)` với `x` là số | lỗi "argument to 'which' is not logical" | `which(x != 0)` (mục 9.2) |
| Kết hợp ma trận `outer` với vector theo nhầm chiều | R lặp vector dọc theo cột, sai lặng lẽ | kiểm xem đối số nào là hàng (mục 8.2, 10.1) |
| `predict(glm_model, newdata)` không có `type = "response"` | nhận z (log-odds), không phải xác suất | `type = "response"` (mục 14) |

## 14. scikit-learn

R không có scikit-learn; logistic regression có sẵn trong gói `stats` dưới tên `glm()` với `family = binomial`. `glm` **không có phạt L2**, nó tìm đúng nghiệm MLE (λ = 0). Trên dữ liệu học sinh, nó cho các số của mục 2.2 và 5.3:

```r
x <- c(-3, -2, -1, 1, 2, 3)
y <- c(0, 1, 0, 1, 1, 1)
model <- glm(y ~ x, family = binomial)
print(round(coef(model), 4))                    # (Intercept) là b, x là w
new <- data.frame(x = c(0, 2))
print(round(predict(model, newdata = new), 4))                      # mặc định: z (log-odds)
print(round(predict(model, newdata = new, type = "response"), 4))   # xác suất
# Kết quả:
# (Intercept)           x 
#      1.4125      1.0027 
#      1      2 
# 1.4125 3.4179 
#      1      2 
# 0.8042 0.9683 
```

Trên breast cancer: đổi nhãn để 1 = ác tính, chia train/test, fit trên **năm** đặc trưng, đọc hệ số theo odds.

```r
d <- read.csv("data/breast_cancer.csv")   # đứng ở thư mục gốc repo
d$target <- 1 - d$target                  # 1 = ác tính, lớp cần phát hiện
features <- c("mean_radius", "mean_texture", "mean_smoothness", "mean_compactness", "mean_symmetry")

set.seed(0)
idx <- sample(nrow(d))
train <- d[idx[1:427], ]
test <- d[idx[428:nrow(d)], ]

# reformulate(features, "target") dựng công thức target ~ mean_radius + mean_texture + ...
model <- glm(reformulate(features, response = "target"), data = train, family = binomial)
print(model$converged)
print(round(coef(model), 3))
print(round(exp(coef(model)[["mean_texture"]]), 3))   # texture thêm 1 đơn vị: odds ác tính nhân chừng này

p_test <- predict(model, newdata = test, type = "response")
pred <- as.integer(p_test >= 0.5)
print(table(test$target, pred, dnn = c("thật", "đoán")))   # hàng: nhãn thật, cột: dự đoán
print(round(mean(pred == test$target), 3))      # accuracy trên test
# Kết quả:
# [1] TRUE
#      (Intercept)      mean_radius     mean_texture  mean_smoothness 
#          -40.262            1.212            0.380          103.215 
# mean_compactness    mean_symmetry 
#            5.254           23.514 
# [1] 1.462
#     đoán
# thật  0  1
#    0 86  2
#    1  7 47
# [1] 0.937
```

Đọc kết quả: `converged` là `TRUE`, các hệ số hữu hạn; ở hàng `1` (thật là ác tính), cột `0` là số ca ác tính bị bỏ sót. Hệ số của các cột chưa chuẩn hoá phụ thuộc đơn vị đo, đừng so độ lớn của chúng với nhau (mục 2.2).

**Vì sao chỉ năm cột.** Đưa cả 30 đặc trưng vào `glm` (`target ~ .`), R phát hai cảnh báo: `glm.fit: algorithm did not converge` và `glm.fit: fitted probabilities numerically 0 or 1 occurred`, và `model$converged` là `FALSE`. Dữ liệu gần như tách được hoàn toàn trong không gian 30 chiều (mục 4.4): không có phạt thì hệ số phình mãi, không có điểm dừng. Đó chính là lý do cần L2. Gặp hai cảnh báo này thì đừng tin hệ số và xác suất của mô hình đó.

Muốn logistic regression có L2 trong R, gói thường dùng là `glmnet` (`glmnet(X, y, family = "binomial", alpha = 0, lambda = ...)`; thang đo `lambda` có thể khác `l2` của bài 3). Không bắt cài, lệnh này không chạy trong bộ chấm. Trong bộ bài, bản có L2 là chính `LogisticRegressionGD` bạn viết.

Sau khi làm xong bài 6–8, thử các hàm của mình trên `p_test` (khối dưới cần bài làm, nên không chạy tự động):

```
source("02_logistic_regression/exercises.R")
confusion_matrix(test$target, pred)
precision_recall_f1(test$target, pred)
roc_auc(test$target, p_test); pr_auc(test$target, p_test)
best_threshold_by_cost(test$target, p_test, cost_fn = 10, cost_fp = 1)
```

Dòng cuối chỉ để thử hàm. Khi làm thật, chọn ngưỡng trên một tập validation riêng, rồi mới đo trên test một lần (`theory.md` mục 10.2 và 14).

---

## Câu hỏi ôn tập

Câu hỏi và đáp án ở `theory.md`; chúng không phụ thuộc ngôn ngữ.

## Bài tính tay

Làm trên giấy trước (đề và đáp án ở `theory.md`), rồi kiểm trong console R, đứng ở gốc repo, sau khi `source("02_logistic_regression/exercises.R")`:

| Bài tính tay | Lệnh kiểm | Cần hàm của bài |
|---|---|---|
| B1 | `sigmoid(sum(c(2, -1) * c(1, 3)) + 0.5)` | 1 |
| B2 | `confusion_matrix(c(1,0,1,1,0,0,1,0), c(1,0,0,1,1,0,1,0))` và `precision_recall_f1` với cùng hai vector | 4, 5 |
| B3 | `roc_auc(c(0, 0, 1, 1), c(0.1, 0.4, 0.35, 0.8))` | 6 |
| B4 | `roc_auc(c(1,0,1,1,0), c(0.9,0.7,0.7,0.4,0.2))` và `pr_auc` với cùng hai vector | 6, 7 |

Ví dụ học sinh (mục 5.3) và bệnh nhân (mục 10.1):

```
X <- matrix(c(-3, -2, -1, 1, 2, 3), ncol = 1); y <- c(0, 1, 0, 1, 1, 1)
m <- fit(LogisticRegressionGD(lr = 0.5, n_iters = 1), X, y); c(m$w, m$b)              # 0.3333 0.0833
m <- fit(LogisticRegressionGD(lr = 0.5, n_iters = 200, l2 = 0.1), X, y); c(m$w, m$b)  # 0.7654 1.1284

s <- c(0.95, 0.85, 0.80, 0.70, 0.60, 0.55, 0.45, 0.30, 0.20, 0.10)
y <- c(1, 1, 0, 1, 0, 1, 0, 0, 0, 0)
best_threshold_by_cost(y, s, cost_fn = 5, cost_fp = 1)     # ngưỡng 0.55, chi phí 2
```

## Bài tập lập trình (`exercises.R`)

| Bài | Hàm | Kỹ năng R | Đọc mục |
|---|---|---|---|
| 1 | `sigmoid(z)` | mặt nạ logic hoặc `pmax` + `log1p` | 2.1, 2.4 |
| 2 | `binary_cross_entropy(y, p, eps)` | `pmin`, `pmax`, `log`, `mean` | 3.1, 3.2, 3.3 |
| 3 | `LogisticRegressionGD`: `fit`, `predict_proba`, `predict` | lớp S3 hai bước, `crossprod`, `drop`, `seq_len`, `as.integer` | 4.1, 4.2, 5.1, 5.2 |
| 4 | `confusion_matrix(y_true, y_pred)` | `&`, `sum`, `matrix(byrow = TRUE)` | 7.1 |
| 5 | `precision_recall_f1(y_true, y_pred)` | chỉ số ma trận, `if`/`else`, named list | 7.2, 7.3 |
| 6 | `roc_auc(y_true, scores)` | mặt nạ, `outer` hoặc vòng lặp, `rank` | 8.2, 8.3 |
| 7 | `pr_auc(y_true, scores)` | `sort`, `unique`, `diff`, vòng lặp hoặc `vapply`/`cumsum` | 7.4, 9.2, 9.3 |
| 8 | `best_threshold_by_cost(y_true, scores, cost_fn, cost_fp)` | vòng lặp, `which.min`, `Inf`, named list | 10.1 |

Chú thích trên mỗi hàm trong `exercises.R` nói đủ đầu vào, kiểu trả về và gợi ý. Thứ tự, tên hàm giống bản Python. Bài 3 dùng bài 1; bài 5 có thể dùng bài 4.

**Khác với đề Python** (chú thích đề trong `exercises.py` và bảng ở `theory.md`):

| Chỗ | Python | R |
|---|---|---|
| Bài 1 kiểm tràn số | test biến mọi cảnh báo thành lỗi | R không cảnh báo khi `exp` tràn, nên test đòi thêm `sigmoid(-720) > 0`, `sigmoid(-720)` gần `exp(-720)` theo sai số tương đối 1e-6 (test Python không kiểm giá trị tại −720) và `sigmoid(±2)` đúng. **Lỏng hơn ở một chỗ**: cách tính cả hai nhánh bằng `ifelse` được chấp nhận (nó cho kết quả đúng) |
| Bài 2 trả về | `float` | một số; test thêm ca `eps = 0.1` và giá trị mặc định `1e-12` |
| Bài 3 lớp | `LogisticRegressionGD(...).fit(X, y)` sửa tại chỗ | S3 hai bước: `model <- fit(LogisticRegressionGD(...), X, y)`; `predict_proba(model, X)`, `predict(model, X, threshold = )` |
| Bài 3 kiểu | `w` mảng `(d,)`, `b` float | `w` vector thường, `b` một số, `predict` trả số 0/1 (không phải `TRUE`/`FALSE`) |
| Test bài 3 thêm | | `fit` không sửa model gốc; ngưỡng 0.05 và 0.95; xác suất đúng bằng ngưỡng thì đoán 1; X một hàng; một đặc trưng |
| Bài 4 trả về | `np.array` kiểu int | ma trận số 2 x 2 |
| Test bài 4, 5 thêm | | ca bốn ô khác nhau (precision khác recall), ca vắng lớp, ca không có positive thật |
| Bài 5 trả về | `(precision, recall, f1)` | `list(precision = , recall = , f1 = )` |
| Bài 8 trả về | `(threshold, total_cost)` | `list(threshold = , total_cost = )` |
| Test bài 6, 7 thêm | | các ví dụ tính tay của `theory.md`; ca positive nằm ở điểm thấp nhất |
| Tham chiếu sklearn | gọi sklearn trong test | tính sẵn ở `data/ref/02_*.csv` (tạo bằng `data/ref/make_02.py`) trên đúng split và dữ liệu của bản Python |
| Dữ liệu ngẫu nhiên của các test L2 và bài 8 | `np.random.default_rng` | `set.seed` của R: cùng cách sinh, số khác |

**Cách chấm** (gõ trong Terminal, đứng ở thư mục gốc repo):

```bash
Rscript run.R 02              # chấm exercises.R của bạn
Rscript run.R 02 -v           # in thêm traceback khi FAIL
Rscript run.R 02 --solution   # chạy test trên bài giải mẫu solutions.R
```

`PASS` là qua mọi kiểm tra của test; `FAIL` kèm lý do; `TODO` là hàm còn nguyên dòng `stop(errorCondition("TODO", ...))`. Thử tay từng hàm: `source("02_logistic_regression/exercises.R")` trong console R. Chỉ mở `solutions.R` sau khi đã tự thử ít nhất 30 phút hoặc test đã PASS.
