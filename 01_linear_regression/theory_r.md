# 01 — Linear Regression, Polynomial, Ridge, Lasso

File này là phần R đi kèm [`theory.md`](theory.md). Mở hai file cạnh nhau, đọc cùng số mục: khái niệm, công thức, ví dụ tính tay và hình nằm ở `theory.md`; ở đây chỉ có cách viết bằng R và những chỗ R khác Python. Bạn không cần biết NumPy; có thể bỏ qua các khối Python.

Mỗi khối R chạy độc lập: chép vào một file `.R` rồi gõ `Rscript ten_file.R`. Phần sau `# Kết quả:` là chữ in ra, đã chạy thật trên R 4.6.2. Chỉ dùng base R (và gói `stats` có sẵn).

## Học xong module này bạn làm được gì

- Làm được các việc nêu ở mục cùng tên trong `theory.md`, bằng R: normal equation, gradient descent, đặc trưng đa thức, Ridge, R², validation curve.
- Viết và dùng một lớp S3 theo kiểu hai bước của bộ bài: `model <- fit(model, X, y)`, rồi `predict(model, X_new)` (mục 5.3). Các module sau đều theo mẫu này.
- Giải hệ tuyến tính bằng `solve(A, b)`, `qr.solve`, và hiểu `svd()` đủ để tự viết giả nghịch đảo (mục 4.2, 8.2).
- Chạy hồi quy tuyến tính bằng hàm có sẵn `lm()` của R và đọc kết quả (mục 12).

## Cần biết trước

- [`00_foundations/theory_r.md`](../00_foundations/theory_r.md): ma trận, `%*%`, `t()`, `drop()`, `drop = FALSE`, `set.seed` và `sample`.
- [`000_basics/theory.md`](../000_basics/theory.md) mục 11 (class và S3, đọc hiểu): đối tượng là list có class, hàm generic gọi `UseMethod`.

## Bảng ký hiệu

Cột "Trong code" của `theory.md` đọc bên R như sau. Nhắc lại: "vector" trong R không có `dim` (`is.null(dim(w))` là `TRUE`); "ma trận" có `dim`.

| Ký hiệu | Python trong `theory.md` | Viết trong R |
|---|---|---|
| `n`, `d` | `X.shape[0]`, `X.shape[1]` | `nrow(X)`, `ncol(X)` |
| `X̃` | `add_bias(X)` | `add_bias(X)` (bài 1), ma trận `n x (d+1)` |
| `w`, bias, trọng số | `w[0]`, `w[1:]` | `w[1]`, `w[-1]` (R đếm từ 1; `w[-1]` là "bỏ phần tử đầu") |
| `ŷ = X̃w` | `Xb @ w` | `drop(Xb %*% w)` (vector) |
| `X̃ᵀX̃`, `X̃ᵀy` | `Xb.T @ Xb`, `Xb.T @ y` | `crossprod(Xb)`, `crossprod(Xb, y)` |
| `I` (cỡ k) | `np.eye(k)` | `diag(k)`, với k là một số nguyên |
| `x̄`, `ȳ` | `x.mean()` | `mean(x)` |
| `η`, `α`, `p` | `lr`, `alpha`, `degree` | `lr`, `alpha`, `degree` |

---

## 1. Bài toán hồi quy và mô hình tuyến tính

Ví dụ 4 căn nhà của `theory.md`, viết bằng R:

```r
x <- c(1, 2, 3, 4)   # diện tích, chục m²
y <- c(2, 3, 5, 6)   # giá, tỷ đồng
b <- 0.5
w <- 1.4
y_hat <- b + w * x   # phép nhân và cộng làm theo từng phần tử
print(y_hat)
# Kết quả:
# [1] 1.9 3.3 4.7 6.1
```

### 1.1. Mẹo gộp bias vào w (bài 1)

`cbind(a, B)` ghép theo chiều ngang, `a` đứng bên trái. Nếu `a` là một số, R tự lặp nó cho đủ số hàng của `B`, nên không cần tạo trước cột toàn 1:

```r
X <- matrix(c(2, 3,
              4, 5,
              6, 7), nrow = 3, byrow = TRUE)
print(cbind(0, X))           # cột 0 đứng trái, đủ 3 hàng
print(dim(cbind(0, X)))
X1 <- X[2, , drop = FALSE]   # một hàng, vẫn là ma trận 1 x 2
print(dim(cbind(0, X1)))
print(dim(cbind(0, X[2, ]))) # bỏ drop = FALSE: X[2, ] là vector, cbind xếp nó thành CỘT
# Kết quả:
#      [,1] [,2] [,3]
# [1,]    0    2    3
# [2,]    0    4    5
# [3,]    0    6    7
# [1] 3 3
# [1] 1 3
# [1] 2 2
```

Dòng cuối là bẫy: `X[2, ]` mất `dim` nên `cbind` coi nó là một cột, kết quả `2 x 2` thay vì `1 x 3`. Test bài 1 có ca X một hàng.

Khác NumPy: `np.hstack` một mảng 1 chiều với ma trận báo lỗi; `cbind` của R chấp nhận và tự lặp, nên ít lỗi hơn nhưng cũng ít báo lỗi hơn khi bạn ghép nhầm.

## 2. Hàm mất mát: vì sao là tổng bình phương

MSE trong R là `mean((y - y_hat)^2)`. Tổng bình phương của một vector `e` có ba cách viết cho cùng kết quả:

```r
y <- c(2, 3, 5, 6)
y_hat <- c(1.9, 3.3, 4.7, 6.1)
e <- y - y_hat
print(mean(e^2))             # MSE
print(sum(e^2))              # tổng bình phương
print(drop(crossprod(e)))    # eᵀe, crossprod(e) là t(e) %*% e (ma trận 1 x 1)
# Kết quả:
# [1] 0.05
# [1] 0.2
# [1] 0.2
```

Bẫy shape của NumPy ở `theory.md` mục 5.4 (y shape `(n, 1)` trừ `ŷ` shape `(n,)` ra ma trận `(n, n)`) **không** xảy ra trong R: vector trừ ma trận một cột cho ma trận một cột cùng số hàng. Nhưng kết quả vẫn là ma trận, nên cuối hàm cần `drop()` nếu đề đòi vector:

```r
Xb <- cbind(1, c(1, 2, 3, 4))
w <- c(0.5, 1.4)
y <- c(2, 3, 5, 6)
r <- Xb %*% w - y           # Xb %*% w là ma trận 4 x 1
print(dim(r))
print(dim(drop(r)))         # drop bỏ chiều có độ dài 1 → vector
print(mean(r^2))            # mean và sum vẫn chạy trên ma trận
# Kết quả:
# [1] 4 1
# NULL
# [1] 0.05
```

## 3. OLS một biến: dẫn công thức từng bước

Công thức `w = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)²`, `b = ȳ − w x̄` viết thẳng bằng phép tính trên vector:

```r
x <- c(1, 2, 3, 4)
y <- c(2, 3, 5, 6)
Sxy <- sum((x - mean(x)) * (y - mean(y)))
Sxx <- sum((x - mean(x))^2)
w <- Sxy / Sxx
b <- mean(y) - w * mean(x)
cat("Sxy =", Sxy, " Sxx =", Sxx, " w =", w, " b =", b, "\n")
# Kết quả:
# Sxy = 7  Sxx = 5  w = 1.4  b = 0.5 
```

## 4. OLS nhiều biến: gradient dạng ma trận và normal equation

`X̃ᵀX̃` và `X̃ᵀy` viết bằng `crossprod`: `crossprod(A)` là `t(A) %*% A`, `crossprod(A, B)` là `t(A) %*% B`. Hai cách cho cùng số, `crossprod` gọn và nhanh hơn một chút:

```r
Xb <- cbind(1, c(1, 2, 3))
y <- c(2, 4, 5)
print(crossprod(Xb))
print(t(Xb) %*% Xb)
print(crossprod(Xb, y))
# Kết quả:
#      [,1] [,2]
# [1,]    3    6
# [2,]    6   14
#      [,1] [,2]
# [1,]    3    6
# [2,]    6   14
#      [,1]
# [1,]   11
# [2,]   25
```

Đây đúng là `X̃ᵀX̃ = [[3, 6], [6, 14]]` và `X̃ᵀy = [11, 25]` của bài tính tay B3.

### 4.1. Giải trong code: `lstsq` hoặc `solve`, không dùng `inv` (bài 2)

| Cách trong R | Ứng với Python | Nhận xét |
|---|---|---|
| `solve(A) %*% b` | `np.linalg.inv(A) @ b` | `solve(A)` một đối số trả ma trận nghịch đảo. Không dùng, lý do như `theory.md`. |
| `solve(A, b)` | `np.linalg.solve(A, b)` | Giải thẳng hệ `A w = b`. Báo lỗi khi A suy biến. |
| `qr.solve(Xb, y)` | gần với `np.linalg.lstsq(Xb, y)` | Giải bài bình phương tối thiểu bằng phân rã QR trên chính `Xb`, không lập `X̃ᵀX̃`. Khác `lstsq`: báo lỗi khi cột phụ thuộc. |
| `lm.fit(Xb, y)$coefficients` | | Cũng dùng QR; cột phụ thuộc thì hệ số đó là `NA` (mục 4.2). |

Kiểm bài tính tay B3 bằng `solve`:

```r
Xb <- cbind(1, c(1, 2, 3))
y <- c(2, 4, 5)
w <- solve(crossprod(Xb), crossprod(Xb, y))
print(w)          # ma trận 2 x 1, vì vế phải crossprod(Xb, y) là ma trận
print(drop(w))    # vector thường
# Kết quả:
#           [,1]
# [1,] 0.6666667
# [2,] 1.5000000
# [1] 0.6666667 1.5000000
```

Vế phải là ma trận nên `solve` trả ma trận `2 x 1`. Đề bài 2 đòi vector thường: bọc `drop()`. Test kiểm `is.null(dim(w))`.

### 4.2. Khi các cột phụ thuộc tuyến tính

Ví dụ một cột bị lặp của `theory.md`. Ba cách giải của R xử lý khác nhau, và khác cả `np.linalg.lstsq`:

```r
A <- cbind(1, c(1, 2, 3, 4), c(1, 2, 3, 4))   # cột 2 và 3 trùng nhau
y <- c(2, 3, 5, 6)
print(qr(A)$rank)                              # hạng 2, nhỏ hơn số cột 3
msg <- tryCatch(solve(crossprod(A), crossprod(A, y)), error = conditionMessage)
cat("solve:", msg, "\n")
msg <- tryCatch(qr.solve(A, y), error = conditionMessage)
cat("qr.solve:", msg, "\n")
print(lm.fit(A, y)$coefficients)               # lm bỏ cột trùng: hệ số NA
# Kết quả:
# [1] 2
# solve: Lapack routine dgesv: system is exactly singular: U[3,3] = 0 
# qr.solve: singular matrix 'a' in solve 
#  x1  x2  x3 
# 0.5 1.4  NA 
```

`lm` chọn cách "bỏ cột thừa" (hệ số `NA`), còn `lstsq` của NumPy chọn nghiệm chuẩn nhỏ nhất `[0.5, 0.7, 0.7]`. Base R không có hàm có sẵn cho nghiệm chuẩn nhỏ nhất; bài 5 tự viết nó bằng `svd()` (mục 8.2).

Khi một hàm có thể báo lỗi, `tryCatch(bieu_thuc, error = function(e) ...)` bắt lỗi để chương trình chạy tiếp. Ở trên, `error = conditionMessage` trả về đúng chữ của thông báo lỗi.

## 5. Gradient descent

### 5.1. Trực giác

Không có gì riêng cho R; xem `theory.md`.

### 5.2. Vai trò của η: ví dụ một biến

Bảng η = 0.1, 0.9, 1.1 của `theory.md` tính lại bằng một vòng lặp:

```r
gd_path <- function(lr, n_steps = 6) {
  w <- 0
  path <- numeric(n_steps + 1)   # tạo sẵn đủ chỗ, path[1] là w₀
  path[1] <- w
  for (k in seq_len(n_steps)) {
    w <- w - lr * 2 * (w - 3)    # L(w) = (w − 3)², L'(w) = 2(w − 3)
    path[k + 1] <- w
  }
  path
}
print(round(cbind(k = 0:6, lr0.1 = gd_path(0.1), lr0.9 = gd_path(0.9), lr1.1 = gd_path(1.1)), 3))
# Kết quả:
#      k lr0.1 lr0.9  lr1.1
# [1,] 0 0.000 0.000  0.000
# [2,] 1 0.600 5.400  6.600
# [3,] 2 1.080 1.080 -1.320
# [4,] 3 1.464 4.536  8.184
# [5,] 4 1.771 1.771 -3.221
# [6,] 5 2.017 3.983 10.465
# [7,] 6 2.214 2.214 -5.958
```

Tạo sẵn vector kết quả bằng `numeric(k)` rồi gán `path[k + 1] <- w` nhanh hơn nối dần `path <- c(path, w)`: mỗi lần nối, R chép lại cả vector. Với vài nghìn bước như bài 3 thì cả hai đều đủ nhanh.

### 5.3. Áp dụng cho linear regression (bài 3)

Phần toán (công thức cập nhật, w khởi tạo 0, lưu MSE mỗi bước) giống hệt `theory.md`. Chỗ khác là **cách viết một lớp**, vì R không có `class` kiểu Python.

**Lớp S3 hai bước.** Bộ bài R dùng S3 (`000_basics` mục 11) theo quy ước:

1. Hàm dựng cùng tên lớp, trả một list có class, chưa fit: `model <- LinearRegressionGD(lr = 0.1, n_iters = 1000)`.
2. `fit(model, X, y)` là hàm generic khai sẵn trong `exercises.R`: `fit <- function(object, ...) UseMethod("fit")`. Nó nhìn `class(model)` rồi gọi `fit.LinearRegressionGD(model, X, y)`.
3. `fit.LinearRegressionGD` **trả về** mô hình đã fit. R không sửa đối tượng của người gọi: trong hàm, `object$w <- w` chỉ sửa bản sao cục bộ. Người gọi phải gán lại: `model <- fit(model, X, y)`.
4. `predict(model, X_new)` dùng generic `predict` có sẵn của R (gói `stats`), gọi `predict.LinearRegressionGD`. Không khai lại `predict`.

Ví dụ với một lớp khác bài tập: `MeanRegressor` luôn đoán trung bình của y trên tập train.

```r
fit <- function(object, ...) UseMethod("fit")

MeanRegressor <- function() {
  structure(list(mean_ = NULL), class = "MeanRegressor")   # chưa fit: mean_ là NULL
}

fit.MeanRegressor <- function(object, X, y, ...) {
  object$mean_ <- mean(y)   # sửa bản sao cục bộ
  object                    # trả bản đã fit
}

predict.MeanRegressor <- function(object, X, ...) {
  rep(object$mean_, nrow(X))   # một dự đoán cho mỗi hàng của X
}

X <- matrix(c(1, 2, 3, 4), ncol = 1)
y <- c(2, 3, 5, 6)
model <- MeanRegressor()
fit(model, X, y)              # quên gán lại: kết quả in ra rồi mất
print(is.null(model$mean_))   # model vẫn chưa fit
model <- fit(model, X, y)     # đúng: gán lại
print(model$mean_)
print(predict(model, matrix(c(10, 20, 30), ncol = 1)))   # X mới, cỡ khác tập train
print(class(model))
# Kết quả:
# $mean_
# [1] 4
#
# attr(,"class")
# [1] "MeanRegressor"
# [1] TRUE
# [1] 4
# [1] 4 4 4
# [1] "MeanRegressor"
```

Dòng `fit(model, X, y)` không gán lại in ra cả list (vì gõ ở cấp cao nhất của script) nhưng `model` vẫn chưa fit. Trong một hàm, lỗi này im lặng hoàn toàn; test bài 3 kiểm `fit` có trả lại đối tượng lớp `LinearRegressionGD` không.

Khác Python:

| Python | R |
|---|---|
| `model.fit(X, y)` sửa `model`, `return self` để nối chuỗi | `model <- fit(model, X, y)`; dòng cuối của `fit.Lop` là `object` |
| `self.w`, `self.loss_history` | `object$w`, `object$loss_history` (trong method); `model$w` (bên ngoài) |
| `self.loss_history.append(mse)` | tạo sẵn `loss <- numeric(n_iters)`, gán `loss[k] <- mse`, cuối cùng `object$loss_history <- loss` |
| `predict` trả mảng `(n,)` | `drop(add_bias(X) %*% object$w)`: vector thường độ dài `nrow(X)` |

### 5.4. Vì sao phải chuẩn hoá đặc trưng

Chuẩn hoá theo `theory.md` dùng độ lệch chuẩn chia n. Hàm có sẵn `scale(X)` của R chia n − 1 (giống `sd()`), nên cho số hơi khác:

```r
x <- c(1, 2, 3, 4)
print(drop(scale(x)))                                # chia n − 1
print((x - mean(x)) / sqrt(mean((x - mean(x))^2)))   # chia n, như NumPy .std()
# Kết quả:
# [1] -1.1618950 -0.3872983  0.3872983  1.1618950
# attr(,"scaled:center")
# [1] 2.5
# attr(,"scaled:scale")
# [1] 1.290994
# [1] -1.3416408 -0.4472136  0.4472136  1.3416408
```

Cách làm đúng (mean/std tính trên train, áp cho val/test) là bài 1 của `00_foundations`. Test bài 3 dùng X sinh từ phân phối chuẩn chuẩn tắc, đã gần chuẩn hoá sẵn.

### 5.5. So sánh normal equation và gradient descent

Không có gì riêng cho R; xem `theory.md`.

## 6. Polynomial regression (bài 4)

`outer(u, v, f)` tạo ma trận có ô `[i, k] = f(u[i], v[k])`. `f` là tên một phép toán trong ngoặc kép (`"+"`, `"*"`, `"^"`) hoặc một hàm:

```r
print(outer(1:3, 1:4))         # mặc định "*": bảng cửu chương 3 x 4
print(outer(1:3, c(10, 20), "+"))
x <- c(-1, 0.5, 2)
print(outer(x, 0:2, "^"))      # cột k là x^(k-1): 1, x, x²
# Kết quả:
#      [,1] [,2] [,3] [,4]
# [1,]    1    2    3    4
# [2,]    2    4    6    8
# [3,]    3    6    9   12
#      [,1] [,2]
# [1,]   11   21
# [2,]   12   22
# [3,]   13   23
#      [,1] [,2] [,3]
# [1,]    1 -1.0 1.00
# [2,]    1  0.5 0.25
# [3,]    1  2.0 4.00
```

Bài 4 không có cột `x^0 = 1` (add_bias thêm sau), như ví dụ `[x, x², x³]` của `theory.md`.

Hai bẫy shape:

```r
xm <- matrix(c(1, 2, 3), ncol = 1)          # x dạng ma trận một cột
print(dim(outer(xm, 1:2, "^")))             # mảng 3 chiều 3 x 1 x 2, không phải ma trận
print(dim(outer(as.vector(xm), 1:2, "^")))  # as.vector trước: ma trận 3 x 2
print(dim(sapply(1:3, function(k) 2^k)))    # x chỉ có một giá trị: sapply trả vector, mất dim
# Kết quả:
# [1] 3 1 2
# [1] 3 2
# NULL
```

R có sẵn `poly(x, p, raw = TRUE)` tạo đúng các cột `x, x², …, xᵖ`; `poly(x, p)` (mặc định `raw = FALSE`) tạo đa thức trực giao, ổn định số hơn khi p lớn. Mục 12 dùng nó với `lm`. Bài 4 tự viết, không dùng `poly`.

## 7. Bias–variance và validation curve

### 7.1. Underfit, overfit và bias–variance

Không có gì riêng cho R; xem `theory.md`.

### 7.2. Validation curve: quy trình (bài 7)

Bản R chia train/val bằng `set.seed(seed)` rồi `idx <- sample(n)` (hoán vị của `1..n`), như `train_test_split` ở `00_foundations` bài 2. Đề bài 7 ghi sẵn các dòng chia; test so với đúng cách chia đó.

`round()` của R cũng làm tròn số đúng nửa về số **chẵn**, giống Python, nên `n_val = round(val_ratio * n)` cho cùng số như bản Python. Đừng tự viết `floor(x + 0.5)`:

```r
print(round(c(0.5, 1.5, 2.5, 6.5, 7.5)))
print(floor(c(0.5, 1.5, 2.5, 6.5, 7.5) + 0.5))
# Kết quả:
# [1] 0 2 2 6 8
# [1] 1 2 3 7 8
```

Một chuyện lạ của bộ sinh số ngẫu nhiên mặc định của R: `set.seed(0)` và `set.seed(1)` cho hai dãy gần như trùng, lệch nhau một vị trí. Với 32 điểm và 8 điểm val, hai seed này chọn cùng một tập val:

```r
set.seed(0)
a <- sample(32)
set.seed(1)
b <- sample(32)
print(a[1:9])
print(b[1:9])
print(identical(sort(a[1:8]), sort(b[1:8])))
# Kết quả:
# [1] 14 25  4  7  1  2 23 11 32
# [1] 25  4  7  1  2 23 11 14 18
# [1] TRUE
```

Vì vậy khi thử "đổi seed có đổi kết quả không", đừng chỉ so seed 0 với seed 1.

### 7.3. Ví dụ số và cách đọc đường cong

Cùng seed, `set.seed` của R và `default_rng` của NumPy cho hai cách chia **khác nhau**, nên số bạn được sẽ khác bảng của `theory.md`, nhưng hình dạng (train MSE giảm dần, val MSE hình chữ U) như nhau. Test bài 7 dùng đúng dữ liệu 32 điểm của bản Python (đọc từ `data/ref/01_poly_data.csv`) và gọi với `seed = 3`: với cách chia của R, seed này cho đường cong rõ dạng chữ U như seed 0 bên Python. Sau khi làm xong bài 7, xem đường cong bằng lệnh ở mục "Bài tính tay" cuối file.

## 8. Regularization: Ridge và Lasso

### 8.1. Ý tưởng và thang đo của α

Không có gì riêng cho R; xem `theory.md`.

### 8.2. Ridge: dẫn nghiệm, vì sao không phạt bias, vì sao dùng `lstsq` (bài 5)

**Tạo `I'`.** `diag(k)` với k là một số nguyên tạo ma trận đơn vị `k x k`; đổi ô `[1, 1]` thành 0 (bias ở vị trí 1 trong R):

```r
I <- diag(3)
I[1, 1] <- 0
print(I)
# Kết quả:
#      [,1] [,2] [,3]
# [1,]    0    0    0
# [2,]    0    1    0
# [3,]    0    0    1
```

`diag()` có bốn nghĩa tuỳ đối số: số nguyên k → ma trận đơn vị `k x k`; vector độ dài ≥ 2 → ma trận đường chéo; ma trận → vector đường chéo của nó. Nghĩa thứ tư là bẫy: vector **một** phần tử bị hiểu như số nguyên k:

```r
print(diag(c(4, 9)))           # ma trận đường chéo 2 x 2
print(dim(diag(3)))            # 3 x 3 đơn vị, không phải ma trận 1 x 1 chứa 3
print(dim(diag(0.05)))         # 0.05 làm tròn xuống 0: ma trận 0 x 0
print(diag(0.05, nrow = 1))    # ghi rõ nrow: đúng ma trận 1 x 1
# Kết quả:
#      [,1] [,2]
# [1,]    4    0
# [2,]    0    9
# [1] 3 3
# [1] 0 0
#      [,1]
# [1,] 0.05
```

**Vì sao bài 5 cần `svd()`.** Khi alpha = 0 và X có cột phụ thuộc, `A = X̃ᵀX̃ + αI'` suy biến: `solve(A, c)` báo lỗi (mục 4.2). NumPy chữa bằng `lstsq`; base R không có hàm tương đương, nên bài 5 tự tính **giả nghịch đảo** (pseudo-inverse) `A⁺` của A qua phân rã giá trị kỳ dị (SVD). A khả nghịch thì `A⁺` chính là nghịch đảo; A suy biến thì `A⁺c` là nghiệm có chuẩn nhỏ nhất, đúng thứ `lstsq` trả về.

`svd(A)` trả list ba phần: `d` (các giá trị kỳ dị, không âm, giảm dần), `u`, `v` (ma trận), sao cho `A = u %*% diag(d) %*% t(v)`. Với A suy biến, giá trị kỳ dị cuối bằng 0 về mặt toán, nhưng máy tính ra một số rất nhỏ thay vì đúng 0:

```r
X <- cbind(c(1, 2, 3), c(2, 4, 6))   # cột 2 = 2 × cột 1
Xb <- cbind(1, X)
A <- crossprod(Xb)
s <- svd(A)
print(s$d)
print(max(abs(s$u %*% diag(s$d) %*% t(s$v) - A)))   # dựng lại A: sai số làm tròn
tol <- max(dim(A)) * .Machine$double.eps * s$d[1]
print(tol)
print(s$d > tol)                     # giá trị kỳ dị nào được giữ
# Kết quả:
# [1] 7.258670e+01 4.132988e-01 5.083415e-32
# [1] 4.440892e-14
# [1] 4.835246e-14
# [1]  TRUE  TRUE FALSE
```

Vì vậy đề bài 5 dùng **ngưỡng**: giá trị kỳ dị nhỏ hơn `tol = max(dim(A)) * .Machine$double.eps * s$d[1]` coi như 0 (`.Machine$double.eps` ≈ 2.2e-16 là khoảng cách giữa 1 và số thực kế tiếp; ngưỡng này cũng là mặc định của `np.linalg.lstsq`). Nghịch đảo `1/d` chỉ lấy cho các giá trị trên ngưỡng, còn lại thay bằng 0; nếu lấy `1/d` cho cả số rất nhỏ kia, nghiệm nổ thành số khổng lồ. Ghép lại thành `A⁺` theo công thức trong đề.

Để nhân "hàng i của một ma trận với số thứ i của vector `v`" không cần `diag(v) %*% M`: `v * M` làm đúng việc đó, vì R lặp v dọc theo cột (hàng i nhận `v[i]`). Cách này tránh luôn bẫy `diag` một phần tử:

```r
M <- matrix(1:6, nrow = 2)
v <- c(10, 100)
print(diag(v) %*% M)
print(v * M)
# Kết quả:
#      [,1] [,2] [,3]
# [1,]   10   30   50
# [2,]  200  400  600
#      [,1] [,2] [,3]
# [1,]   10   30   50
# [2,]  200  400  600
```

### 8.3. Lasso: vì sao L1 cho nghiệm thưa

Base R không có Lasso. Gói tham khảo: `glmnet` (`glmnet(X, y, alpha = 1, lambda = ...)`, chú ý `alpha` của `glmnet` là tỉ lệ L1/L2, còn độ mạnh phạt là `lambda`). Không bắt cài, khối này không chạy trong bộ chấm.

### 8.4. Regularization cần chuẩn hoá

Không có gì riêng cho R; xem `theory.md`.

## 9. Đánh giá: MSE, RMSE, MAE, R² (bài 6)

Ví dụ 4 căn nhà, có và không có ngoại lai:

```r
y <- c(2, 3, 5, 6)
y_hat <- c(1.9, 3.3, 4.7, 6.1)
y_bad <- c(2, 3, 5, 8.2)          # giá căn cuối nhập sai: phần dư −2.1
for (yy in list(y, y_bad)) {
  e <- yy - y_hat
  cat("MSE", round(mean(e^2), 3), " RMSE", round(sqrt(mean(e^2)), 3), " MAE", round(mean(abs(e)), 3), "\n")
}
# Kết quả:
# MSE 0.05  RMSE 0.224  MAE 0.2 
# MSE 1.15  RMSE 1.072  MAE 0.7 
```

R² là bài 6, theo đúng công thức `1 − SS_res/SS_tot` của `theory.md`. `lm` cũng tính sẵn R² trên tập train: `summary(fit)$r.squared` (mục 12).

## 10. Giả định, khi nào dùng và không dùng

Giả định và lời khuyên như `theory.md`. R mạnh ở phần **suy luận về hệ số** mà mục này nhắc tới: `summary(lm(...))` in sai số chuẩn, giá trị t và p-value của từng hệ số (mục 12); `plot(fit)` vẽ các biểu đồ kiểm tra phần dư (phương sai đồng nhất, phân phối chuẩn).

## 11. Lỗi hay gặp

Các lỗi ở bảng cùng tên trong `theory.md` vẫn đúng (trừ lỗi broadcast `(n, n)`, không xảy ra trong R, mục 2). Thêm các lỗi riêng của R:

| Lỗi | Chuyện gì xảy ra | Cách tránh |
|---|---|---|
| `fit(model, X, y)` không gán lại | `model` vẫn chưa fit; predict sau đó lỗi hoặc dùng `w = NULL` | `model <- fit(model, X, y)` (mục 5.3) |
| Quên dòng `object` ở cuối `fit.Lop` | `fit` trả về giá trị của dòng cuối (ví dụ vector `loss`), không phải mô hình | dòng cuối của method là `object` |
| Trả `Xb %*% w` hoặc kết quả `solve(A, b)` thẳng | ma trận một cột thay vì vector | `drop(...)` (mục 2, 4.1) |
| `solve(A) %*% b` | tính nghịch đảo: chậm, kém chính xác | `solve(A, b)` hoặc `qr.solve` (mục 4.1) |
| `solve` khi alpha = 0 và cột phụ thuộc | lỗi "system is exactly singular" | giả nghịch đảo qua `svd` (mục 8.2) |
| `diag(v)` với v một phần tử | ma trận đơn vị cỡ v, hoặc `0 x 0` | `diag(v, nrow = length(v))` hoặc `v * M` (mục 8.2) |
| `outer(x, ...)` với x là ma trận một cột | mảng 3 chiều | `as.vector(x)` trước (mục 6) |
| `cbind(1, X[i, ])` | hàng bị dựng thành cột | `X[i, , drop = FALSE]` (mục 1.1) |
| `floor(x + 0.5)` thay `round(x)` | khác Python ở số đúng nửa (6.5 → 7) | `round()` (mục 7.2) |
| `scale(X)` để chuẩn hoá như NumPy | chia n − 1 | tự tính std chia n (mục 5.4) |

## 12. scikit-learn

R không có scikit-learn; hồi quy tuyến tính có sẵn trong gói `stats` (tự nạp khi mở R): `lm()` để fit, `predict()` để dự đoán, `summary()` để xem hệ số và R². Khối dưới làm lại ví dụ của `theory.md`: dữ liệu `sin(x)` có nhiễu, chia train/val/test, chọn bậc đa thức theo validation, đo test một lần.

```r
set.seed(0)
n <- 80
x <- runif(n, -3, 3)
y <- sin(x) + rnorm(n, sd = 0.2)
d <- data.frame(x = x, y = y)

# Chia ba phần: 40 train để fit, 20 val để chọn bậc, 20 test chỉ dùng một lần ở cuối
idx <- sample(n)
train <- d[idx[1:40], ]
val <- d[idx[41:60], ]
test <- d[idx[61:80], ]

mse <- function(a, b) mean((a - b)^2)
val_mse <- c()
for (p in c(1, 3, 5, 15)) {
  # poly(x, p): đa thức trực giao bậc p; ~ đọc là "y theo"; lm tự thêm hệ số chặn (bias)
  lm_fit <- lm(y ~ poly(x, p), data = train)
  val_mse[as.character(p)] <- mse(val$y, predict(lm_fit, newdata = val))
  cat("bậc", p, "| R2 train", round(summary(lm_fit)$r.squared, 3),
      "| MSE train", round(mse(train$y, fitted(lm_fit)), 4),
      "| MSE val", round(val_mse[as.character(p)], 4), "\n")
}

best <- as.integer(names(which.min(val_mse)))     # chọn theo validation, không theo test
final <- lm(y ~ poly(x, best), data = train)
pred <- predict(final, newdata = test)
cat("chọn bậc", best, "| MSE test", round(mse(test$y, pred), 4),
    "| MAE test", round(mean(abs(test$y - pred)), 4), "\n")
# Kết quả:
# bậc 1 | R2 train 0.695 | MSE train 0.1755 | MSE val 0.2118 
# bậc 3 | R2 train 0.947 | MSE train 0.0303 | MSE val 0.052 
# bậc 5 | R2 train 0.954 | MSE train 0.0266 | MSE val 0.0435 
# bậc 15 | R2 train 0.973 | MSE train 0.0153 | MSE val 3.0044 
# chọn bậc 5 | MSE test 0.0398 | MAE test 0.1412 
```

Đọc kết quả như `theory.md`: bậc 1 sai số lớn ở cả train lẫn val (underfit); bậc 15 có sai số train nhỏ nhất nhưng sai số val lớn hơn hẳn (overfit); bậc vừa được chọn theo val rồi đo test một lần. Số khác bản Python vì dữ liệu sinh bằng `set.seed` của R.

Vài điều về `lm`:

- Công thức `y ~ x1 + x2` mô tả mô hình: cột `y` theo các cột `x1`, `x2` của `data`. `y ~ .` là "theo mọi cột còn lại". Hệ số chặn (bias) được thêm tự động; `y ~ x - 1` bỏ nó.
- `predict(lm_fit, newdata = df)` cần một data frame có đúng tên cột như lúc fit. Thiếu `newdata` thì trả dự đoán trên tập train.
- `poly(x, p)` trong công thức: lúc `predict`, R dùng lại đúng phép biến đổi học từ train (giống `Pipeline` của sklearn cho bước này).

Với ma trận như trong bài tập, `lm` cũng nhận thẳng `X`, và hệ số trùng với normal equation. `summary(lm_fit)$coefficients` là bảng suy luận về hệ số mà mục 10 nhắc tới:

```r
set.seed(1)
X <- matrix(rnorm(200 * 3), ncol = 3)
y <- drop(4 + X %*% c(2, -1, 0.5)) + rnorm(200, sd = 0.1)
lm_fit <- lm(y ~ X)                  # X là ma trận: mỗi cột thành một biến X1, X2, X3
print(coef(lm_fit))
Xb <- cbind(1, X)
print(max(abs(coef(lm_fit) - drop(solve(crossprod(Xb), crossprod(Xb, y))))))   # cùng nghiệm
print(round(summary(lm_fit)$coefficients, 4))
# Kết quả:
# (Intercept)          X1          X2          X3 
#   3.9895901   2.0083538  -1.0006115   0.4958966 
# [1] 2.664535e-15
#             Estimate Std. Error   t value Pr(>|t|)
# (Intercept)   3.9896     0.0078  513.6461        0
# X1            2.0084     0.0084  239.6084        0
# X2           -1.0006     0.0077 -130.1225        0
# X3            0.4959     0.0073   68.1299        0
```

Cột `Estimate` là `w`; `Std. Error` là độ bất định của từng hệ số; `Pr(>|t|)` gần 0 nghĩa là hệ số khác 0 rõ ràng. Những số này chỉ đáng tin khi các giả định ở mục 10 đúng.

Ridge và Lasso không có trong `stats`. Gói tham khảo: `MASS::lm.ridge(y ~ X, lambda = 5)` (Ridge, `MASS` đi kèm bản cài R thường gặp nhưng không thuộc phạm vi bộ bài) và `glmnet` (Ridge với `alpha = 0`, Lasso với `alpha = 1`; thang đo `lambda` của `glmnet` khác bài 5, xem mục 8.1 của `theory.md`). Không bắt cài, các lệnh này không chạy trong bộ chấm.

---

## Câu hỏi ôn tập

Câu hỏi và đáp án ở `theory.md`; chúng không phụ thuộc ngôn ngữ. Câu 6 đọc theo R: `solve` báo lỗi suy biến (hoặc trả nghiệm tuỳ sai số làm tròn), `qr.solve` báo lỗi, `lm` cho hệ số `NA` ở cột thừa, giả nghịch đảo bài 5 cho nghiệm chuẩn nhỏ nhất.

## Bài tính tay

Làm trên giấy trước (đề và đáp án ở `theory.md`), rồi kiểm trong console R, đứng ở gốc repo, sau khi `source("01_linear_regression/exercises.R")`:

| Bài tính tay | Lệnh kiểm | Cần hàm của bài |
|---|---|---|
| B1 | `fit_normal_equation(matrix(c(1, 2, 3)), c(2, 4, 5))` | 1, 2 |
| B2 | `w <- fit_normal_equation(matrix(c(1, 2, 3)), c(2, 4, 5)); y_hat <- drop(add_bias(matrix(c(1, 2, 3))) %*% w); r2_score(c(2, 4, 5), y_hat)` | 1, 2, 6 |
| B3 | `crossprod(add_bias(matrix(c(1, 2, 3))))` và `crossprod(add_bias(matrix(c(1, 2, 3))), c(2, 4, 5))` | 1 |
| B4 | `ridge_closed_form(matrix(c(1, 2, 3)), c(2, 4, 5), 1)` | 1, 5 |

Xem validation curve sau khi làm bài 7 (đọc dữ liệu của test, vẽ hai đường theo bậc):

```
d <- read.csv("data/ref/01_poly_data.csv")
vc <- validation_curve(d$x, d$y, 1:12, seed = 3)
matplot(1:12, cbind(vc$train_mse, vc$val_mse), type = "b", log = "y", xlab = "bậc", ylab = "MSE")
```

## Bài tập lập trình (`exercises.R`)

| Bài | Hàm | Kỹ năng R | Đọc mục |
|---|---|---|---|
| 1 | `add_bias(X)` | `cbind`, tự lặp số | 1.1 |
| 2 | `fit_normal_equation(X, y)` | `qr.solve` hoặc `solve(A, b)`, `crossprod`, `drop` | 4, 4.1 |
| 3 | `LinearRegressionGD`: `fit`, `predict` | lớp S3 hai bước, vòng lặp, tạo sẵn vector | 5.2, 5.3 |
| 4 | `polynomial_features(x, degree)` | `outer`, `as.vector` | 6 |
| 5 | `ridge_closed_form(X, y, alpha)` | `diag`, `svd`, giả nghịch đảo có ngưỡng | 4.2, 8.2 |
| 6 | `r2_score(y, y_pred)` | `sum`, `mean` | 9 |
| 7 | `validation_curve(x, y, degrees, alpha, val_ratio, seed)` | `set.seed`, `sample`, `round`, named list | 7.2, 7.3 |

Chú thích trên mỗi hàm trong `exercises.R` nói đủ đầu vào, kiểu trả về và gợi ý. Thứ tự, tên hàm giống bản Python. Làm bài 1 trước (bài 2, 3, 5, 7 dùng lại nó); bài 7 dùng bài 4 và 5.

**Khác với đề Python** (chú thích đề trong `exercises.py` và bảng ở `theory.md`):

| Chỗ | Python | R |
|---|---|---|
| Chỉ số bias | `w[0]`, trọng số `w[1:]` | `w[1]`, trọng số `w[-1]` |
| Bài 2, 5 trả về | mảng `(d+1,)` | vector thường độ dài d + 1 (`drop()` kết quả `solve`/`%*%`) |
| Bài 2 cách giải | `np.linalg.lstsq` hoặc `solve` | `qr.solve(Xb, y)` hoặc `solve(crossprod(Xb), crossprod(Xb, y))` |
| Bài 3 lớp | `LinearRegressionGD(...).fit(X, y)` sửa tại chỗ, `return self` | S3 hai bước: `model <- fit(LinearRegressionGD(...), X, y)`; `predict(model, X)` |
| Bài 3 `loss_history` | list Python | vector số độ dài `n_iters` |
| Bài 4 đầu vào | `(n,)`, có `.ravel()` | vector hoặc ma trận một cột (test có cả hai); x một giá trị vẫn ra ma trận `1 x p` |
| Bài 5 cách giải | `np.linalg.lstsq` trên hệ vuông | giả nghịch đảo tự viết qua `svd()`, ngưỡng `max(dim(A)) * .Machine$double.eps * d[1]` |
| Bài 5 test thêm | | ca cột hằng số (svd chỉ giữ một giá trị kỳ dị, chạm bẫy `diag`), đòi nghiệm chuẩn nhỏ nhất; ca một đặc trưng; B4 |
| Bài 7 trả về | `(train_mse, val_mse)` | `list(train_mse = , val_mse = )` |
| Bài 7 xáo trộn | `np.random.default_rng(seed).permutation(n)` | `set.seed(seed); idx <- sample(n)`; chia ra tập **khác** bản Python dù cùng seed |
| Bài 7 test | kiểm tính chất đường cong với `seed = 0`, và so MSE với cách chia đúng của đề (bắt được bài quên xáo trộn, bỏ seed hay `val_ratio`; `alpha` chỉ thử 0 và một giá trị rất lớn) | kiểm tính chất với `seed = 3`, và so MSE với cách chia đúng của đề (bắt được bài quên xáo trộn, bỏ seed, `val_ratio` hay `alpha`; có thử `alpha = 0.5`) |
| Test bài 3 thêm | | `predict` trên X khác cỡ tập train và một hàng; 5 bước với `lr = 0.01` so với vòng lặp tham chiếu |
| Dữ liệu test | sinh bằng `default_rng` trong `test.py` | cùng dữ liệu đó, đọc từ `data/ref/01_*.csv` |

**Cách chấm** (gõ trong Terminal, đứng ở thư mục gốc repo):

```bash
Rscript run.R 01              # chấm exercises.R của bạn
Rscript run.R 01 -v           # in thêm traceback khi FAIL
Rscript run.R 01 --solution   # chạy test trên bài giải mẫu solutions.R
```

`PASS` là qua mọi kiểm tra của test; `FAIL` kèm lý do; `TODO` là hàm còn nguyên dòng `stop(errorCondition("TODO", ...))`. Thử tay từng hàm: `source("01_linear_regression/exercises.R")` trong console R. Chỉ mở `solutions.R` sau khi đã tự thử ít nhất 30 phút hoặc test đã PASS.
