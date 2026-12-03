# 00 — Nền tảng: R, đại số tuyến tính, giải tích, xác suất

File này là phần R đi kèm [`theory.md`](theory.md). Mở hai file cạnh nhau, đọc cùng số mục: khái niệm, công thức, ví dụ tính tay và hình nằm ở `theory.md`; ở đây chỉ có cách viết bằng R và những chỗ R khác NumPy. Chỗ nào `theory.md` nói tới Python hay NumPy thì xem mục cùng số trong file này. Bạn không cần biết NumPy; có thể bỏ qua các khối Python.

Mỗi khối R chạy độc lập: chép vào một file `.R` rồi gõ `Rscript ten_file.R`. Phần sau `# Kết quả:` là chữ in ra, đã chạy thật trên R 4.6.2. Khối có `# (cố tình lỗi)` là ví dụ lỗi. Chỉ dùng base R.

## Học xong module này bạn làm được gì

- Làm được các việc nêu ở mục cùng tên trong `theory.md`, bằng R.
- Đọc và viết code ma trận bằng base R, biết các chỗ R cho kết quả sai mà không báo lỗi.
- Viết phép tính trên cả vector, ma trận thay cho vòng lặp; làm hết 7 bài trong `exercises.R`.

## Cần biết trước

- Module [`000_basics`](../000_basics/theory.md), nhất là mục 4 (vector, chỉ số), 7 (hàm), 8 (named list) và 10 (ma trận).
- Toán phổ thông như ghi trong `theory.md`.
- Không cần biết NumPy. Hàm R nào chưa gặp ở `000_basics` được giải thích khi dùng tới hoặc ở mục 6.

## Bảng ký hiệu

Cột "Shape" của `theory.md` đọc bên R như sau: "số" là một số (vector độ dài 1); `(d,)` là vector độ dài d, không có `dim` (`is.null(dim(w))` là `TRUE`); `(n, d)` là ma trận n hàng d cột, `dim(X)` là `c(n, d)`.

| Ký hiệu | NumPy trong `theory.md` | Viết trong R |
|---|---|---|
| `n`, `d` | `X.shape` | `dim(X)`; riêng n là `nrow(X)`, riêng d là `ncol(X)` |
| `X`, ô `Xᵢⱼ` | `X[i, j]` | `X[i, j]`, nhưng i, j đếm từ 1 |
| `y`, `ŷ` | `y`, `y_pred` | `y`, `y_pred` |
| `x`, `w` | `x`, `w` | `x`, `w` (vector) |
| `‖u‖₂²` | `np.sum(u**2)` | `sum(u^2)` |
| `I` | `np.eye(d)` | `diag(d)`, với d là một số nguyên |
| `λ`, `u` (trị riêng, vector riêng) | | `eigen(M)$values`, `eigen(M)$vectors` (mục 2.5) |
| `e`, `exp`, `log` | `np.exp`, `np.log` | `exp(1)`, `exp(x)`, `log(x)` (logarit tự nhiên) |
| `ε`, `η` | `eps`, `lr` | `eps`, `lr` |
| `μ`, `σ`, `σ²` | `mean`, `std` | `mean(x)`; `sd(x)` và `var(x)` chia n − 1 (mục 5.1) |
| `K`, `k` | `n_classes`, k từ 0 tới K−1 | `n_classes`; trong R nhãn lớp là `1..K` |
| `Z`, `P` | `Z`, `P` | `Z`, `P` (ma trận) |

---

## 1. Bài toán học máy là gì

### 1.1. Dữ liệu, mô hình, hàm mất mát, tối ưu

Khái niệm đọc ở `theory.md`. Hai hàm R ứng với ký hiệu và thước đo trong mục này: `which.min(v)` cho **vị trí** (đếm từ 1) của phần tử nhỏ nhất, ý của `argmin` trên một dãy giá trị (`which.max` tương tự); accuracy là trung bình của một vector đúng/sai, vì `TRUE` được tính là 1 và `FALSE` là 0.

```r
loss <- c(4.0, 1.5, 2.0)
print(min(loss))
print(which.min(loss))
y <- c(1, 2, 2, 1)
y_pred <- c(1, 2, 1, 1)
print(y_pred == y)
print(mean(y_pred == y))     # accuracy
# Kết quả:
# [1] 1.5
# [1] 2
# [1]  TRUE  TRUE FALSE  TRUE
# [1] 0.75
```

### 1.2. Train, validation, test và cách chia dữ liệu (bài 2)

`set.seed(seed)` đặt seed cho bộ sinh số của R. `sample(n)`, với n là một số nguyên dương, trả một hoán vị ngẫu nhiên của `1..n` (không phải `0..n−1` như NumPy).

```r
set.seed(0)
perm <- sample(10)
print(perm)

people <- c("An", "Bình", "Chi", "Dũng", "Hà", "Khoa", "Lan", "Minh", "Nga", "Phúc")
scores <- c(7.5, 6.0, 8.0, 5.5, 9.0, 7.0, 6.5, 8.5, 4.0, 7.0)
first3 <- perm[1:3]
print(first3)
print(people[first3])
print(scores[first3])
print(round(c(2.5, 3.5, 4.5)))
# Kết quả:
#  [1]  9  4  7  1  2  5  3 10  6  8
# [1] 9 4 7
# [1] "Nga"  "Dũng" "Lan"
# [1] 4.0 5.5 6.5
# [1] 2 4 4
```

- `people[first3]` lấy nhiều phần tử bằng một vector chỉ số (`000_basics` mục 4.2). Tên và điểm lấy bằng **cùng một** vector chỉ số nên vẫn khớp nhau.
- Cùng seed, cùng phiên bản và cùng thiết lập bộ sinh số của R thì cùng kết quả. Số này **khác** số NumPy in ở `theory.md` dù seed đều là 0: hai bộ sinh số khác nhau.
- `round` của R, giống Python, làm tròn số đúng nửa về số chẵn (dòng cuối). `as.integer` thì cắt phần lẻ, không phải làm tròn.
- Bẫy: khi đối số của `sample` là **một** số từ 1 trở lên, R hiểu là "trộn `1..số đó`". Vì vậy `sample(7)` và `sample(c(7))` đều là hoán vị của `1..7`, không phải trả lại số 7.

Quy ước chia train/test của bài 2 bên R ghi trong chú thích đề ở `exercises.R`; chỗ khác bản Python tóm tắt ở cuối file này.

### 1.3. Overfitting, underfitting, bias–variance

Phần này chỉ có khái niệm, đọc ở `theory.md`.

### 1.4. Chuẩn hoá đặc trưng và data leakage (bài 1)

Công thức, ví dụ và quy tắc "tính trên train, dùng lại cho test" ở `theory.md`. Những điểm riêng của R:

- Độ lệch chuẩn của bài **chia cho n**. `sd()` của R chia cho n − 1, nên không dùng thẳng được (mục 5.1, 6.4).
- Hàm có sẵn `scale()` mặc định cũng chia cho độ lệch chuẩn kiểu n − 1, nên cho số khác đáp án của bài.
- Trừ mỗi cột cho một số riêng: dùng `sweep` (mục 6.2). Viết `X - colMeans(X)` (`colMeans`: trung bình từng cột) nói chung trừ sai ô mà R không báo; điều kiện cụ thể ở mục 6.2.
- `np.where` bên R là `ifelse`, hoặc gán qua mặt nạ logic (mục 6.3, 6.4).
- Bài 1 trả về **named list** `list(X_train = ..., X_test = ...)`, không phải cặp hai giá trị như Python. Người gọi lấy bằng `out$X_train`, `out$X_test`.

## 2. Đại số tuyến tính tối thiểu

### 2.1. Vector, tích vô hướng, chuẩn

`a * b` nhân từng phần tử, `sum` cộng lại, nên `sum(a * b)` là tích vô hướng. `a %*% b` cũng tính tích vô hướng nhưng trả **ma trận 1 × 1**.

```r
a <- c(1, 2, 2)
b <- c(2, 0, 1)
print(sum(a * b))             # a·b
print(a %*% b)                # cùng số đó, dạng ma trận 1 x 1
print(sum(a^2))               # bình phương chuẩn
print(sqrt(sum(a^2)))         # chuẩn L2
print(sum(abs(a)))            # chuẩn L1
cos_phi <- sum(a * b) / (sqrt(sum(a^2)) * sqrt(sum(b^2)))
print(cos_phi)
# Kết quả:
# [1] 4
#      [,1]
# [1,]    4
# [1] 9
# [1] 3
# [1] 5
# [1] 0.5962848
```

### 2.2. Ma trận và phép nhân ma trận

`%*%` là nhân ma trận (`@` của NumPy), `*` là nhân **theo phần tử**. Khi nhân ma trận `n × d` với vector độ dài d, R coi vector là cột và trả **ma trận `n × 1`**, không phải vector. `drop()` bỏ các chiều dài 1 để được vector thường.

```r
A <- matrix(c(1, 2, 0,
              0, 1, 3), nrow = 2, byrow = TRUE)
w <- c(1, 0, 2)
pred <- A %*% w
print(dim(pred))
print(drop(pred))
print(A * A)                  # từng phần tử, KHÔNG phải nhân ma trận
print(diag(3))                # ma trận đơn vị 3 x 3
# Kết quả:
# [1] 2 1
# [1] 1 6
#      [,1] [,2] [,3]
# [1,]    1    4    0
# [2,]    0    1    9
#      [,1] [,2] [,3]
# [1,]    1    0    0
# [2,]    0    1    0
# [3,]    0    0    1
```

Hai chiều bên trong không khớp thì R dừng:

```r
# (cố tình lỗi)
A <- matrix(1:6, nrow = 2)
print(A %*% A)                # (2 x 3) nhân (2 x 3)
# Kết quả:
# Error in A %*% A : non-conformable arguments
# Calls: print
```

### 2.3. Chuyển vị

`t(A)` là `Aᵀ` (`A.T` của NumPy); `XᵀX` viết là `t(X) %*% X`. Vector thường không phải hàng cũng không phải cột. Cần cột thật thì `matrix(u, ncol = 1)`, cần hàng thì `matrix(u, nrow = 1)`; `t(u)` của vector cho một ma trận hàng.

```r
u <- c(1, 2, 3)
print(dim(u))
print(dim(t(u)))
print(dim(matrix(u, ncol = 1)))
X <- matrix(1:6, nrow = 3)
print(t(X) %*% X)
# Kết quả:
# NULL
# [1] 1 3
# [1] 3 1
#      [,1] [,2]
# [1,]   14   32
# [2,]   32   77
```

### 2.4. Độc lập tuyến tính, hạng, khả nghịch

`solve(M, v)` giải hệ `Mw = v`; `solve(M)` cho `M⁻¹`; `det(M)` là định thức; `qr(M)$rank` ước lượng hạng. Giải hệ thì dùng `solve(M, v)`, không viết `solve(M) %*% v` (cùng lý do với `theory.md`).

```r
M <- matrix(c(2, 1,
              1, 3), nrow = 2, byrow = TRUE)
rhs <- c(3, 4)
print(det(M))
print(solve(M))
print(solve(M, rhs))
print(qr(M)$rank)
# Kết quả:
# [1] 5
#      [,1] [,2]
# [1,]  0.6 -0.2
# [2,] -0.2  0.4
# [1] 1 1
# [1] 2
```

Ma trận suy biến thì `solve` dừng với lỗi:

```r
# (cố tình lỗi)
N <- matrix(c(1, 2,
              2, 4), nrow = 2, byrow = TRUE)
print(qr(N)$rank)
solve(N)
# Kết quả:
# [1] 1
# Error in solve.default(N) :
#   Lapack routine dgesv: system is exactly singular: U[2,2] = 0
# Calls: solve -> solve.default
```

Hạng tính bằng máy phụ thuộc một ngưỡng sai số: `qr()$rank` và `np.linalg.matrix_rank` dùng thuật toán, ngưỡng khác nhau, nên với ma trận **gần** suy biến chúng có thể trả lời khác nhau.

### 2.5. Trị riêng và vector riêng

`eigen(M, symmetric = TRUE)` dành cho ma trận đối xứng, trả một list gồm `values` (trị riêng) và `vectors` (mỗi **cột** là một vector riêng). `all.equal(x, y)` kiểm "gần bằng nhau"; bọc trong `isTRUE` để luôn được đúng một `TRUE` hoặc `FALSE`.

```r
A <- matrix(c(1, 2, 0,
              0, 1, 3), nrow = 2, byrow = TRUE)
B <- matrix(c(1, 0,
              2, 1,
              0, 4), nrow = 3, byrow = TRUE)
print(A %*% B)
print(isTRUE(all.equal(t(A %*% B), t(B) %*% t(A))))
print(qr(matrix(c(1, 2, 2, 4), nrow = 2))$rank)
e <- eigen(matrix(c(2, 1, 1, 2), nrow = 2), symmetric = TRUE)
print(e$values)
print(e$vectors[, 1])         # vector riêng của trị riêng đầu tiên
# Kết quả:
#      [,1] [,2]
# [1,]    5    2
# [2,]    2   13
# [1] TRUE
# [1] 1
# [1] 3 1
# [1] 0.7071068 0.7071068
```

Bẫy: `eigen` xếp trị riêng **giảm dần**, ngược với `np.linalg.eigh` (tăng dần). Dấu của vector riêng tuỳ thư viện.

### 2.6. Khoảng cách Euclid và ma trận khoảng cách (bài 7)

Trong `theory.md`, `A[i]` là hàng i của A. Bên R phải viết `A[i, ]`. Viết `A[i]` với ma trận là lấy **một ô**: ô thứ i khi đếm dọc từng cột.

```r
A <- matrix(c(1, 2,
              3, 4), nrow = 2, byrow = TRUE)
print(A[2, ])                 # hàng 2
print(A[2])                   # ô thứ 2 đếm theo cột
# Kết quả:
# [1] 3 4
# [1] 3
```

Bẫy số âm rất nhỏ cũng xảy ra trong R:

```r
a <- c(10.1, 2.0)
b <- c(10.100000001, 2.0)
direct <- sum((a - b)^2)
via_identity <- sum(a * a) + sum(b * b) - 2 * sum(a * b)
print(direct)
print(via_identity)
print(sqrt(via_identity))     # căn của số âm: NaN kèm cảnh báo
# Kết quả:
# [1] 1e-18
# [1] -2.842171e-14
# [1] NaN
# Warning message:
# In sqrt(via_identity) : NaNs produced
```

Kẹp về ≥ 0: `pmax(x, 0)` so **từng phần tử** với 0 (`np.maximum`). `max(x, 0)` thì gộp mọi thứ lại và chỉ trả **một** số. Nếu x là ma trận, đặt nó làm đối số đầu của `pmax` để giữ dạng ma trận; mục 6.3 có cách khác bằng mặt nạ logic.

```r
x <- c(-1, 2, -3)
print(pmax(x, 0))
print(max(x, 0))
M <- matrix(c(-1, 2, -3, 4), nrow = 2)
print(dim(pmax(M, 0)))
print(dim(pmax(0, M)))        # đặt số 0 trước thì mất dim
# Kết quả:
# [1] 0 2 0
# [1] 2
# [1] 2 2
# NULL
```

## 3. Giải tích tối thiểu

### 3.1. Đạo hàm một biến

Phần này chỉ có toán, đọc ở `theory.md`.

### 3.2. Đạo hàm riêng và gradient

Bên R, gradient theo một vector là một vector cùng độ dài; gradient theo một ma trận là một ma trận cùng `dim`.

### 3.3. Quy tắc chuỗi

Hàm sigmoid trong R. Thân hàm chỉ có một biểu thức thì có thể bỏ ngoặc nhọn.

```r
sigmoid <- function(z) 1 / (1 + exp(-z))
print(sigmoid(c(0, 2)))
print(sigmoid(2) * (1 - sigmoid(2)))     # đạo hàm tại 2
# Kết quả:
# [1] 0.5000000 0.8807971
# [1] 0.1049936
```

### 3.4. Đạo hàm theo vector và ma trận

Khối dưới kiểm công thức (c) của `theory.md` tại **một ô** của W. `rnorm(k)` sinh k số ngẫu nhiên theo phân phối chuẩn; `matrix(..., 5, 3)` xếp chúng thành ma trận 5 hàng 3 cột. Ô `(2, 1)` của bản Python là ô `[3, 2]` bên R. R tự chép khi sửa, nên `W_up` và `W_down` sửa độc lập, W không đổi.

```r
set.seed(1)
Xs <- matrix(rnorm(5 * 3), 5, 3)
W <- matrix(rnorm(3 * 2), 3, 2)
Y <- matrix(rnorm(5 * 2), 5, 2)

loss <- function(Wm) 0.5 * sum((Xs %*% Wm - Y)^2)

grad_W <- t(Xs) %*% (Xs %*% W - Y)      # công thức (c)
h <- 1e-6
W_up <- W
W_up[3, 2] <- W[3, 2] + h
W_down <- W
W_down[3, 2] <- W[3, 2] - h
approx <- (loss(W_up) - loss(W_down)) / (2 * h)
print(dim(grad_W))
print(abs(approx - grad_W[3, 2]) < 1e-6)
# Kết quả:
# [1] 3 2
# [1] TRUE
```

### 3.5. Tính lồi

Phần này chỉ có toán, đọc ở `theory.md`.

### 3.6. Gradient số: kiểm đạo hàm bằng sai phân (bài 5)

Bài 5 và 6 nhận **một hàm làm đối số**. Trong R, hàm cũng là một giá trị: gán cho tên được, truyền vào hàm khác được. Có thể viết hàm không tên ngay tại chỗ.

```r
value_at_two <- function(g) g(2)
cube <- function(t) t^3
print(value_at_two(cube))
print(value_at_two(function(t) t + 10))   # hàm không tên
# Kết quả:
# [1] 8
# [1] 12
```

Hai điểm trong `theory.md` đọc lại cho R:

```r
eps <- 0.5
print(6 / 2 * eps)       # tính là (6 / 2) * eps
print(6 / (2 * eps))

v <- c(1L, 2L)           # vector số nguyên
v[1] <- 1.5              # R đổi cả vector sang số thực, KHÔNG cắt phần lẻ
print(v)
print(class(v))
# Kết quả:
# [1] 1.5
# [1] 6
# [1] 1.5 2.0
# [1] "numeric"
```

- Lỗi thứ tự phép tính `/ 2 * eps` xảy ra y như Python.
- Bẫy "mảng số nguyên bị cắt" của NumPy không xảy ra với vector R.
- Bẫy "sửa luôn x của người gọi" cũng không xảy ra với vector và ma trận R (mục 6.6).
- Bài 5 trả **vector thường** độ dài d, không phải ma trận.

## 4. Gradient Descent

### 4.1. Ý tưởng và công thức cập nhật

Công thức và ví dụ ở `theory.md`; tên trong code là `x` (thay cho θ) và `lr` (thay cho η). Viết vòng lặp là việc của bài 6 nên ở đây không có code mẫu.

### 4.2. Learning rate và vì sao cần chuẩn hoá

Đọc ở `theory.md`. Sau khi làm xong bài 6, bạn kiểm lại bảng η bằng hàm của mình: đứng ở thư mục gốc repo, mở console R, `source("00_foundations/exercises.R")`, rồi

- `out <- gradient_descent(function(x) c(2 * x[1], 20 * x[2]), c(1, 1), lr = 0.05, n_iters = 10)`
- `out$x[1]^2 + 10 * out$x[2]^2` phải ra khoảng 0.1216.

### 4.3. Quy ước bài 6: history gồm x₀ và phải lưu bản sao

Bên R, bài 6 trả `list(x = <vector cuối>, history = <list>)`. `history` là **list** gồm `n_iters + 1` vector, `history[[1]]` là `x0` (chỉ số R đếm từ 1, nên vị trí sau bước t nằm ở `history[[t + 1]]`).

Bẫy bí danh của Python **không có** với vector R: cất một vector vào list rồi sửa biến gốc, phần đã cất không đổi. Không cần `.copy()`.

```r
pos <- c(0, 0)
saved <- list(pos)       # cất giá trị hiện tại vào list
pos[1] <- 99             # sửa pos sau khi đã cất
print(pos)
print(saved[[1]])        # vẫn là giá trị lúc cất
# Kết quả:
# [1] 99  0
# [1] 0 0
```

R lại có bẫy khác: `c(list_cũ, vector)` thêm **từng số** của vector thành một phần tử riêng. Muốn thêm cả vector thành một phần tử thì bọc nó trong `list()`.

```r
h <- list(c(0, 0))
wrong <- c(h, c(1, 2))
right <- c(h, list(c(1, 2)))
print(length(wrong))
print(length(right))
print(right[[2]])
# Kết quả:
# [1] 3
# [1] 2
# [1] 1 2
```

Cũng có thể tạo sẵn list đủ chỗ bằng `vector("list", k)` rồi ghi từng ô bằng `[[ ]]`.

### 4.4. Batch, SGD và mini-batch

Phần này chỉ có khái niệm, đọc ở `theory.md`.

### 4.5. Momentum và Adam (khái niệm)

Phần này chỉ có khái niệm, đọc ở `theory.md`.

## 5. Xác suất & thống kê tối thiểu

### 5.1. Kỳ vọng, phương sai, hiệp phương sai

`var`, `sd`, `cov` của R chia cho **n − 1**; không có tham số `ddof`. Muốn bản chia n thì đổi: nhân phương sai hay hiệp phương sai với `(n − 1)/n`, nhân độ lệch chuẩn với `√((n − 1)/n)`. Cách đổi này cần n ≥ 2 (n = 1 thì `var`, `sd` trả `NA`). `cbind(a, b)` ghép hai vector thành ma trận hai cột. `cor` cho hệ số tương quan, không phụ thuộc cách chia.

```r
u <- c(2, 4, 4, 4, 5, 5, 7, 9)
n <- length(u)
print(mean(u))
print(var(u))                      # chia n - 1
print(var(u) * (n - 1) / n)        # chia n

a <- c(1, 2, 3, 4)
b <- c(2, 3, 5, 6)
print(cov(a, b))                   # chia n - 1
print(cov(a, b) * 3 / 4)           # chia n (ở đây n = 4)
print(cov(cbind(a, b)) * 3 / 4)    # ma trận C
print(cor(a, b))
# Kết quả:
# [1] 5
# [1] 4.571429
# [1] 4
# [1] 2.333333
# [1] 1.75
#      a    b
# a 1.25 1.75
# b 1.75 2.50
# [1] 0.9899495
```

### 5.2. Xác suất có điều kiện và định lý Bayes

Phần này không cần hàm mới: các phép tính ở `theory.md` gõ thẳng được trong console R.

### 5.3. Các phân phối hay gặp

**One-hot (bài 3).** Bên R, nhãn là số nguyên `1..K`, hàng i có số 1 ở cột `y[i]`. Ví dụ K = 4 của `theory.md` viết bằng nhãn R là `y = c(2, 4, 1)` và cho đúng các hàng đã nêu ở đó. Công cụ để điền đúng ô mà không cần vòng lặp: chỉ số ma trận (mục 6.3).

**Gauss.** `dnorm(x, mean, sd)` là mật độ một chiều. Đối số thứ ba là **độ lệch chuẩn**, không phải phương sai. `dnorm(..., log = TRUE)` cho log-mật độ.

```r
print(dnorm(0, mean = 0, sd = 1))
print(dnorm(1, mean = 0, sd = 1))
print(dnorm(0, mean = 0, sd = sqrt(0.01)))    # phương sai 0.01
# Kết quả:
# [1] 0.3989423
# [1] 0.2419707
# [1] 3.989423
```

Base R không có sẵn mật độ Gauss nhiều chiều. `solve(Cm, gap)` thay cho `C⁻¹(x − μ)`; `determinant(Cm)` trả log của |định thức| trong `$modulus` và dấu trong `$sign` (như `np.linalg.slogdet`). `diag(c(2, 0.5))` tạo ma trận đường chéo. `pi` là số π.

```r
mu <- c(0, 0)
Cm <- diag(c(2, 0.5))
x <- c(1, 1)
gap <- x - mu
maha <- sum(gap * solve(Cm, gap))             # khoảng cách Mahalanobis bình phương
logdet <- as.numeric(determinant(Cm)$modulus)
log_density <- -log(2 * pi) - 0.5 * logdet - 0.5 * maha     # d = 2
print(maha)
print(exp(log_density))
# Kết quả:
# [1] 2.5
# [1] 0.04559865
```

Đừng đặt tên ma trận là `C`: R đã có hàm tên `C`, đặt trùng dễ gây nhầm.

### 5.4. Ước lượng hợp lý cực đại (MLE)

`σ̂²` của MLE chia n, tức không phải `var()` trần (mục 5.1). Tích nhiều số nhỏ bị làm tròn về 0, còn tổng các log thì không; `prod` nhân mọi phần tử, `rep(v, k)` lặp v đúng k lần.

```r
p <- rep(0.1, 400)
print(prod(p))
print(sum(log(p)))
# Kết quả:
# [1] 0
# [1] -921.034
```

### 5.5. Softmax (bài 4)

Tràn số trong R cũng như NumPy, và R **không cảnh báo**:

```r
print(exp(1000))
print(exp(1000) / exp(1000))
print(exp(-1000))
# Kết quả:
# [1] Inf
# [1] NaN
# [1] 0
```

Cách chữa (trừ max) ở `theory.md`. Bài 4 nhận ma trận Z `n × K` và trả ma trận cùng `dim`, xử lý **từng hàng**. R không có `keepdims`; cách làm phép tính theo hàng xem mục 6.1 và 6.2. Muốn thử một mẫu duy nhất, đưa vào dạng ma trận một hàng: `matrix(z, nrow = 1)`.

### 5.6. Log-sum-exp

Tính thẳng cũng hỏng theo hai hướng:

```r
print(log(sum(exp(c(1000, 1001)))))
print(log(sum(exp(c(-1000, -1001)))))
# Kết quả:
# [1] Inf
# [1] -Inf
```

Công thức ổn định ở `theory.md`.

## 6. R cần thuộc

### 6.1. Mảng, shape, axis, keepdims

**Kích thước.** Với ma trận X: `dim(X)` cho `c(số hàng, số cột)`, `nrow(X)`, `ncol(X)`, còn `length(X)` là **tổng số ô** (`len(X)` của NumPy là số hàng, khác hẳn). Vector thường không có `dim`: `nrow` của nó là `NULL`.

```r
X <- matrix(1:6, nrow = 3)
print(dim(X))
print(nrow(X))
print(length(X))
v <- c(1, 2, 3)
print(dim(v))
print(nrow(v))
# Kết quả:
# [1] 3 2
# [1] 3
# [1] 6
# NULL
# NULL
```

**Gộp theo chiều.** `colSums`, `colMeans` cho mỗi **cột** một số; `rowSums`, `rowMeans` cho mỗi **hàng** một số. Với phép gộp khác, `apply(X, MARGIN, f)` gọi hàm f trên từng hàng (`MARGIN = 1`) hoặc từng cột (`MARGIN = 2`).

| Muốn mỗi... một kết quả | NumPy | R |
|---|---|---|
| cột (vector dài d) | `axis=0` | `colSums`, `colMeans`, `apply(X, 2, f)` |
| hàng (vector dài n) | `axis=1` | `rowSums`, `rowMeans`, `apply(X, 1, f)` |

Chú ý ngược nhau: `axis` của NumPy là chiều **bị gộp mất**, `MARGIN` của R là chiều **được giữ lại**.

`sweep(X, MARGIN, v)` trừ khỏi mỗi hàng (`MARGIN = 1`) hoặc mỗi cột (`MARGIN = 2`) một số tương ứng trong v. `which.max` cho vị trí phần tử lớn nhất (nếu có nhiều phần tử cùng lớn nhất thì lấy vị trí đầu).

```r
M <- matrix(c(1, 2, 3,
              4, 5, 9), nrow = 2, byrow = TRUE)
print(colSums(M))
print(rowSums(M))
row_max <- apply(M, 1, max)       # vector dài 2, không phải ma trận (2, 1)
print(row_max)
print(sweep(M, 1, row_max))       # mỗi hàng trừ max của chính nó
print(apply(M, 1, which.max))     # đếm từ 1
# Kết quả:
# [1]  5  7 12
# [1]  6 18
# [1] 3 9
#      [,1] [,2] [,3]
# [1,]   -2   -1    0
# [2,]   -5   -4    0
# [1] 3 3
```

**Không có `keepdims`.** Kết quả gộp là vector thường. Cần đúng dạng cột hay hàng thì `matrix(v, ncol = 1)` (`u[:, None]`) hay `matrix(v, nrow = 1)` (`u[None, :]`). Trải ma trận thành vector: `as.vector(M)` đọc **dọc từng cột**; muốn đọc theo hàng như `.ravel()` của NumPy thì `as.vector(t(M))`.

**Bẫy của `apply`.** Khi `MARGIN = 1` và f trả về một vector dài k > 1, `apply` xếp kết quả của mỗi hàng thành một **cột**: ma trận ra bị chuyển vị so với cái bạn chờ.

```r
M <- matrix(c(1, 2, 3,
              4, 5, 9), nrow = 2, byrow = TRUE)
out <- apply(M, 1, function(r) r * 10)
print(dim(M))
print(dim(out))
print(as.vector(M))
print(as.vector(t(M)))
# Kết quả:
# [1] 2 3
# [1] 3 2
# [1] 1 4 2 5 3 9
# [1] 1 2 3 4 5 9
```

### 6.2. Broadcasting

R không có broadcasting kiểu NumPy. Thay vào đó là **tái sử dụng vector**: khi làm phép tính theo phần tử giữa ma trận và vector ngắn hơn, R trải ma trận thành một dãy **dọc từng cột**, rồi lặp lại vector cho đủ độ dài.

Hệ quả với ma trận X `n × d` và vector v:

- v dài **n** (số hàng): hàng i được ghép với `v[i]`. Đây là phép tính theo hàng.
- v dài **d** (số cột), muốn tính theo cột: **không** viết `X - v`. Viết `sweep(X, 2, v)`; phép khác thì thêm đối số thứ tư, như `sweep(X, 2, v, "/")`.

`X - colMeans(X)` là bẫy nặng nhất: số ô `n × d` luôn chia hết cho d nên R không cảnh báo. Khi X có từ 2 hàng và 2 cột trở lên và các mean cột không bằng nhau hết, kết quả có ô sai. (Bản NumPy `X - X.mean(axis=0)` thì đúng.)

```r
X <- matrix(c(1, 10,
              3, 30,
              5, 50), nrow = 3, byrow = TRUE)
print(colMeans(X))
print(sweep(X, 2, colMeans(X)))   # đúng: mỗi cột trừ mean của cột đó
print(X - colMeans(X))            # SAI, không có cảnh báo
# Kết quả:
# [1]  3 30
#      [,1] [,2]
# [1,]   -2  -20
# [2,]    0    0
# [3,]    2   20
#      [,1] [,2]
# [1,]   -2  -20
# [2,]  -27   27
# [3,]    2   20
```

Ghép một cột với một hàng (mọi cặp): `outer(u, v, "+")` cho ma trận có ô `[i, j] = u[i] + v[j]`.

```r
col <- c(0, 10, 20)
row <- c(1, 2)
print(outer(col, row, "+"))
# Kết quả:
#      [,1] [,2]
# [1,]    1    2
# [2,]   11   12
# [3,]   21   22
```

| Cần làm | NumPy | R |
|---|---|---|
| `(n, d)` với số theo cột, dài d | `X - v` | `sweep(X, 2, v)` |
| `(n, d)` với số theo hàng, dài n | `X - v[:, None]` | `X - v` hoặc `sweep(X, 1, v)` |
| mọi cặp của vector dài m và dài n | `(m, 1) + (1, n)` | `outer(u, v, "+")` |

Bẫy `(n, 1) − (n,)` ra `(n, n)` của NumPy không có trong R: ở đây kết quả vẫn là `n × 1`. Hai **ma trận** khác `dim` thì R dừng với lỗi. Hai vector (đều không rỗng) dài khác nhau thì R lặp vector ngắn, và chỉ cảnh báo khi độ dài lớn không chia hết cho độ dài nhỏ.

```r
y <- c(1, 2, 3)
print(dim(matrix(y, ncol = 1) - y))
print(c(1, 2, 3, 4) - c(1, 2))        # chia hết: lặp mà không báo gì
# Kết quả:
# [1] 3 1
# [1] 0 0 2 2
```

```r
# (cố tình lỗi: dòng đầu chỉ cảnh báo, dòng sau dừng hẳn)
print(c(1, 2, 3) + c(10, 20))
print(matrix(1:6, nrow = 2) + matrix(1:6, nrow = 3))
# Kết quả:
# [1] 11 22 13
# Warning message:
# In c(1, 2, 3) + c(10, 20) :
#   longer object length is not a multiple of shorter object length
# Error in matrix(1:6, nrow = 2) + matrix(1:6, nrow = 3) :
#   non-conformable arrays
# Calls: print
```

### 6.3. Indexing: slice, mặt nạ boolean, fancy indexing

**Đoạn liên tiếp và danh sách chỉ số.** Đều là đưa một vector chỉ số vào `[ ]`. Với ma trận, trước dấu phẩy là hàng, sau là cột; bỏ trống nghĩa là lấy hết. **Mặt nạ logic** là một vector `TRUE`/`FALSE`: giữ các vị trí `TRUE`. Mặt nạ chọn hàng phải dài đúng bằng số hàng; ngắn hơn thì R lặp lại nó mà không báo.

```r
M <- matrix(c(10, 11,
              20, 21,
              30, 31), nrow = 3, byrow = TRUE)
print(M[2:3, ])                  # hàng 2 và 3
print(M[c(3, 1, 3), ])           # hàng 3, 1, 3 đúng thứ tự đó
labels <- c(2, 1, 2)
print(labels == 2)
print(M[labels == 2, ])          # các hàng có nhãn 2

score <- c(8, NA, 6)
score[is.na(score)] <- 0         # gán qua mặt nạ
print(score)
print(ifelse(score > 5, "đạt", "chưa"))
# Kết quả:
#      [,1] [,2]
# [1,]   20   21
# [2,]   30   31
#      [,1] [,2]
# [1,]   30   31
# [2,]   10   11
# [3,]   30   31
# [1]  TRUE FALSE  TRUE
#      [,1] [,2]
# [1,]   10   11
# [2,]   30   31
# [1] 8 0 6
# [1] "đạt"  "chưa" "đạt"
```

`ifelse(cond, a, b)` (`np.where`) lấy a ở chỗ cond đúng, b ở chỗ sai. Kết quả **dài bằng `cond`**: nếu cond chỉ có một phần tử thì bạn chỉ được một phần tử.

**`drop = FALSE`.** Mặc định, nếu kết quả lấy từ ma trận có một chiều dài đúng 1 (một hàng hoặc một cột), R bỏ chiều đó và trả vector. Thêm `drop = FALSE` để giữ ma trận.

```r
M <- matrix(1:6, nrow = 3)
print(M[2, ])
print(dim(M[2, ]))
print(M[2, , drop = FALSE])
print(dim(M[M[, 1] > 99, , drop = FALSE]))    # không hàng nào: ma trận 0 hàng
# Kết quả:
# [1] 2 5
# NULL
#      [,1] [,2]
# [1,]    2    5
# [1] 0 2
```

**Chỉ số âm** là bỏ đi (`000_basics` mục 4.4). Bẫy: `-seq_len(k)` với k = 0 là `-integer(0)`, cũng là vector rỗng, nên chọn **không phần tử nào** thay vì giữ tất cả. Khi k có thể bằng 0, viết chỉ số dương tường minh hoặc xử lý riêng trường hợp đó.

```r
idx <- c(5, 2, 9, 7)
print(idx[-1])
print(idx[-c(1, 2)])
k <- 0
print(idx[-seq_len(k)])          # rỗng, không phải cả idx
if (k > 0) {
  rest <- idx[-seq_len(k)]
} else {
  rest <- idx
}
print(rest)
# Kết quả:
# [1] 2 9 7
# [1] 9 7
# numeric(0)
# [1] 5 2 9 7
```

**Chọn từng cặp ô (fancy indexing hai mảng).** Trong R, `M[rows, cols]` chọn cả **khối** hàng × cột. Muốn chọn từng cặp `(rows[t], cols[t])` thì đưa vào một ma trận chỉ số hai cột, tạo bằng `cbind(rows, cols)`. Gán qua cách này được; một ô bị chỉ tới nhiều lần thì lần cuối có hiệu lực.

```r
temp <- matrix(c(30, 25, 28, 33,
                 31, 24, 27, 35,
                 29, 26, 30, 32), nrow = 3, byrow = TRUE)
days <- c(1, 2, 3)
cities <- c(4, 1, 3)             # ngày 1 ở TP 4, ngày 2 ở TP 1, ngày 3 ở TP 3
print(temp[cbind(days, cities)])
print(dim(temp[days, cities]))   # khối, KHÁC hẳn

fixed <- temp                    # bản sao để sửa hai số đo ghi nhầm
fixed[cbind(c(1, 3), c(2, 4))] <- c(26, 34)
print(fixed)

labels <- c(3, 1, 3, 2, 3)
print(tabulate(labels))
print(seq_len(4))
# Kết quả:
# [1] 33 31 30
# [1] 3 3
#      [,1] [,2] [,3] [,4]
# [1,]   30   26   28   33
# [2,]   31   24   27   35
# [3,]   29   26   30   34
# [1] 1 1 3
# [1] 1 2 3 4
```

`tabulate(labels)` đếm số lần xuất hiện của 1, 2, …, tới giá trị lớn nhất (`np.bincount` đếm từ 0). Nó **bỏ qua** số 0 và số âm mà không báo. `np.arange(n)` bên R thường là `seq_len(n)`, đếm từ 1.

### 6.4. Chia cho 0 và `ddof`: NumPy khác pandas

Bên R, `sd` và `var` chia n − 1 (giống mặc định của pandas, thư viện bảng của Python mà `theory.md` nhắc tới), còn `.std()` của NumPy chia n. Ví dụ 2.0 và 2.138 trong `theory.md`:

```r
col <- c(2, 4, 4, 4, 5, 5, 7, 9)
n <- length(col)
print(sd(col))                       # chia n - 1
print(sd(col) * sqrt((n - 1) / n))   # chia n, giống col.std() của NumPy
# Kết quả:
# [1] 2.13809
# [1] 2
```

**Chia cho 0** trong R không dừng và không cảnh báo: `x / 0` là `Inf` hoặc `-Inf` khi x khác 0, `0 / 0` là `NaN`. Thay mẫu số 0 bằng giá trị an toàn **trước** khi chia:

```r
total <- c(4, 0, 2)
count <- c(2, 0, 1)
print(total / count)
safe <- ifelse(count == 0, 1, count)
print(total / safe)
print(c(1, -1, 0) / 0)
# Kết quả:
# [1]   2 NaN   2
# [1] 2 0 2
# [1]  Inf -Inf  NaN
```

**Cột "gần hằng số".** Số thực có sai số làm tròn, và kết quả chi tiết có thể khác giữa các loại máy. Trên Mac chip Apple với R 4.6.2, trung bình của ba số 0.1 tính bằng `colMeans` không đúng bằng 0.1:

```r
near_const <- matrix(0.1, nrow = 3, ncol = 1)
gap <- near_const[, 1] - colMeans(near_const)
print(gap)                     # đáng lẽ toàn 0
print(gap == 0)
print(gap / abs(gap))          # nhiễu làm tròn bị phóng thành -1
print(sd(near_const[, 1]))
# Kết quả:
# [1] -1.387779e-17 -1.387779e-17 -1.387779e-17
# [1] FALSE FALSE FALSE
# [1] -1 -1 -1
# [1] 0
```

Ba độ lệch bằng nhau nên độ lệch chuẩn chia n tính từ chúng cỡ 1e-17, và phép so `== 0` không bắt được. Ở ví dụ này `sd()` lại trả đúng 0 (cách tính bên trong khác); đừng dựa vào điều đó. Đề bài 1 chỉ yêu cầu xử lý std bằng đúng 0, giải thích ở `theory.md`.

### 6.5. Vector hoá

Phép tính trên cả vector hay ma trận (`+`, `*`, `exp`, `rowSums`, `%*%`, …) để R lặp bằng phần code máy viết sẵn bên trong nó, thường nhanh hơn nhiều so với vòng `for` viết bằng R trên từng phần tử, và code ngắn hơn. Ví dụ `ŷ = Xw`, hai cách:

```r
X <- matrix(c(1, 2,
              3, 4,
              5, 6), nrow = 3, byrow = TRUE)
w <- c(10, 1)

pred <- numeric(nrow(X))              # cách 1: vòng lặp qua từng mẫu
for (i in seq_len(nrow(X))) {
  pred[i] <- sum(X[i, ] * w)
}
print(pred)

print(drop(X %*% w))                  # cách 2: một phép nhân ma trận
# Kết quả:
# [1] 12 34 56
# [1] 12 34 56
```

`apply` và các hàm cùng họ (`sapply`, `lapply`, …) viết gọn hơn vòng lặp nhưng vẫn gọi hàm R của bạn lần lượt từng lượt, nên không phải vector hoá theo nghĩa này. Bài 7 cấm cả vòng lặp lẫn họ `apply`, và test kiểm điều đó.

### 6.6. View, bản sao và sửa tại chỗ

Với vector, ma trận và list (những kiểu đã học), R hành xử **như thể mỗi tên giữ một bản riêng** (R chép khi có sửa đổi):

- `b <- a` rồi sửa `a` thì `b` không đổi.
- Lấy một đoạn `a[2:3]` cho giá trị độc lập, không có "view".
- Hàm sửa tham số của nó chỉ đổi bản trong hàm; muốn người gọi thấy kết quả thì **trả về** và người gọi gán lại.

```r
a <- c(1, 2, 3, 4)
alias <- a
piece <- a[2:3]
a[2] <- 99
print(a[2])
print(alias[2])
print(piece[1])

shift_down <- function(v) {
  v <- v - 1          # chỉ đổi bản trong hàm
  v
}
original <- c(5, 6)
moved <- shift_down(original)
print(original)
print(moved)
# Kết quả:
# [1] 99
# [1] 2
# [1] 2
# [1] 5 6
# [1] 4 5
```

Vì thế bên R không cần `.copy()` hay `np.array(x, dtype=float)` để bảo vệ đầu vào.

### 6.7. Bảng tóm tắt

Khối tương đương khối tóm tắt của `theory.md`. Nhãn đã đổi sang `1..K`. Nó chỉ để tra cú pháp và không ghi kết quả; chạy bằng `Rscript` thì mỗi dòng đứng một mình sẽ tự in. `runif(k)` sinh k số ngẫu nhiên trong khoảng (0, 1); `table(y)` đếm số lần xuất hiện của từng giá trị.

```r
set.seed(0)
n <- 6
X <- matrix(rnorm(n * 3), nrow = n)
w <- c(1, -2, 0.5)
y <- c(1, 2, 2, 1, 3, 2)
labels <- y
P <- matrix(runif(n * 3), nrow = n)
Z <- matrix(rnorm(n * 3), nrow = n)
mask <- y == 2
idx <- c(1, 3, 5)
cond <- X[, 1] > 0
a <- rep(1, n)
b <- rep(0, n)

dim(X)
t(X)
X %*% w
colMeans(X)
apply(X, 2, sd) * sqrt((n - 1) / n)     # std từng cột, chia n
apply(P, 1, which.max)
tabulate(labels)
table(y)
X[mask, , drop = FALSE]
X[idx, , drop = FALSE]
ifelse(cond, a, b)
sweep(X, 2, colMeans(X))                # trừ theo cột
sweep(Z, 1, apply(Z, 1, max))           # trừ theo hàng
set.seed(0)
sample(n)
```

| NumPy | base R | Ghi chú |
|---|---|---|
| `X.shape` | `dim(X)` | `nrow(X)`, `ncol(X)` |
| `len(X)` với ma trận | `nrow(X)` | `length(X)` là tổng số ô |
| `np.zeros(d)` | `numeric(d)` | |
| `np.zeros((n, d))` | `matrix(0, nrow = n, ncol = d)` | |
| `np.eye(d)` | `diag(d)` | |
| `np.arange(n)` | `seq_len(n)` | R đếm từ 1; cần `0..n−1` thì `seq_len(n) - 1` |
| `X.T` | `t(X)` | |
| `A @ B`, `A * B` | `A %*% B`, `A * B` | |
| `np.sum(u**2)` | `sum(u^2)` | |
| `np.exp`, `np.log`, `np.sqrt` | `exp`, `log`, `sqrt` | |
| `X.sum(axis=0)`, `X.mean(axis=0)` | `colSums(X)`, `colMeans(X)` | |
| `X.sum(axis=1)` | `rowSums(X)` | |
| `X.max(axis=1)` | `apply(X, 1, max)` | |
| `X.std(axis=0)` | `apply(X, 2, sd) * sqrt((n - 1) / n)` | n = `nrow(X)`, cần n ≥ 2 |
| `np.argmax(P, axis=1)` | `apply(P, 1, which.max)` | đếm từ 1 |
| `X - X.mean(axis=0)` | `sweep(X, 2, colMeans(X))` | |
| `np.where(cond, a, b)` | `ifelse(cond, a, b)` | dài bằng `cond` |
| `np.maximum(v, 0)` | `pmax(v, 0)` | |
| `np.bincount(labels)` | `tabulate(labels)` | nhãn từ 1 |
| `np.unique(y, return_counts=True)` | `table(y)` | |
| `X[mask]`, `X[idx]` (lấy hàng) | `X[mask, , drop = FALSE]`, `X[idx, , drop = FALSE]` | |
| `M[rows, cols]` (từng cặp ô) | `M[cbind(rows, cols)]` | |
| `M[rows][:, cols]` (khối) | `M[rows, cols, drop = FALSE]` | |
| `u[:, None]`, `u[None, :]` | `matrix(u, ncol = 1)`, `matrix(u, nrow = 1)` | |
| `np.linalg.solve(M, v)` | `solve(M, v)` | |
| `np.linalg.matrix_rank(M)` | `qr(M)$rank` | thuật toán và ngưỡng khác |
| `np.linalg.eigh(M)` | `eigen(M, symmetric = TRUE)` | R xếp giảm dần |
| `np.linalg.slogdet(M)` | `determinant(M)` | `$sign`, `$modulus` |
| `rng = np.random.default_rng(seed)`, `rng.permutation(n)` | `set.seed(seed)`, `sample(n)` | số sinh ra khác nhau |
| `rng.normal(size=(n, d))` | `matrix(rnorm(n * d), nrow = n)` | |
| `rng.random((n, d))` | `matrix(runif(n * d), nrow = n)` | |
| `a.copy()` | không cần: `b <- a` | mục 6.6 |

---

## Lỗi hay gặp

Các lỗi ở bảng cùng tên trong `theory.md` vẫn đúng. Thêm các lỗi riêng của R:

| Lỗi | Chuyện gì xảy ra | Cách tránh |
|---|---|---|
| `X - colMeans(X)` | trừ sai ô, không cảnh báo | `sweep(X, 2, colMeans(X))` (mục 6.2) |
| Dùng `sd()`, `var()`, `scale()` khi cần chia n | số lệch đi một chút, dễ tưởng sai số làm tròn | đổi hệ số (mục 5.1) |
| `length(X)` để lấy số mẫu | ra số hàng × số cột | `nrow(X)` (mục 6.1) |
| `X[i]` để lấy hàng i | ra một ô | `X[i, ]` (mục 2.6) |
| Lấy một hàng/cột rồi dùng như ma trận | đã thành vector | `drop = FALSE` (mục 6.3) |
| `idx[-seq_len(k)]` khi k có thể bằng 0 | rỗng | chỉ số dương, hoặc xử lý riêng k = 0 (mục 6.3) |
| `*` khi cần nhân ma trận | nhân từng phần tử | `%*%` (mục 2.2) |
| Quên rằng `%*%` trả ma trận | được `n × 1` thay vì vector | `drop()` (mục 2.2) |
| `matrix(...)` không có `byrow = TRUE` khi chép số theo hàng | R điền theo cột | thêm `byrow = TRUE` |
| Nhầm `MARGIN` với `axis` | gộp sai chiều; ma trận vuông thì không lộ ra qua kích thước | 1 là hàng, 2 là cột (mục 6.1) |
| `apply(X, 1, f)` với f trả vector | kết quả bị chuyển vị | `t()` hoặc phép tính trên cả ma trận (mục 6.1) |
| `max(D, 0)` để kẹp | chỉ còn một số | `pmax(D, 0)` hoặc mặt nạ (mục 2.6) |
| `c(history, x)` | list nhận từng số của x | `c(history, list(x))` (mục 4.3) |
| Chỉ số hoặc nhãn bằng 0 | nhiều chỗ bị bỏ qua im lặng | nhãn và chỉ số từ 1 |
| `sample(v)` khi v chỉ có một số từ 1 trở lên | ra hoán vị của `1..v` | kiểm độ dài trước |

---

## Câu hỏi ôn tập

Câu hỏi và đáp án ở `theory.md`; chúng không phụ thuộc ngôn ngữ.

## Bài tính tay

Làm trên giấy theo `theory.md` trước. Sau khi đã viết xong bài tương ứng trong `exercises.R`, đứng ở thư mục gốc repo, mở console R, `source("00_foundations/exercises.R")` và dùng hàm của mình để kiểm:

| Bài tính tay | Lệnh kiểm | Cần hàm của bài |
|---|---|---|
| B1 (một bước GD) | `gradient_descent(function(p) c(2 * p[1] + 3 * p[2], 3 * p[1] + 2 * p[2]), c(1, 2), lr = 0.1, n_iters = 1)$x` | 6 |
| B3 | `softmax(matrix(c(1, 2, 3), nrow = 1))` | 4 |
| B4 | `standardize(matrix(c(1, 3, 5, 7), ncol = 1), matrix(9, ncol = 1))$X_test` | 1 |
| B5 | `pairwise_sq_distances(rbind(c(0, 0), c(1, 1)), rbind(c(1, 0), c(2, 2), c(0, 1)))` | 7 |

`rbind` ghép các vector thành các hàng của một ma trận.

## Bài tập lập trình (`exercises.R`)

| Bài | Hàm | Kỹ năng R | Đọc mục |
|---|---|---|---|
| 1 | `standardize(X_train, X_test)` | `sweep`, độ lệch chuẩn chia n | 1.4, 5.1, 6.1, 6.2, 6.4 |
| 2 | `train_test_split(X, y, test_size, seed)` | `set.seed`, `sample`, `drop = FALSE` | 1.2, 6.3 |
| 3 | `one_hot(y, n_classes)` | chỉ số ma trận | 5.3, 6.3 |
| 4 | `softmax(Z)` | ổn định số, phép tính theo hàng | 5.5, 6.1, 6.2 |
| 5 | `numerical_gradient(f, x)` | hàm làm đối số, vòng lặp theo thành phần | 3.2, 3.6, 6.6 |
| 6 | `gradient_descent(grad, x0, lr, n_iters)` | vòng lặp, list | 4.1, 4.2, 4.3, 6.6 |
| 7 | `pairwise_sq_distances(A, B)` | `rowSums`, `outer`, `%*%` | 2.1, 2.6, 6.1, 6.2, 6.5 |

Chú thích trên mỗi hàm trong `exercises.R` nói đủ đầu vào, kiểu trả về và gợi ý. Thứ tự, tên hàm giống bản Python.

**Khác với đề Python** (chú thích đề trong `exercises.py` và bảng ở `theory.md`):

| Chỗ | Python | R |
|---|---|---|
| Bài 1 trả về | cặp `(X_train_scaled, X_test_scaled)` | `list(X_train = , X_test = )` |
| Bài 2 trả về | `(X_train, X_test, y_train, y_test)` | `list(X_train = , X_test = , y_train = , y_test = )`; hai X luôn là ma trận, hai y là vector |
| Bài 2 xáo trộn | `np.random.default_rng(seed)`, `permutation` | `set.seed(seed)`, `sample(n)`; chia ra tập **khác** bản Python dù cùng seed |
| Bài 3 nhãn | `0..K-1` | `1..K` |
| Bài 5 trả về | mảng `(d,)` | vector thường độ dài d |
| Bài 6 trả về | `(x_cuối, history)` | `list(x = , history = )`; `history` là list, `history[[1]]` là `x0` |
| Bài 7 cấm | vòng lặp Python | `for`, `while`, `repeat` và họ `apply` |

**Cách chấm** (gõ trong Terminal, đứng ở thư mục gốc repo):

```bash
Rscript run.R 00              # chấm exercises.R của bạn
Rscript run.R 00 -v           # in thêm traceback khi FAIL
Rscript run.R 00 --solution   # chạy test trên bài giải mẫu solutions.R
```

`PASS` là qua mọi kiểm tra của test; `FAIL` kèm lý do; `TODO` là hàm còn nguyên dòng `stop(errorCondition("TODO", ...))`. Các bài độc lập, làm bài nào chấm được bài đó. Thử tay từng hàm: `source("00_foundations/exercises.R")` trong console R. Chỉ mở `solutions.R` sau khi đã tự thử ít nhất 30 phút hoặc test đã PASS.
