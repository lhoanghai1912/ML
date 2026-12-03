# 00b — Xử lý dữ liệu bảng: data.frame, EDA, tiền xử lý, Pipeline, chống leakage

File này là phần R đi kèm [`theory.md`](theory.md). Mở hai file cạnh nhau, đọc cùng số mục: khái niệm, công thức, ví dụ tính tay nằm ở `theory.md`; ở đây chỉ có cách viết bằng R và những chỗ R khác Python. Bạn không cần biết pandas; có thể bỏ qua các khối Python.

Mỗi khối R chạy độc lập: chép vào một file `.R` rồi gõ `Rscript ten_file.R`. Phần sau `# Kết quả:` là chữ in ra, đã chạy thật trên R 4.6.2. Chỉ dùng base R; khối tham khảo tidyverse ở cuối bài ghi rõ là không chạy.

## Học xong module này bạn làm được gì

- Các việc nêu ở mục cùng tên trong `theory.md`, bằng base R.
- Tạo, đọc, lọc một `data.frame`; biết kiểu của từng cột (`numeric`, `integer`, `character`, `logical`, `factor`) và cách R đánh dấu ô thiếu (`NA`).
- Tự viết bộ tiền xử lý (điền thiếu, chuẩn hoá, one-hot) thành một đối tượng S3 hai bước `fit` / `transform_data`, và dùng nó mà không để lọt thông tin của tập test.
- Làm hết 5 bài trong `exercises.R`.

## Cần biết trước

- `000_basics` (vector, chỉ số, named list, S3 ở mục 11) và `00_foundations/theory_r.md` (ma trận, `sweep`, `drop = FALSE`, `set.seed`, `sample`).

Từ của `theory.md` đọc bên R như sau:

| `theory.md` (pandas, scikit-learn) | Bên R (file này) |
|---|---|
| `DataFrame` | `data.frame` |
| `Series` (một cột) | vector thường (`df$age`) |
| `NaN`, `None` (ô thiếu) | `NA` (`NaN` cũng tính là thiếu) |
| `index` (nhãn hàng) | tên hàng, `rownames(df)` |
| `dtype` | `class(cot)`: `"numeric"`, `"integer"`, `"character"`, `"logical"`, `"factor"` |
| `.iloc[vi_tri]` | `df[vi_tri, ]` (số là vị trí) |
| `.loc[nhan]` | `df[c("nhan"), ]` (chuỗi là tên hàng) |

---

## 1. pandas cơ bản → `data.frame` của R

`data.frame` là bảng có sẵn trong R: một **list các cột cùng độ dài**, mỗi cột là một vector có kiểu riêng. Vì là list, `names(df)` cho tên cột, `df$age` hay `df[["age"]]` lấy một cột ra thành vector. Vì là bảng, nó có số hàng (`nrow`) và tên hàng (`rownames`).

```r
kh <- data.frame(
  age  = c(20, NA, 30, 40),          # NA là ô thiếu
  city = c("HN", "DN", NA, "HN"),
  vip  = c(TRUE, FALSE, TRUE, FALSE)
)
print(kh)
print(dim(kh))                       # số hàng, số cột
print(names(kh))
str(kh)                              # kiểu và vài giá trị đầu của từng cột
print(kh$age)                        # một cột là một vector
print(mean(kh$age, na.rm = TRUE))    # na.rm = TRUE: bỏ ô thiếu trước khi tính
# Kết quả:
#   age city   vip
# 1  20   HN  TRUE
# 2  NA   DN FALSE
# 3  30 <NA>  TRUE
# 4  40   HN FALSE
# [1] 4 3
# [1] "age"  "city" "vip" 
# 'data.frame':	4 obs. of  3 variables:
#  $ age : num  20 NA 30 40
#  $ city: chr  "HN" "DN" NA "HN"
#  $ vip : logi  TRUE FALSE TRUE FALSE
# [1] 20 NA 30 40
# [1] 30
```

Đọc file CSV bằng `read.csv("ten_file.csv")`. Ví dụ dưới dùng `text =` để khỏi cần file thật. Ô trống ở cột số thành `NA`, nhưng ở cột chữ thì thành chuỗi rỗng `""`, **không** phải `NA`. Thêm `na.strings = c("", "NA")` để ô trống cột chữ cũng là `NA` (giống `read_csv` của pandas):

```r
csv <- "age,city,zip
25,HN,007
,DN,042
31,,100"
a <- read.csv(text = csv)
print(a$age)
print(a$city)                        # ô trống là "" chứ không phải NA
print(a$zip)                         # mã "007" bị đọc thành số 7
b <- read.csv(text = csv, na.strings = c("", "NA"), colClasses = c(zip = "character"))
print(b$city)
print(b$zip)
# Kết quả:
# [1] 25 NA 31
# [1] "HN" "DN" ""  
# [1]   7  42 100
# [1] "HN" "DN" NA  
# [1] "007" "042" "100"
```

Đếm và gom nhóm (thay cho `value_counts`, `groupby`):

```r
df <- data.frame(city  = c("HN", "HN", "DN", "HCM", "HN", NA),
                 churn = c(1, 0, 1, 0, 0, 1),
                 age   = c(30, 41, 25, 52, 38, 29))
print(table(df$city, useNA = "ifany"))         # đếm từng giá trị, kể cả NA
print(prop.table(table(df$city)))              # tỉ lệ (table bỏ NA)
print(tapply(df$churn, df$city, mean))         # tỉ lệ rời bỏ theo thành phố
# Kết quả:
#
#   DN  HCM   HN <NA> 
#    1    1    3    1 
#
#  DN HCM  HN 
# 0.2 0.2 0.6 
#        DN       HCM        HN 
# 1.0000000 0.0000000 0.3333333 
```

`tapply(x, nhom, f)` chia `x` theo `nhom` rồi chạy `f` trên từng phần (bỏ qua hàng có `city` thiếu).

### 1.1. Chọn hàng theo nhãn và theo vị trí (bài 4)

| Cú pháp | Ý nghĩa |
|---|---|
| `df$age`, `df[["age"]]` | một cột (vector) |
| `df[c("age", "city")]` | nhiều cột (`data.frame`) |
| `df[c(3, 1), ]` | hàng theo **vị trí** 3 và 1 (giống `.iloc`) |
| `df[c("3", "1"), ]` | hàng theo **tên** "3" và "1" (giống `.loc`) |
| `df[df$age > 30, ]` | lọc theo điều kiện |

`df[i, ]` là hàng, `df[j]` là cột; số là vị trí, chuỗi là tên. Sau khi lọc, tên hàng giữ tên cũ, nên vị trí và tên không còn trùng nhau:

```r
df <- data.frame(age = c(30, 41, 25, 52), city = c("HN", "DN", "HN", "HCM"))
sub <- df[df$age > 28, ]
print(sub)
print(sub[2, ])              # hàng ở vị trí 2 của sub
print(sub["2", ])            # hàng có TÊN "2"
v <- c(a = 10, b = 20, c = 30)
print(v[c(3, 1)])            # vector có tên: tên đi theo phần tử
# Kết quả:
#   age city
# 1  30   HN
# 2  41   DN
# 4  52  HCM
#   age city
# 2  41   DN
#   age city
# 2  41   DN
#  c  a 
# 30 10 
```

Hai bẫy hay gặp khi lấy hàng:

```r
df <- data.frame(age = c(30, NA, 25), city = c("HN", "DN", "HCM"))
print(df[df$age > 28, ])                       # NA trong điều kiện tạo ra một hàng toàn NA
print(df[which(df$age > 28), ])                # which() chỉ giữ vị trí có TRUE
one <- df["age"]                               # data.frame chỉ có một cột
print(class(one[c(3, 1), ]))                   # R tự bỏ chiều: thành vector
print(class(one[c(3, 1), , drop = FALSE]))     # drop = FALSE giữ data.frame
# Kết quả:
#    age city
# 1   30   HN
# NA  NA <NA>
#   age city
# 1  30   HN
# [1] "numeric"
# [1] "data.frame"
```

`X[idx, , drop = FALSE]` viết giống hệt cho ma trận lẫn `data.frame` và luôn giữ dạng bảng, như `.iloc` (bài 4).

### 1.2. Kiểu dữ liệu và việc tách cột (bài 2)

`class(cot)` cho kiểu của một cột:

```r
print(class(c(1.5, 2)))            # số thực
print(class(c(1L, 2L)))            # số nguyên (chữ L)
print(class(c(1L, NA)))            # vẫn integer: R không đổi sang số thực như pandas
print(class(c("HN", "DN")))
print(class(c(TRUE, FALSE)))
print(class(factor(c("basic", "pro"))))
print(c(is.numeric(1L), is.numeric(TRUE), is.logical(TRUE)))
# Kết quả:
# [1] "numeric"
# [1] "integer"
# [1] "integer"
# [1] "character"
# [1] "logical"
# [1] "factor"
# [1]  TRUE FALSE  TRUE
```

- **Số**: `numeric` (số thực) và `integer`; `is.numeric()` trả `TRUE`. Khác pandas, cột integer có `NA` vẫn là integer.
- **Logical** (`TRUE`/`FALSE`): `is.numeric(TRUE)` là `FALSE`, nhưng phép tính coi `TRUE` là 1. Module này quy ước cột logical là cột **số** (như bool bên pandas), nên bài 2 kiểm `is.numeric(col) || is.logical(col)`.
- **Phân loại**: `character` và `factor`. Mã "007" là phân loại dù trông như số: đọc bằng `colClasses` để giữ số 0 đầu (mục 1).

**factor** là kiểu R dùng cho biến phân loại (như `category` bên pandas): lưu các giá trị khác nhau (**levels**) một lần, rồi mỗi ô là một mã số trỏ vào levels. Từ R 4.0, `data.frame()` và `read.csv()` để cột chữ là `character`; chỉ có factor khi bạn gọi `factor()`.

```r
f <- factor(c("pro", "basic", NA, "pro"), levels = c("basic", "pro", "vip"))
print(f)
print(levels(f))                   # có cả "vip" dù không xuất hiện
print(unique(f))                   # chỉ các giá trị có mặt (kèm NA)
print(as.character(f))
print(as.numeric(f))               # mã số bên trong, không phải giá trị
print(is.numeric(f))
# Kết quả:
# [1] pro   basic <NA>  pro  
# Levels: basic pro vip
# [1] "basic" "pro"   "vip"  
# [1] pro   basic <NA> 
# Levels: basic pro vip
# [1] "pro"   "basic" NA      "pro"  
# [1]  2  1 NA  2
# [1] FALSE
```

Ba điều cần nhớ: `nlevels` đếm cả level không xuất hiện; `as.numeric(factor)` cho mã chứ không cho giá trị (đổi qua `as.character` trước); `is.numeric(factor)` là `FALSE`, nên factor tự rơi vào nhóm phân loại.

## 2. EDA — phân tích khám phá

**Giá trị thiếu.** `is.na()` trả `TRUE` ở ô thiếu; nó bắt cả `NA` lẫn `NaN` (`0/0`), nhưng không bắt chuỗi rỗng `""`. Gọi trên cả `data.frame` thì được một bảng `TRUE`/`FALSE` cùng cỡ, nên `colSums`, `colMeans` cho số ô thiếu và tỉ lệ thiếu từng cột:

```r
df <- data.frame(age = c(20, NaN, 30, NA), city = c("HN", "", NA, "HN"))
print(is.na(df$age))
print(is.na(df$city))              # "" không phải ô thiếu
print(colSums(is.na(df)))          # như df.isna().sum()
print(colMeans(is.na(df)))         # như df.isna().mean(): tỉ lệ trong [0, 1]
x <- c(3, NA, 3, 5)
print(unique(x))                   # unique giữ lại NA như một giá trị
print(length(unique(x)))
# Kết quả:
# [1] FALSE  TRUE FALSE  TRUE
# [1] FALSE FALSE  TRUE FALSE
#  age city 
#    2    1 
#  age city 
# 0.50 0.25 
# [1]  3 NA  5
# [1] 3
```

`unique` coi `NA` là một giá trị; `nunique()` của pandas thì không.

**Phân phối và ngoại lai.** `summary(x)` cho min, Q1, median, mean, Q3, max. `quantile()` mặc định (`type = 7`) cho cùng kết quả với `Series.quantile` của pandas:

```r
x <- c(1, 3, 4, 5, 6, 7, 30)
print(summary(x))
q <- quantile(x, c(0.25, 0.75))
print(q)
iqr <- q[[2]] - q[[1]]
print(x[x < q[[1]] - 1.5 * iqr | x > q[[2]] + 1.5 * iqr])
# Kết quả:
#    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#     1.0     3.5     5.0     8.0     6.5    30.0 
# 25% 75% 
# 3.5 6.5 
# [1] 30
```

**Tương quan.** `cor(a, b)` là hệ số Pearson; `cor(df_so)` cho cả ma trận. Cột hằng số cho `NA` kèm cảnh báo (pandas cho NaN, không cảnh báo):

```r
print(cor(c(1, 2, 3, 4), c(2, 3, 5, 6)))
print(cor(c(1, 2, 3, 4), c(5, 5, 5, 5)))
# Kết quả:
# [1] 0.9899495
# [1] NA
# Warning message:
# In cor(c(1, 2, 3, 4), c(5, 5, 5, 5)) : the standard deviation is zero
```

**Mất cân bằng lớp.** `prop.table(table(y))` cho tỉ lệ từng lớp. `log1p(x)` là `ln(1 + x)`.

### 2.1. Tóm tắt từng cột thành một bảng (bài 1)

Với bảng `kh` ở mục 1, kết quả đúng của bài 1 trong R là:

```
         dtype n_missing pct_missing n_unique
age    numeric         1        0.25        3
city character         1        0.25        2
vip    logical         0        0.00        2
```

- `dtype` là `class(cot)[1]` (vài kiểu có nhiều class, ví dụ `c("POSIXct", "POSIXt")`). Đừng dùng `typeof`: factor ra `"integer"`.
- Tên kiểu khác pandas: `float64` → `numeric`, `int64` → `integer`, `object`/`str` → `character`, `bool` → `logical`, `category` → `factor`.
- `n_unique` không đếm ô thiếu; với factor chỉ đếm giá trị có mặt, không phải `nlevels`.
- Tên hàng (`rownames`) của kết quả là tên cột của bảng gốc.

Hai công cụ cho bài này. `vapply(df, f, kieu)` chạy `f` trên **từng cột** của `df` (vì `data.frame` là list các cột) và gom kết quả thành vector có tên là tên cột; `kieu` (`integer(1)`, `character(1)`...) bắt `f` trả đúng một giá trị kiểu đó. `data.frame(..., row.names = ten)` ghép các vector cùng độ dài thành bảng và đặt tên hàng:

```r
df <- data.frame(a = c(1, 5, 2), b = c(10, 30, 20))
mx <- vapply(df, max, numeric(1))
print(mx)
out <- data.frame(max = mx, double_max = 2 * mx, row.names = names(df))
print(out)
print(rownames(out))
# Kết quả:
#  a  b 
#  5 30 
#   max double_max
# a   5         10
# b  30         60
# [1] "a" "b"
```

R không sửa đối số tại chỗ, nên yêu cầu "không sửa `df`" của bài 1 tự đúng.

## 3. Tiền xử lý

Bảng các bước ở `theory.md` vẫn đúng. Bên R không có `SimpleImputer`, `StandardScaler`, `OneHotEncoder`; bài 3 tự viết chúng bằng vài công cụ dưới đây.

**One-hot.** `outer(x, lev, "==")` so mỗi phần tử của `x` với mỗi giá trị trong `lev`, cho ma trận `TRUE`/`FALSE`; nhân 1 để thành 0/1. Giá trị lạ cho cả hàng bằng 0, như `handle_unknown="ignore"`:

```r
lev <- c("DN", "HN")                        # các giá trị thấy lúc fit, đã sắp xếp
x <- c("HN", "Hue", "DN")                   # "Hue" chưa từng gặp
M <- outer(x, lev, "==") * 1
colnames(M) <- paste0("city_", lev)
print(M)
# Kết quả:
#      city_DN city_HN
# [1,]       0       1
# [2,]       0       0
# [3,]       1       0
```

Base R có `model.matrix(~ city - 1, data = df)` cũng tạo one-hot, nhưng nó bỏ hàng có `NA` và không bỏ qua được giá trị lạ ở dữ liệu mới, nên bài 3 không dùng nó.

**Thứ tự sắp xếp.** scikit-learn sắp các giá trị theo mã ký tự: chữ hoa trước chữ thường. `sort()` của R mặc định sắp theo ngôn ngữ cài trên máy, có thể khác; `sort(x, method = "radix")` luôn sắp theo mã ký tự như scikit-learn:

```r
x <- c("hue", "HN", "an", "DN")
print(sort(x))                       # theo ngôn ngữ của máy (kết quả có thể khác máy bạn)
print(sort(x, method = "radix"))     # theo mã ký tự, như sklearn
# Kết quả:
# [1] "an"  "DN"  "HN"  "hue"
# [1] "DN"  "HN"  "an"  "hue"
```

Dữ liệu test không có chỗ hai cách này khác nhau.

### 3.1. Điền thiếu: học từ train

Median bỏ qua ô thiếu bằng `na.rm = TRUE`. Giá trị hay gặp nhất: `table()` đếm từng giá trị (bỏ `NA`, tên đã sắp xếp), `which.max()` cho vị trí lớn nhất **đầu tiên**, nên khi hoà sẽ ra giá trị đứng đầu khi sắp xếp, giống `SimpleImputer(strategy="most_frequent")`. Điền bằng phép gán có điều kiện `x[is.na(x)] <- gia_tri`:

```r
x <- c(2, NA, 4, 10, NA)
print(median(x))                     # có NA thì kết quả là NA
print(median(x, na.rm = TRUE))
x[is.na(x)] <- median(x, na.rm = TRUE)
print(x)
city <- c("HN", "DN", NA, "DN", "HN")
tb <- table(city)
print(tb)
print(which.max(tb))                 # HN và DN hoà 2 lần: lấy vị trí đầu
print(names(tb)[which.max(tb)])
# Kết quả:
# [1] NA
# [1] 4
# [1]  2  4  4 10  4
# city
# DN HN 
#  2  2 
# DN 
#  1 
# [1] "DN"
```

Phần đầu khối là bước điền thiếu của bài tính tay B1.

### 3.2. Chuẩn hoá: std chia n

`sd()`, `var()` và `scale()` của R chia n − 1 (như `Series.std()` của pandas), còn `StandardScaler` chia n. Tự tính std chia n bằng `sqrt(mean((x - mean(x))^2))`:

```r
x <- c(2, 4, 6, 8)
s_n <- sqrt(mean((x - mean(x))^2))
print(s_n)                           # chia n, như StandardScaler
print(sd(x))                         # chia n - 1
print((x - mean(x)) / s_n)
print(as.vector(scale(x)))           # scale() cũng chia n - 1: khác
# Kết quả:
# [1] 2.236068
# [1] 2.581989
# [1] -1.3416408 -0.4472136  0.4472136  1.3416408
# [1] -1.1618950 -0.3872983  0.3872983  1.1618950
```

Cột hằng số trên train có std = 0; `StandardScaler` thay mẫu số bằng 1 để không chia cho 0. R chia cho 0 ra `NaN` hoặc `Inf`, không báo lỗi.

## 4. Pipeline và ColumnTransformer

Base R không có `Pipeline`, `ColumnTransformer`. Bài 3 tự viết `ColumnTransformer` thành một **đối tượng S3** (xem `000_basics` mục 11) theo kiểu hai bước; bài 5 ghép nó với mô hình bằng một hàm.

Để thấy kiểu hai bước, đây là một bộ điền thiếu cho **một** vector số bằng **mean** (bài 3 làm cho nhiều cột, dùng median, thêm chuẩn hoá và one-hot):

```r
fit <- function(object, ...) UseMethod("fit")
transform_data <- function(object, ...) UseMethod("transform_data")

MeanImputer <- function() structure(list(mean_ = NULL), class = "MeanImputer")

fit.MeanImputer <- function(object, x, ...) {
  object$mean_ <- mean(x, na.rm = TRUE)    # học từ dữ liệu fit
  object                                   # trả bản đã fit
}

transform_data.MeanImputer <- function(object, x, ...) {
  x[is.na(x)] <- object$mean_              # chỉ dùng thứ đã học
  x
}

imp <- MeanImputer()
imp <- fit(imp, c(1, NA, 3))               # phải gán lại vào imp
print(imp$mean_)
print(transform_data(imp, c(NA, 10, NA)))  # dữ liệu mới: điền bằng mean của dữ liệu fit
# Kết quả:
# [1] 2
# [1]  2 10  2
```

Generic tên `transform_data` vì base R đã có hàm `transform`; `predict` dùng luôn generic có sẵn.

### 4.1. fit, transform, predict

Như scikit-learn, thứ học được cất vào phần tử có tên kết thúc bằng `_` (`mean_` ở trên; bài 3 dùng `medians_`, `means_`, `scales_`, `modes_`, `categories_`). Khác Python: `fit` của R **không sửa đối tượng tại chỗ**, nó trả về bản mới. Quên gán lại là lỗi hay gặp nhất của người quen Python: `fit(imp, x)` đứng một mình chỉ in kết quả rồi bỏ đi, `imp` vẫn chưa fit (ở khối trên, bỏ chữ `imp <- ` rồi chạy lại: `imp$mean_` là `NULL`).

### 4.2. ColumnTransformer: cột nào đi đâu (bài 3)

Quy ước bài 3, giống `theory.md`: đầu ra là ma trận số, các cột số trước (theo thứ tự `num_cols`), rồi các cột one-hot (theo thứ tự `cat_cols`, trong mỗi cột gốc theo thứ tự đã sắp xếp của giá trị). Cột không khai báo bị bỏ. Danh sách rỗng `character(0)` hợp lệ.

Danh sách rỗng cần chú ý vài chỗ trong R:

```r
for (col in character(0)) print("không bao giờ chạy")   # vòng lặp chạy 0 lần
print(do.call(cbind, list()))                            # ghép 0 khối: NULL, không phải ma trận
start <- matrix(numeric(0), nrow = 3, ncol = 0)          # ma trận 3 x 0
print(dim(start))
print(dim(cbind(start, c(1, 2, 3))))
# Kết quả:
# NULL
# [1] 3 0
# [1] 3 1
```

`do.call(cbind, ds)` gọi `cbind(ds[[1]], ds[[2]], ...)`: ghép một số khối chưa biết trước. Khối đầu `n × 0` giữ cho kết quả luôn có `n` hàng.

Đầu ra phải là `matrix` số, không phải `data.frame`. Base R không có ma trận thưa, nên không có chuyện `sparse_output`.

### 4.3. Ví dụ số: một preprocessor chạy trọn

Cùng ví dụ ở `theory.md`: train là `kh` (mục 1), `num_cols = "age"`, `cat_cols = "city"`, test có hai khách `(50, "Hue")` và `(NA, NA)`. Sau khi làm xong bài 3, trong console ở gốc repo:

```r
source("00b_data_handling/exercises.R")
kh <- data.frame(age = c(20, NA, 30, 40), city = c("HN", "DN", NA, "HN"), vip = c(TRUE, FALSE, TRUE, FALSE))
te <- data.frame(age = c(50, NA), city = c("Hue", NA))
prep <- fit(build_preprocessor("age", "city"), kh)
rbind(transform_data(prep, kh), transform_data(prep, te))
```

phải ra (tên cột tuỳ bạn đặt; số thì phải đúng):

```
             age city_DN city_HN
[1,] -1.41421356       0       1
[2,]  0.00000000       1       0
[3,]  0.00000000       0       1
[4,]  1.41421356       0       1
[5,]  2.82842712       0       0
[6,]  0.00000000       0       1
```

### 4.4. Chấm điểm bằng Pipeline (bài 5)

Bài 5 nhận một mô hình **chưa fit** bất kỳ có method `fit(model, Z, y)` và `predict(model, Z)`. Test đưa vào hồi quy logistic (`glm`), 1 láng giềng gần nhất và một mô hình "gián điệp" ghi lại ma trận nó nhận để bắt leakage. Hàm của bạn chỉ gọi `fit` và `predict`, như `Pipeline`.

Accuracy trong R là `mean(y_pred == y)`: `TRUE` tính là 1, `FALSE` là 0.

## 5. Data leakage

Khái niệm ở `theory.md`. Bài tính tay B2 bằng R: chuẩn hoá điểm test `x = 10` bằng thống kê của train và bằng thống kê của cả bốn điểm:

```r
std_n <- function(v) sqrt(mean((v - mean(v))^2))
train <- c(1, 2, 3)
test  <- 10
print((test - mean(train)) / std_n(train))                     # ĐÚNG: chỉ học từ train
all <- c(train, test)
print((test - mean(all)) / std_n(all))                         # SAI: đã thấy test
# Kết quả:
# [1] 9.797959
# [1] 1.697056
```

Fit trên cả test làm điểm test trông "bình thường" (1.70 thay vì 9.80). Trong bài 5: không `fit` gì trên `X_te` hay trên `rbind(X_tr, X_te)`.

## 6. Chia stratified

Các công cụ R cho bài 4, minh hoạ trên dữ liệu không liên quan tới chia tập:

```r
temp <- c(24, 33, 35, 28, 23, 31)                # nhiệt độ sáu ngày
print(which(temp > 30))                          # vị trí (đếm từ 1) các ngày trên 30 độ
lop <- c("b", "a", "b", "c", "a")
print(sort(unique(lop)))                         # các giá trị khác nhau, đã sắp xếp
set.seed(7)                                      # cùng seed thì chạy lại cùng kết quả
names <- c("An", "Bình", "Chi", "Dũng")
print(names[sample.int(length(names))])          # xáo bằng một hoán vị của 1..4
print(setdiff(1:6, c(2, 5)))                     # các phần tử của 1:6 không có trong c(2, 5)
print(round(c(0.5, 1.5, 2.5, 3.5)))              # tròn nửa về số chẵn, như Python
# Kết quả:
# [1] 2 3 6
# [1] "a" "b" "c"
# [1] "Bình" "Chi"  "An"   "Dũng"
# [1] 1 3 4 6
# [1] 0 2 2 4
```

`set.seed(seed)` đặt lại bộ sinh số ngẫu nhiên của **cả phiên R**; gọi một lần ở đầu hàm. Cùng seed, R và NumPy cho dãy số khác nhau, nên bài 4 bản R chia ra tập khác bản Python; test chỉ kiểm tính chất (tỉ lệ lớp, không mất mẫu, cùng seed cùng kết quả).

Bẫy của `sample()`: khi đối số là **một số** k ≥ 1, `sample(k)` xáo `1..k` chứ không xáo vector `c(k)`. Lớp chỉ có một mẫu sẽ dính bẫy này:

```r
idx <- 12L                       # lớp chỉ có một mẫu, ở hàng 12
set.seed(0)
print(sample(idx))               # SAI: hoán vị của 1..12
print(idx[sample.int(length(idx))])
# Kết quả:
#  [1]  9  4  7  1  2  5  3  8  6 11 12 10
# [1] 12
```

`y[idx]` giữ tên của `y`, `X[idx, , drop = FALSE]` giữ tên hàng của `X`: test dùng chúng để kiểm `X` và `y` còn khớp nhau.

---

## Lỗi hay gặp

Các lỗi ở bảng cùng tên trong `theory.md` vẫn đúng. Thêm các lỗi riêng của R:

| Lỗi | Chuyện gì xảy ra | Cách tránh |
|---|---|---|
| `fit(prep, X_tr)` không gán lại | `prep` vẫn chưa fit | `prep <- fit(prep, X_tr)` (mục 4.1) |
| Đọc CSV không có `na.strings` | ô trống cột chữ thành `""`, không phải `NA` | `read.csv(..., na.strings = c("", "NA"))` (mục 1) |
| `length(unique(x))` để đếm như `nunique()` | đếm cả `NA` | bỏ ô thiếu trước (mục 2) |
| `nlevels(f)` để đếm giá trị của factor | đếm cả level không xuất hiện | đếm giá trị có mặt (mục 1.2) |
| `as.numeric(f)` với factor | ra mã số, không ra giá trị | `as.character(f)` trước (mục 1.2) |
| `sd()`, `scale()` khi cần std chia n | lệch một chút so với scikit-learn | `sqrt(mean((x - mean(x))^2))` (mục 3.2) |
| `df[df$age > 30, ]` khi `age` có `NA` | xuất hiện hàng toàn `NA` | `which()` (mục 1.1) |
| `df[idx, ]` với `data.frame` một cột | thành vector | `drop = FALSE` (mục 1.1) |
| `sample(idx)` khi `idx` có thể dài 1 | xáo `1..idx` | `idx[sample.int(length(idx))]` (mục 6) |
| `do.call(cbind, list())` | `NULL` thay vì ma trận | khối đầu `n × 0` (mục 4.2) |

## Câu hỏi ôn tập

Câu hỏi và đáp án ở `theory.md`; chúng không phụ thuộc ngôn ngữ.

## Bài tính tay

Làm trên giấy trước. Viết xong bài tương ứng thì ở gốc repo mở console R, `source("00b_data_handling/exercises.R")` rồi kiểm:

| Bài tính tay | Lệnh kiểm | Cần hàm của bài |
|---|---|---|
| B1 (thiếu, median, chuẩn hoá) | `d <- data.frame(income = c(2, NA, 4, 10, NA)); summarize_columns(d); transform_data(fit(build_preprocessor("income", character(0)), d), d)` | 1, 3 |
| B3 (mode, one-hot) | `d <- data.frame(city = c("HN", "HCM", "HN", NA, "DN")); p <- fit(build_preprocessor(character(0), "city"), d); transform_data(p, data.frame(city = c(NA, "Hue")))` | 3 |
| B4 (stratified) | `out <- stratified_split(matrix(1:200), rep(0:1, c(180, 20)), test_size = 0.25); table(out$y_test)` | 4 |

B2 không cần hàm của bài: khối code ở mục 5 đã tính.

## Bài tập lập trình (`exercises.R`)

| Bài | Hàm | Kỹ năng R | Đọc mục |
|---|---|---|---|
| 1 | `summarize_columns(df)` | `vapply` trên các cột, `is.na`, `class`, `data.frame(row.names = )` | 1, 2, 2.1 |
| 2 | `split_columns(df)` | `is.numeric`, `is.logical`, factor, chỉ số logical | 1.2 |
| 3 | `build_preprocessor`, `fit.ColumnTransformer`, `transform_data.ColumnTransformer` | S3 hai bước, `median`, `table`, `outer`, `do.call(cbind, )` | 3, 3.1, 3.2, 4, 4.1, 4.2, 4.3 |
| 4 | `stratified_split(X, y, test_size, seed)` | `which`, `set.seed`, `sample.int`, `drop = FALSE` | 1.1, 6 |
| 5 | `make_pipeline_and_score(model, X_tr, y_tr, X_te, y_te, num_cols, cat_cols)` | gọi generic `fit`, `predict`; chống leakage | 4.4, 5 |

Chú thích trên mỗi hàm trong `exercises.R` nói đủ đầu vào, kiểu trả về và gợi ý; generic `fit`, `transform_data` cho sẵn.

**Khác với đề Python** (chú thích đề trong `exercises.py` và bảng ở `theory.md`):

| Chỗ | Python | R |
|---|---|---|
| Đầu vào bảng | `pd.DataFrame` | `data.frame`; ô thiếu là `NA` |
| Bài 1 `dtype` | `str(df[c].dtype)`: `float64`, `object`, `bool`, `category` | `class(col)[1]`: `numeric`, `character`, `logical`, `factor` |
| Bài 1 trả về | `DataFrame`, index là tên cột | `data.frame`, `rownames` là tên cột |
| Bài 2 trả về | `(num_cols, cat_cols)` | `list(num_cols = , cat_cols = )` |
| Bài 2 cột số | `is_numeric_dtype` (gồm bool) | `is.numeric(x) \|\| is.logical(x)` |
| Bài 3 | ghép các lớp có sẵn của sklearn | tự viết lớp S3 `ColumnTransformer`: `build_preprocessor`, `fit` (phải gán lại), `transform_data` |
| Bài 3 đầu ra | mảng NumPy dense (`sparse_output=False`) | `matrix` số; R không có ma trận thưa, nên test "đầu ra dense" chỉ kiểm `num_cols` rỗng, ma trận số, thứ tự cột |
| Bài 4 xáo trộn | `np.random.default_rng(seed)` | `set.seed(seed)`, `sample.int`; chia ra tập khác bản Python dù cùng seed |
| Bài 4 trả về | `(X_tr, X_te, y_tr, y_te)`, giữ `DataFrame`/`Series` | `list(X_train = , X_test = , y_train = , y_test = )`; giữ ma trận/`data.frame`, giữ tên của `y` |
| Bài 5 mô hình trong test | `LogisticRegression`, `DecisionTreeClassifier`, `Spy` | `Glm00b` (`glm`), `OneNN00b` (1-NN), `Spy00b`, viết trong `test.R`; trả một số `double` |

**Cách chấm** (gõ trong Terminal, đứng ở thư mục gốc repo):

```bash
Rscript run.R 00b              # chấm exercises.R của bạn
Rscript run.R 00b -v           # in thêm traceback khi FAIL
Rscript run.R 00b --solution   # chạy test trên bài giải mẫu solutions.R
```

`TODO` là hàm còn nguyên dòng `stop(...)`. `test_build_preprocessor_unfitted` chỉ cần `build_preprocessor`; các test bài 3 khác cần cả `fit` và `transform_data`; bài 5 cần bài 3. Chỉ mở `solutions.R` sau khi đã tự thử ít nhất 30 phút hoặc test đã PASS.

## Dùng thử scikit-learn: bên R là gì

Người dùng R thường dùng hai bộ gói ngoài: **tidyverse** (`readr`, `dplyr`, `tidyr`) cho bảng và **tidymodels** (`rsample`, `recipes`, `workflows`) cho tiền xử lý và mô hình như `Pipeline`. Bộ bài tập **không bắt cài** chúng; mục này chỉ giúp bạn đọc hiểu code R trên mạng.

Bảng so base R (dùng trong module) với tidyverse:

| Việc | Base R | tidyverse |
|---|---|---|
| Đọc CSV | `read.csv("f.csv", na.strings = c("", "NA"))` | `readr::read_csv("f.csv")` (ô trống tự thành `NA`) |
| Kiểu bảng | `data.frame` | `tibble` (một dạng `data.frame`, in gọn hơn, không bao giờ tự bỏ chiều) |
| Chọn cột | `df[c("age", "city")]` | `select(df, age, city)` |
| Lọc hàng | `df[which(df$age > 30), ]` | `filter(df, age > 30)` (tự bỏ hàng `NA`) |
| Gom nhóm | `aggregate(age ~ city, df, mean)`, `tapply` | `df \|> group_by(city) \|> summarise(age_tb = mean(age))` |
| Đếm giá trị | `table(df$city, useNA = "ifany")` | `count(df, city)` |
| Thiếu mỗi cột | `colSums(is.na(df))` | `summarise(df, across(everything(), ~ sum(is.na(.x))))` |
| Chia stratified | tự viết (bài 4) | `rsample::initial_split(df, prop = 0.8, strata = y)` |
| Tiền xử lý + mô hình | tự viết (bài 3, 5) | `recipes` + `workflows` (dưới đây) |

`|>` là toán tử "chuyển tiếp" có sẵn từ R 4.1: `x |> f(y)` nghĩa là `f(x, y)`.

Quy trình của mục cùng tên trong `theory.md`, viết bằng tidymodels để tham khảo (cần cài `tidymodels`; khối này **không chạy** trong bộ chấm và không có kết quả in sẵn):

```r
# Tham khảo, cần cài gói tidymodels: không chạy trong bộ chấm.
library(tidymodels)
split <- initial_split(df, prop = 0.8, strata = survived)
rec <- recipe(survived ~ pclass + age + sibsp + parch + fare + sex + embarked, data = training(split)) |>
  step_impute_median(all_numeric_predictors()) |>
  step_normalize(all_numeric_predictors()) |>          # chú ý: step_normalize chia n - 1
  step_impute_mode(all_nominal_predictors()) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE)
wf <- workflow() |> add_recipe(rec) |> add_model(logistic_reg())
fitted <- fit(wf, data = training(split))              # recipe chỉ học từ train
mean(predict(fitted, testing(split))$.pred_class == testing(split)$survived)
```

Ý tưởng giống bài 3 và bài 5: `recipe` là bộ tiền xử lý chưa fit, `fit` học trên train, `predict` chỉ biến đổi test bằng thứ đã học.
