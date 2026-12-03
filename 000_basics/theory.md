# 000 — Nhập môn: Python và R song song từ số 0

## Học xong module này bạn làm được gì

- Chạy file Python và R trong Terminal, chấm bài bằng `run.py` và `run.R`.
- Dùng biến, kiểu, phép toán, điều kiện, vòng lặp, hàm, dãy và bảng tra ở cả hai ngôn ngữ, biết chỗ chúng khác nhau.
- Đọc thông báo lỗi để tự sửa; đọc hiểu code ma trận và class của các module sau.
- Làm hết 9 bài trong `exercises.py` và `exercises.R`.

## Cần biết trước

Không cần biết lập trình. Cần máy đã cài Python 3 và R (xem `README.md`) và một trình soạn thảo chữ (ví dụ VS Code).

## Cách đọc file này

**Code** là các dòng lệnh viết cho máy chạy. Một file chứa code gọi là **chương trình** hay **script**. **Chạy** chương trình là bảo máy làm lần lượt các lệnh trong file, từ trên xuống.

Mỗi khái niệm có: giải thích, khối Python và khối R liền nhau, rồi chỗ khác nhau và bẫy. Phần sau `# Kết quả:` là chữ chương trình in ra (đã chạy thật); khối có `# (cố tình lỗi)` là ví dụ lỗi. Nên gõ lại thay vì chép.

---

## 1. Chạy chương trình

### 1.1. Terminal

**Terminal** là cửa sổ ra lệnh cho máy bằng chữ (trên Mac: Cmd + Space, gõ `Terminal`). Nó hiện một **dấu nhắc** (thường kết thúc bằng `%` hoặc `$`) để chờ bạn gõ lệnh; gõ xong bấm Enter. Terminal luôn đứng trong một **thư mục hiện tại**.

```bash
pwd                      # in thư mục hiện tại
ls                       # liệt kê file trong thư mục hiện tại
cd ~/Documents/Study/ML  # vào thư mục repo (để nơi khác thì đổi đường dẫn; ~ là thư mục nhà)
```

Phần sau `#` là **chú thích**: lời ghi cho người đọc, máy bỏ qua. "Thư mục gốc của repo" là thư mục chứa `README.md`, `run.py`, `run.R`; mọi lệnh chấm bài gõ khi đứng ở đó.

### 1.2. Chạy Python

Lệnh `python3` gọi **trình thông dịch** Python, chương trình đọc file `.py` và làm từng lệnh. Python dùng thêm **thư viện** (code viết sẵn, ví dụ NumPy). Để thư viện của dự án không lẫn với dự án khác, ta tạo một **venv**: thư mục `.venv` chứa một bản Python riêng cùng thư viện của nó. Làm như `README.md`:

```bash
python3 -m venv .venv            # tạo venv (một lần)
source .venv/bin/activate        # bật venv (mỗi lần mở Terminal mới)
pip install -r requirements.txt  # cài thư viện (một lần)
```

Bật venv xong, dấu nhắc có thêm `(.venv)` và lệnh `python` chạy bản trong venv.

- **Chạy file**: tự tạo file `hello.py` trong thư mục đang đứng, ghi một dòng `print("Xin chào")`, lưu lại; gõ `python hello.py`.
- **Console** (gõ thử từng lệnh): gõ `python`, dấu nhắc thành `>>>`; `exit()` để thoát. Ở console, gõ `3 + 4` thì Python tự in `7`; trong file thì phải dùng `print`.
- **Gọi thử hàm trong bài làm**: đứng ở thư mục gốc của repo, gõ `python -i 000_basics/exercises.py`. Python chạy file rồi mở console, gọi được ngay, ví dụ `to_fahrenheit(100)` (hàm chưa làm thì báo `NotImplementedError`). Sửa file xong thì `exit()` và gõ lại lệnh để nạp bản mới.

### 1.3. Chạy R

Module này chỉ dùng **base R**, phần có sẵn khi cài R, không cần cài **gói** (package, tên gọi thư viện trong R).

- **Chạy file**: tự tạo file `hello.R` ghi một dòng `print("Xin chào")`, lưu lại; gõ `Rscript hello.R`.
- **Console**: gõ `R`, dấu nhắc thành `>`; `q()` để thoát (R hỏi lưu workspace, gõ `n`). Lệnh `source("000_basics/exercises.R")` nạp mọi hàm trong file để gọi thử.

`Rscript` tự in giá trị của một dòng đứng một mình ở cấp ngoài cùng, nhưng không in trong hàm hay vòng lặp. Bài này luôn in bằng `print` hoặc `cat` cho chắc.

### 1.4. Chấm bài

Mỗi bài có một **test**: code gọi hàm của bạn với vài đầu vào và so với đáp án. Bộ chấm in một dòng cho mỗi bài: `PASS` (đúng mọi ca), `FAIL` (sai ít nhất một ca, kèm lý do), `TODO` (hàm còn nguyên dòng `raise NotImplementedError` hoặc `stop(errorCondition("TODO", ...))`).

```bash
python run.py 000              # chấm exercises.py của module này
Rscript run.R 000              # chấm exercises.R
python run.py 000 -v           # in thêm chi tiết lỗi khi FAIL
Rscript run.R 000 --solution   # chạy test trên bài giải mẫu
```

Mã `000` chỉ khớp module này; `00` là `00_foundations`.

### 1.5. In ra màn hình

**Chuỗi** là đoạn chữ đặt trong dấu ngoặc kép, như `"Xin chào"`.

```python
print("Xin chào")
print("Tổng là", 3 + 4)
# Kết quả:
# Xin chào
# Tổng là 7
```

```r
print("Xin chào")
cat("Tổng là", 3 + 4, "\n")
# Kết quả:
# [1] "Xin chào"
# Tổng là 7
```

- `print` của R in thêm `[1]` (số thứ tự của phần tử đầu dòng, xem mục 4.1) và giữ dấu ngoặc kép.
- `print` của Python nhận nhiều giá trị, in cách nhau dấu cách. `print` của R chỉ in một giá trị; in nhiều giá trị trên một dòng thì dùng `cat`. `cat` không tự xuống dòng, nên thêm `"\n"` (ký tự xuống dòng) ở cuối.

---

## 2. Biến và kiểu dữ liệu

### 2.1. Biến và phép gán

**Biến** là một cái tên gắn với một giá trị. **Phép gán** đặt giá trị cho tên: Python viết `=`, R viết `<-` (R cũng nhận `=`, nhưng quen dùng `<-`). Gán lại thì tên trỏ sang giá trị mới.

```python
x = 5
y = x + 2
x = 10        # gán lại x; y vẫn là 7
print(x, y)
# Kết quả:
# 10 7
```

```r
x <- 5
y <- x + 2
x <- 10       # gán lại x; y vẫn là 7
cat(x, y, "\n")
# Kết quả:
# 10 7
```

Tên biến gồm chữ cái, chữ số, dấu `_`, không bắt đầu bằng chữ số, phân biệt hoa thường. Riêng R: tên không được bắt đầu bằng `_`, nhưng được chứa dấu `.` (như `is.na`, `as.numeric`: dấu chấm ở đây chỉ là một phần của tên, không phải gọi phương thức như trong Python). Bẫy: `=` là gán, `==` là so sánh (mục 3.2). Trong R, `x < -5` là so sánh với âm 5, còn `x<-5` là gán; luôn để dấu cách quanh `<-`.

### 2.2. Các kiểu dữ liệu cơ bản

**Kiểu** cho biết giá trị thuộc loại gì, từ đó làm được phép tính nào. `type(x)` (Python) và `class(x)` (R) cho biết kiểu.

| Ý nghĩa | Python | R |
|---|---|---|
| số nguyên | `int`: `3` | `integer`: `3L` |
| số thực | `float`: `2.5` | `numeric`: `2.5`, và cả `3` |
| chuỗi | `str`: `"ba"` | `character`: `"ba"` |
| đúng/sai | `bool`: `True`, `False` | `logical`: `TRUE`, `FALSE` |

```python
print(type(3), type(3.0), type("ba"), type(True))
# Kết quả:
# <class 'int'> <class 'float'> <class 'str'> <class 'bool'>
```

```r
cat(class(3), class(3L), class("ba"), class(TRUE), "\n")
# Kết quả:
# numeric integer character logical
```

Khác nhau: R viết `3` là số thực, muốn số nguyên phải viết `3L` (thường không cần, vì `3 == 3L` là `TRUE`). Python viết `True`, R viết `TRUE`. Dấu thập phân là dấu chấm (`2.5`).

### 2.3. Giá trị "không có": `None`, `NULL`, `NA`

- Python có `None` ("không có giá trị"); kiểm bằng `x is None`.
- R có `NULL` ("không có gì", độ dài 0) và `NA` ("có ô nhưng không biết giá trị", như ô trống trong bảng số liệu). Mọi phép tính với `NA` ra `NA`, kể cả `NA == NA`; kiểm bằng `is.na(x)`.
- Kiểm `NULL` bằng `is.null(x)`; `x == NULL` không cho `TRUE`/`FALSE` mà cho vector rỗng `logical(0)`.
- `c()` không có đối số chính là `NULL`. Nó khác vector rỗng có kiểu như `numeric(0)`, `integer(0)` (mục 4.1), dù cả hai đều dài 0; bài tập yêu cầu "vector rỗng" thì không nhận `NULL`.

```python
x = None
print(x is None)
# Kết quả:
# True
```

```r
x <- NA
print(x + 1)
print(x == NA)
print(is.na(x))
# Kết quả:
# [1] NA
# [1] NA
# [1] TRUE
```

```r
x <- NULL
print(is.null(x))
print(c())                   # c() không đối số là NULL
print(is.null(numeric(0)))   # vector rỗng có kiểu không phải NULL
print(length(numeric(0)))
# Kết quả:
# [1] TRUE
# NULL
# [1] FALSE
# [1] 0
```

### 2.4. Đổi kiểu

Python: `int(...)`, `float(...)`, `str(...)`. R: `as.integer(...)`, `as.numeric(...)`, `as.character(...)`. R không nối chuỗi bằng `+` mà dùng `paste0(...)`. `int(3.9)` và `as.integer(3.9)` bỏ phần thập phân, ra 3, không làm tròn.

Đổi một chuỗi không phải số: Python dừng với lỗi; R cho `NA` kèm **cảnh báo** (warning: chương trình chạy tiếp nhưng báo điều đáng ngờ).

```python
# (cố tình lỗi)
print(int("42") + 1)
print(int("abc"))
# Kết quả (dòng cuối):
# 43
# ValueError: invalid literal for int() with base 10: 'abc'
```

```r
# (cố tình lỗi: chỉ là cảnh báo, chương trình chạy tiếp)
print(as.numeric("42") + 1)
y <- as.numeric("abc")
print(y)
# Kết quả:
# [1] 43
# Warning message:
# NAs introduced by coercion 
# [1] NA
```

---

## 3. Phép toán, so sánh, logic

### 3.1. Phép toán số học

| Phép | Python | R |
|---|---|---|
| cộng, trừ, nhân, chia | `+ - * /` | `+ - * /` |
| chia lấy phần nguyên | `//` | `%/%` |
| chia lấy dư | `%` | `%%` |
| lũy thừa | `**` | `^` |

Thứ tự tính như toán: lũy thừa, rồi nhân chia, rồi cộng trừ; nghi ngờ thì thêm ngoặc. Phép chia lấy dư hay dùng để kiểm chia hết: `x % 2 == 0` (R: `x %% 2 == 0`) nghĩa là x chẵn. Với số âm, số dư cùng dấu với số chia ở cả hai ngôn ngữ: -7 chia 2 được -4 dư 1, vì `-4 * 2 + 1 = -7`.

```python
print(7 / 2, 7 // 2, 7 % 2, 2 ** 3)
print(-7 // 2, -7 % 2)
print(2 ^ 3)        # bẫy: ^ của Python KHÔNG phải lũy thừa
# Kết quả:
# 3.5 3 1 8
# -4 1
# 1
```

```r
cat(7 / 2, 7 %/% 2, 7 %% 2, 2^3, "\n")
cat(-7 %/% 2, -7 %% 2, "\n")
cat(1 / 0, 0 / 0, "\n")
# Kết quả:
# 3.5 3 1 8
# -4 1
# Inf NaN
```

Bẫy: `^` của Python là phép toán trên bit (không dùng ở đây), nên `2 ^ 3` ra 1 mà không báo lỗi. Chia cho 0: Python dừng với `ZeroDivisionError`; R cho `Inf` (vô cực) hoặc `NaN` (không xác định).

**Số thực có sai số làm tròn.** Máy lưu số ở hệ nhị phân nên 0.1 không lưu được chính xác, và `0.1 + 0.2 == 0.3` sai. So hai số thực thì hỏi "có gần nhau không": trị tuyệt đối của hiệu (`abs`) nhỏ hơn một số rất nhỏ như `1e-9` (tức 10⁻⁹). Test của module này so số thực theo cách đó.

```python
print(0.1 + 0.2 == 0.3)
print(abs((0.1 + 0.2) - 0.3) < 1e-9)
# Kết quả:
# False
# True
```

```r
print(0.1 + 0.2 == 0.3)
print(abs((0.1 + 0.2) - 0.3) < 1e-9)
# Kết quả:
# [1] FALSE
# [1] TRUE
```

### 3.2. So sánh

`==` (bằng), `!=` (khác), `<`, `>`, `<=`, `>=` viết giống nhau ở hai ngôn ngữ; kết quả là đúng/sai.

```python
x = 7
print(x > 5, x == 7, x != 7, x <= 6)
print(0 <= x <= 10)       # Python cho nối hai phép so sánh
# Kết quả:
# True True False False
# True
```

```r
x <- 7
cat(x > 5, x == 7, x != 7, x <= 6, "\n")
print(0 <= x && x <= 10)  # R phải tách hai phép, nối bằng && (mục 3.3)
# Kết quả:
# TRUE TRUE FALSE FALSE
# [1] TRUE
```

R không cho viết `0 <= x <= 10`: đó là **lỗi cú pháp** (viết sai luật của ngôn ngữ), R báo `unexpected '<='`.

### 3.3. Logic: và, hoặc, không

| Ý nghĩa | Python | R | Đúng khi |
|---|---|---|---|
| và | `and` | `&&` | cả hai vế đúng |
| hoặc | `or` | `\|\|` | ít nhất một vế đúng |
| không | `not` | `!` | vế sau sai |

```python
age = 20
day = "CN"
print(age >= 18 and age < 65)
print(day == "T7" or day == "CN")
print(not age == 20)
# Kết quả:
# True
# True
# False
```

```r
age <- 20
day <- "CN"
print(age >= 18 && age < 65)
print(day == "T7" || day == "CN")
print(!(age == 20))
# Kết quả:
# [1] TRUE
# [1] TRUE
# [1] FALSE
```

R còn có `&` và `|` (một ký tự), làm theo từng phần tử của cả dãy; trong điều kiện của `if` (mục 5) chỉ dùng `&&`, `||`. `and`/`&&` dừng ngay khi vế trái đã quyết định kết quả, nên `length(x) > 0 && x[1] > 0` không đụng tới `x[1]` khi `x` rỗng.

---

## 4. Dãy: list, vector, mảng NumPy

### 4.1. Tạo dãy

**Dãy** là nhiều giá trị xếp theo thứ tự, gọi chung bằng một tên.

- Python có **list**: `[10, 20, 30]`, chứa được giá trị khác kiểu nhau. `len(xs)` là số phần tử; `[]` là list rỗng.
- R có **vector**: `c(10, 20, 30)` (`c` là combine, "ghép"). Mọi phần tử cùng kiểu; ghép số với chuỗi thì tất cả thành chuỗi. `length(x)` là số phần tử. `a:b` là dãy số nguyên từ a tới b, **gồm cả b**. Vector rỗng: `numeric(0)` (kiểu số), `character(0)` (kiểu chuỗi); `c()` không đối số thì ra `NULL`, không phải vector rỗng có kiểu (mục 2.3).
- R cũng có **list**: `list(1, "hai", TRUE)`, chứa được giá trị khác kiểu; hay dùng ở dạng có tên (mục 8).

Trong R, một số đơn lẻ như `7` cũng là vector độ dài 1. Vì thế `print` in `[1]`: "phần tử đầu dòng là phần tử thứ 1".

```python
xs = [10, 20, 30]
print(xs, len(xs))
print([1, "hai", True])
# Kết quả:
# [10, 20, 30] 3
# [1, 'hai', True]
```

```r
x <- c(10, 20, 30)
print(length(x))
print(c(1, "hai", TRUE))
print(1:5)
# Kết quả:
# [1] 3
# [1] "1"    "hai"  "TRUE"
# [1] 1 2 3 4 5
```

**Phép toán trên cả dãy.** Trong R, `+`, `*`, so sánh giữa các vector làm theo từng phần tử (gọi là vector hoá). Trong Python, `+` giữa hai list là **nối**, `list * 2` là lặp lại. Muốn tính theo từng phần tử trong Python thì dùng **mảng NumPy** (`np.array`), kiểu dãy mà các module sau dùng suốt; nó giống vector R: mọi phần tử cùng kiểu, phép toán theo từng phần tử.

```python
import numpy as np        # nạp thư viện NumPy, đặt tên ngắn là np
a = [1, 2, 3]
print(a + a)
print(a * 2)
arr = np.array([1, 2, 3])
print(arr * 2)
# Kết quả:
# [1, 2, 3, 1, 2, 3]
# [1, 2, 3, 1, 2, 3]
# [2 4 6]
```

```r
a <- c(1, 2, 3)
print(a * 2)
print(c(a, a))            # nối hai vector thì dùng c()
print(a > 1)
print(c(1, 2, 3, 4) + c(10, 20))
# Kết quả:
# [1] 2 4 6
# [1] 1 2 3 1 2 3
# [1] FALSE  TRUE  TRUE
# [1] 11 22 13 24
```

Bẫy ở dòng cuối: hai vector dài khác nhau thì R lặp lại vector ngắn (10, 20, 10, 20) mà không báo lỗi.

### 4.2. Chỉ số: Python đếm từ 0, R đếm từ 1

**Chỉ số** là số thứ tự dùng để lấy một phần tử: `xs[i]`. Đây là chỗ hai ngôn ngữ gây lỗi nhiều nhất.

- Python: phần tử đầu `xs[0]`, phần tử cuối `xs[len(xs) - 1]`; dãy n phần tử có chỉ số 0 tới n − 1.
- R: phần tử đầu `x[1]`, phần tử cuối `x[length(x)]`; chỉ số 1 tới n.

```python
xs = [10, 20, 30, 40]
print(xs[0], xs[1], xs[len(xs) - 1])
xs[1] = 99                # ghi đè phần tử thứ hai
print(xs)
# Kết quả:
# 10 20 40
# [10, 99, 30, 40]
```

```r
x <- c(10, 20, 30, 40)
cat(x[1], x[2], x[length(x)], "\n")
x[2] <- 99                # ghi đè phần tử thứ hai
print(x)
print(x[c(1, 3)])         # lấy nhiều phần tử bằng một vector chỉ số
# Kết quả:
# 10 20 40
# [1] 10 99 30 40
# [1] 10 30
```

Chỉ số vượt quá cuối: Python dừng với lỗi; R không báo gì, trả `NA`. Chỉ số 0 trong R chọn "không phần tử nào", ra vector rỗng cùng kiểu.

```python
# (cố tình lỗi)
xs = [10, 20, 30, 40]
print(xs[4])
# Kết quả (dòng cuối):
# IndexError: list index out of range
```

```r
x <- c(10, 20, 30, 40)
print(x[5])
print(x[0])
# Kết quả:
# [1] NA
# numeric(0)
```

Bẫy: R im lặng khi chỉ số sai; `NA` lan sang các phép tính sau. Gặp `NA` lạ thì nghi chỉ số trước.

### 4.3. Cắt lát: lấy một đoạn liên tiếp

- Python: `xs[a:b]` lấy vị trí a, a + 1, ..., b − 1, **không lấy b**; có b − a phần tử (khi 0 ≤ a ≤ b ≤ `len(xs)`). Bỏ trống a là "từ đầu", bỏ trống b là "tới hết". Cắt lát tạo list mới; cắt vượt quá cuối không lỗi, chỉ lấy tới hết.
- R: không có cú pháp riêng, đưa vào một vector chỉ số, thường là `a:b`, **gồm cả b**. Vượt quá cuối cho `NA`.

Cùng đoạn "phần tử thứ hai và thứ ba": Python `xs[1:3]`, R `x[2:3]`.

```python
xs = [10, 20, 30, 40, 50]
print(xs[1:3])
print(xs[:2], xs[3:])
print(xs[2:2])            # a = b: không lấy gì
print(xs[3:10])           # vượt quá cuối: lấy tới hết
# Kết quả:
# [20, 30]
# [10, 20] [40, 50]
# []
# [40, 50]
```

```r
x <- c(10, 20, 30, 40, 50)
print(x[2:3])
print(x[4:length(x)])
print(x[4:10])            # vượt quá cuối: thêm NA
# Kết quả:
# [1] 20 30
# [1] 40 50
# [1] 40 50 NA NA NA NA NA
```

### 4.4. Chỉ số âm: hai nghĩa khác nhau

- Python: chỉ số âm **đếm từ cuối**. `xs[-1]` là phần tử cuối, `xs[-2]` áp cuối; `xs[-2:]` là hai phần tử cuối, `xs[:-1]` là mọi phần tử trừ phần tử cuối.
- R: chỉ số âm là **bỏ đi**. `x[-1]` là mọi phần tử trừ phần tử đầu; `x[-(1:2)]` bỏ hai phần tử đầu (cần ngoặc, vì `-1:2` là dãy từ −1 tới 2).

```python
xs = [10, 20, 30, 40, 50]
print(xs[-1], xs[-2])
print(xs[-2:], xs[:-1])
print(xs[:-0])            # -0 chính là 0, nên đây là xs[:0]
# Kết quả:
# 50 40
# [40, 50] [10, 20, 30, 40]
# []
```

```r
x <- c(10, 20, 30, 40, 50)
print(x[-1])
print(x[-(1:2)])
print(x[-integer(0)])     # integer(0) là vector số nguyên rỗng
# Kết quả:
# [1] 20 30 40 50
# [1] 30 40 50
# numeric(0)
```

Dòng cuối của hai khối là cùng một bẫy: khi số phần tử cần bỏ được **tính ra bằng 0**, kết quả là dãy rỗng chứ không phải cả dãy. Python: `xs[:-k]` với k = 0 thành `xs[:0]`. R: `-integer(0)` vẫn là `integer(0)`, chọn không phần tử nào. Khi chỉ số tính từ một biến có thể bằng 0, viết chỉ số dương tường minh (như `len(xs) - k` thay cho `-k`) và thử riêng trường hợp 0.

### 4.5. Thêm phần tử và chuyện sao chép

Python thêm phần tử bằng `xs.append(v)`. Đây là một **phương thức**: hàm gắn với một giá trị, gọi bằng dấu chấm; `append` sửa chính list `xs`. R không sửa tại chỗ: `x <- c(x, v)` tạo vector mới rồi gán lại.

Khi gán một dãy cho tên thứ hai:

- Python: `b = a` không tạo list mới; `a` và `b` là hai tên của **cùng một** list, sửa qua `b` thì `a` cũng đổi. Bản sao độc lập: `a.copy()`.
- R: `b <- a` rồi sửa `b` thì `a` không đổi; R tự chép khi sửa.

```python
a = [1, 2, 3]
a.append(4)
b = a              # b và a là CÙNG một list
b[0] = 100
c = a.copy()       # c là list mới
c[1] = 0
print(a)
print(c)
# Kết quả:
# [100, 2, 3, 4]
# [100, 0, 3, 4]
```

```r
a <- c(1, 2, 3)
a <- c(a, 4)
b <- a             # sửa b không ảnh hưởng a
b[1] <- 100
print(a)
print(b)
# Kết quả:
# [1] 1 2 3 4
# [1] 100   2   3   4
```

### 4.6. Hàm hay dùng với dãy

| Việc | Python | R |
|---|---|---|
| số phần tử | `len(xs)` | `length(x)` |
| tổng, nhỏ nhất, lớn nhất | `sum`, `min`, `max` | `sum`, `min`, `max` |
| trung bình | không có sẵn: `sum(xs) / len(xs)` | `mean(x)` |
| có chứa v không | `v in xs` | `v %in% x` |
| sắp xếp tăng dần | `sorted(xs)` | `sort(x)` |

```python
xs = [4, 1, 3]
print(len(xs), sum(xs), max(xs), 3 in xs, sorted(xs), sum([]))
# Kết quả:
# 3 8 4 True [1, 3, 4] 0
```

```r
x <- c(4, 1, 3)
cat(length(x), sum(x), max(x), 3 %in% x, sort(x), sum(numeric(0)), "\n")
# Kết quả:
# 3 8 4 TRUE 1 3 4 0
```

Tổng của dãy rỗng là 0 ở cả hai ngôn ngữ.

---

## 5. Điều kiện

### 5.1. `if`, `elif`/`else if`, `else`

`if` cho chương trình rẽ nhánh: chỉ chạy một **khối lệnh** (nhóm dòng) khi điều kiện đúng. Có thể nối thêm các nhánh "nếu không thì, nếu..." và một nhánh `else` cho mọi trường hợp còn lại. Máy xét điều kiện **từ trên xuống**, chạy nhánh đầu tiên đúng rồi bỏ qua mọi nhánh sau.

- Python: `if ...:`, `elif ...:`, `else:`. Khối lệnh đánh dấu bằng **thụt lề** (lùi 4 dấu cách); thụt lề là luật của Python.
- R: `if (...) { } else if (...) { } else { }`. Điều kiện trong ngoặc tròn, khối lệnh trong ngoặc nhọn.

```python
x = -3
if x > 0:
    print("dương")
elif x == 0:
    print("bằng không")
else:
    print("âm")
print("xong")        # không thụt lề: ngoài if, luôn chạy
# Kết quả:
# âm
# xong
```

```r
x <- -3
if (x > 0) {
  print("dương")
} else if (x == 0) {
  print("bằng không")
} else {
  print("âm")
}
print("xong")
# Kết quả:
# [1] "âm"
# [1] "xong"
```

Vì máy dừng ở nhánh đúng đầu tiên, thứ tự nhánh quan trọng: nếu điều kiện rộng đứng trước điều kiện hẹp nằm gọn trong nó, nhánh hẹp không bao giờ chạy. Ví dụ đặt `x >= 0` trước `x >= 100` thì x = 150 rơi vào nhánh `x >= 0`.

### 5.2. Bẫy của `if`

Trong R, `else` phải nằm **cùng dòng** với `}` của nhánh trước. Ở cấp ngoài cùng, R đọc xong `}` là coi lệnh `if` đã hết (và chạy nó), nên dòng mới bắt đầu bằng `else` là lỗi cú pháp.

```r
# (cố tình lỗi)
x <- 5
if (x > 0) {
  print("dương")
}
else {
  print("không dương")
}
# Kết quả:
# [1] "dương"
# Error: unexpected 'else' in "else"
```

Điều kiện của `if` trong R phải là **đúng một** `TRUE` hoặc `FALSE`. Gặp `NA` (ví dụ so sánh một phần tử lấy ngoài phạm vi, mục 4.2) thì R dừng. Thông báo dài được R ngắt thành hai dòng:

```r
# (cố tình lỗi)
x <- c(1, 5)
if (x[3] > 2) print("lớn")
# Kết quả:
# Error in if (x[3] > 2) print("lớn") :
#   missing value where TRUE/FALSE needed
```

Python: thiếu dấu `:` hay thụt lề lệch cho `SyntaxError` hoặc `IndentationError`.

---

## 6. Vòng lặp

### 6.1. `for`: làm lần lượt với từng phần tử

`for` chạy cùng một khối lệnh nhiều lần; mỗi **lượt** gắn biến lặp với một phần tử của dãy, từ đầu tới cuối. Dãy rỗng thì thân vòng lặp không chạy lần nào.

```python
for fruit in ["tao", "cam"]:
    print("Tôi thích", fruit)
# Kết quả:
# Tôi thích tao
# Tôi thích cam
```

```r
for (fruit in c("tao", "cam")) {
  cat("Tôi thích", fruit, "\n")
}
# Kết quả:
# Tôi thích tao
# Tôi thích cam
```

### 6.2. Lặp theo chỉ số: `range` và `seq_len`, bẫy `1:0`

Muốn biết cả vị trí lẫn giá trị thì lặp qua một dãy chỉ số.

| Dãy chỉ số | Python | R |
|---|---|---|
| mọi chỉ số của dãy | `range(len(xs))`: 0, ..., n − 1 | `seq_along(x)`: 1, ..., n |
| n số đầu | `range(n)`: 0, ..., n − 1 | `seq_len(n)`: 1, ..., n |
| từ a tới b | `range(a, b)`: a, ..., b − 1 | `a:b`: a, ..., b |
| bước nhảy | `range(0, 10, 3)` | `seq(0, 9, by = 3)` |
| chỉ số kèm giá trị | `for i, v in enumerate(xs)` | `for (i in seq_along(x))`, dùng `x[i]` |

`range` không phải list; bọc trong `list(...)` để in ra các số.

```python
xs = ["a", "b"]
for i, v in enumerate(xs):
    print(i, v, xs[i])
print(list(range(2, 5)), list(range(0, 10, 3)), list(range(0)), list(range(-2)))
# Kết quả:
# 0 a a
# 1 b b
# [2, 3, 4] [0, 3, 6, 9] [] []
```

```r
x <- c("a", "b")
for (i in seq_along(x)) {
  cat(i, x[i], "\n")
}
print(seq_len(4))
print(seq_len(0))
print(seq_len(3) + 10)    # vector cộng một số: 11, 12, 13
# Kết quả:
# 1 a
# 2 b
# [1] 1 2 3 4
# integer(0)
# [1] 11 12 13
```

Python: `range` có điểm cuối không lớn hơn điểm đầu (kể cả số âm, như `range(-2)`) cho dãy rỗng, không lỗi.

**Bẫy `1:0` của R.** `a:b` không bao giờ rỗng: khi a > b nó đếm lùi. Vì vậy `1:length(x)` với `x` rỗng là `1:0`, tức `c(1, 0)`, và vòng lặp chạy hai lượt với chỉ số 1 rồi 0 trên một vector không có phần tử nào. `seq_len` và `seq_along` cho dãy rỗng đúng ý. `seq_len(m) + a` cho m số a + 1, ..., a + m, và rỗng khi m = 0.

```r
x <- numeric(0)
print(1:length(x))        # length(x) là 0: 1:0 là c(1, 0)
print(seq_along(x))
print(5:3)                # a > b: đếm lùi
# Kết quả:
# [1] 1 0
# integer(0)
# [1] 5 4 3
```

`seq_len` của số âm thì báo lỗi, không trả dãy rỗng như `range`. Khi chạy bằng `Rscript`, R in thêm dòng `Calls:` liệt kê các hàm đang được gọi lúc lỗi:

```r
# (cố tình lỗi)
print(seq_len(-1))
# Kết quả:
# Error in seq_len(-1) : argument must be coercible to non-negative integer
# Calls: print
```

Quy tắc cho R: lặp qua chỉ số thì dùng `seq_along(x)` hoặc `seq_len(n)`, không dùng `1:length(x)`. Nếu n có thể âm, kiểm trước bằng `if`.

### 6.3. `while`, `break`, `continue`/`next`

`while` lặp **chừng nào** điều kiện còn đúng. `break` thoát hẳn vòng lặp. `continue` (Python) hay `next` (R) bỏ phần còn lại của lượt hiện tại, sang lượt sau. Quên cập nhật biến trong `while` thì vòng lặp không dừng; bấm Ctrl + C để dừng chương trình.

```python
n = 1
while n < 100:
    n = n * 2
print(n)
for x in [1, 2, 3, 4, 5]:
    if x == 2:
        continue
    if x == 4:
        break
    print("lượt", x)
# Kết quả:
# 128
# lượt 1
# lượt 3
```

```r
n <- 1
while (n < 100) {
  n <- n * 2
}
print(n)
for (x in c(1, 2, 3, 4, 5)) {
  if (x == 2) next
  if (x == 4) break
  cat("lượt", x, "\n")
}
# Kết quả:
# [1] 128
# lượt 1
# lượt 3
```

### 6.4. Biến tích lũy

Mẫu hay gặp: tạo biến **trước** vòng lặp, mỗi lượt cập nhật nó, hết vòng lặp thì dùng kết quả. Ví dụ tính tích 1 · 2 · 3 · 4 và gom bình phương các số đó.

```python
product = 1
squares = []
for k in range(1, 5):
    product = product * k
    squares.append(k * k)
print(product, squares)
# Kết quả:
# 24 [1, 4, 9, 16]
```

```r
product <- 1
squares <- numeric(0)
for (k in 1:4) {
  product <- product * k
  squares <- c(squares, k * k)
}
cat(product, "|", squares, "\n")
# Kết quả:
# 24 | 1 4 9 16
```

Giá trị ban đầu phải không làm đổi phép tích lũy: 1 cho nhân, 0 cho cộng, dãy rỗng cho việc gom. Python viết tắt được `total += x` (nghĩa là `total = total + x`); R không có, phải viết đủ. Trong R, biết trước độ dài kết quả thì tạo sẵn `out <- numeric(n)` (n số 0) rồi ghi `out[i] <- ...`.

### 6.5. Vòng lặp lồng nhau

Vòng lặp nằm trong thân vòng lặp khác: với **mỗi** lượt của vòng ngoài, vòng trong chạy trọn.

```python
for i in range(1, 3):
    for j in range(1, 3):
        print(i, j, i * j)
# Kết quả:
# 1 1 1
# 1 2 2
# 2 1 2
# 2 2 4
```

```r
for (i in 1:2) {
  for (j in 1:2) {
    cat(i, j, i * j, "\n")
  }
}
# Kết quả:
# 1 1 1
# 1 2 2
# 2 1 2
# 2 2 4
```

Giới hạn của vòng trong có thể tính từ biến của vòng ngoài. Khi đó thử bằng tay lượt đầu và lượt cuối của vòng ngoài: dãy của vòng trong có rỗng khi bạn cần nó rỗng không? Với R, nhớ `a:b` không bao giờ rỗng.

---

## 7. Hàm

### 7.1. Định nghĩa, gọi, trả về

**Hàm** là đoạn code được đặt tên, nhận đầu vào và trả về kết quả; `print`, `len`, `sum` là hàm có sẵn. Đầu vào khai khi định nghĩa gọi là **tham số**, giá trị đưa vào lúc gọi là **đối số**. **Gọi hàm**: tên hàm rồi các đối số trong ngoặc tròn.

- Python: `def ten_ham(tham_so):`, thân thụt lề. `return giá_trị` trả kết quả và thoát hàm ngay.
- R: `ten_ham <- function(tham_so) { ... }`. Hàm trả giá trị của **biểu thức cuối cùng** được chạy. `return(giá_trị)` (bắt buộc có ngoặc) trả và thoát ngay, dùng để thoát sớm.

```python
def rectangle_area(width, height):
    area = width * height
    return area

print(rectangle_area(3, 4), rectangle_area(2.5, 2))
# Kết quả:
# 12 5.0
```

```r
rectangle_area <- function(width, height) {
  area <- width * height
  area                 # biểu thức cuối là giá trị trả về
}
cat(rectangle_area(3, 4), rectangle_area(2.5, 2), "\n")
# Kết quả:
# 12 5
```

Gặp `return` thì phần còn lại của hàm không chạy nữa; `return` nằm trong vòng lặp thì thoát cả vòng lặp lẫn hàm.

```python
def safe_divide(a, b):
    if b == 0:
        return None    # thoát sớm
    return a / b

print(safe_divide(6, 3), safe_divide(1, 0))
# Kết quả:
# 2.0 None
```

```r
safe_divide <- function(a, b) {
  if (b == 0) {
    return(NA)         # thoát sớm
  }
  a / b
}
cat(safe_divide(6, 3), safe_divide(1, 0), "\n")
# Kết quả:
# 2 NA
```

Bẫy: hàm Python chạy hết thân mà không gặp `return` thì trả `None`. Lỗi hay gặp khi mới học là tính đúng nhưng quên `return`.

### 7.2. Tham số mặc định và gọi theo tên

Tham số có thể có **giá trị mặc định**, dùng khi người gọi không đưa đối số cho nó. Lúc gọi có thể ghi tên tham số để khỏi nhớ thứ tự; cả hai ngôn ngữ dùng `=` ở chỗ này.

```python
def greet(name, greeting="Xin chào"):
    return greeting + ", " + name

print(greet("An"))
print(greet(greeting="Hi", name="Binh"))
# Kết quả:
# Xin chào, An
# Hi, Binh
```

```r
greet <- function(name, greeting = "Xin chào") {
  paste0(greeting, ", ", name)
}
print(greet("An"))
print(greet(greeting = "Hi", name = "Binh"))
# Kết quả:
# [1] "Xin chào, An"
# [1] "Hi, Binh"
```

### 7.3. Biến bên trong hàm

Biến tạo trong thân hàm chỉ tồn tại lúc hàm chạy. Khi truyền một dãy vào hàm, hai ngôn ngữ khác nhau như mục 4.5:

- R: hàm làm việc trên bản sao; sửa tham số không đụng biến bên ngoài.
- Python: tham số là một tên nữa của **cùng** list bên ngoài; sửa list đó (`append`, gán phần tử) thì người gọi thấy list của mình đổi theo.

```python
def add_item(items):
    items.append("mới")       # sửa chính list được truyền vào

shopping = ["sữa"]
add_item(shopping)
print(shopping)
# Kết quả:
# ['sữa', 'mới']
```

```r
add_item <- function(items) {
  items <- c(items, "mới")   # chỉ đổi bản sao trong hàm
  items
}
shopping <- c("sữa")
new_list <- add_item(shopping)
print(shopping)
print(new_list)
# Kết quả:
# [1] "sữa"
# [1] "sữa" "mới"
```

Quy ước nên theo trong Python: hàm không sửa list nhận vào, trừ khi đề yêu cầu; cần kết quả khác thì tạo list mới (cắt lát hay `.copy()`) rồi trả về.

---

## 8. Bảng tra: dict của Python, named list của R

### 8.1. Tạo và đọc

**Bảng tra** lưu các cặp **khoá → giá trị**: biết khoá thì lấy ra giá trị, như tra số điện thoại theo tên. Khoá thường là chuỗi.

- Python có **dict**: `{"an": 20, "binh": 25}`; đọc bằng `d[khoa]`; `{}` là dict rỗng.
- R dùng **named list** (list có tên): `list(an = 20, binh = 25)`; tên đóng vai khoá. Đọc bằng `l[["an"]]` hoặc `l$an`; `names(l)` cho vector các tên; `list()` là list rỗng.

```python
ages = {"an": 20, "binh": 25}
print(ages["an"], len(ages))
print(ages)
# Kết quả:
# 20 2
# {'an': 20, 'binh': 25}
```

```r
ages <- list(an = 20, binh = 25)
cat(ages[["an"]], ages$an, length(ages), "\n")
print(names(ages))
# Kết quả:
# 20 20 2
# [1] "an"   "binh"
```

Khi khoá nằm trong một biến `key`: Python `ages[key]`, R `ages[[key]]`. `ages$key` của R tìm phần tử tên đúng là `"key"`, không đọc biến.

### 8.2. Thêm, sửa, xoá, kiểm khoá

```python
ages = {"an": 20, "binh": 25}
ages["chi"] = 30          # khoá chưa có: thêm mới
ages["an"] = 21           # khoá đã có: ghi đè
print(ages)
print("chi" in ages, "dung" in ages)
del ages["binh"]          # xoá
print(ages)
# Kết quả:
# {'an': 21, 'binh': 25, 'chi': 30}
# True False
# {'an': 21, 'chi': 30}
```

```r
ages <- list(an = 20, binh = 25)
ages[["chi"]] <- 30       # tên chưa có: thêm mới
ages[["an"]] <- 21        # tên đã có: ghi đè
print(names(ages))
cat("chi" %in% names(ages), "dung" %in% names(ages), "\n")
ages[["binh"]] <- NULL    # gán NULL là xoá
print(names(ages))
# Kết quả:
# [1] "an"   "binh" "chi"
# TRUE FALSE
# [1] "an"  "chi"
```

Đọc một khoá không có: Python dừng với `KeyError`; R trả `NULL` không báo gì, và `NULL + 1` cho vector rỗng `numeric(0)` chứ không phải một con số. Khi khoá có thể không có, kiểm trước bằng `in` hay `%in% names(...)`.

```python
# (cố tình lỗi)
ages = {"an": 20}
print(ages["dung"])
# Kết quả (dòng cuối):
# KeyError: 'dung'
```

```r
ages <- list(an = 20)
print(ages[["dung"]])
print(ages[["dung"]] + 1)
# Kết quả:
# NULL
# numeric(0)
```

### 8.3. Duyệt bảng tra

```python
stock = {"but": 3, "vo": 12}
for key in stock:                   # duyệt qua các khoá
    print(key, stock[key])
for key, value in stock.items():    # lấy cả khoá lẫn giá trị
    print(key, "->", value)
# Kết quả:
# but 3
# vo 12
# but -> 3
# vo -> 12
```

```r
stock <- list(but = 3, vo = 12)
for (key in names(stock)) {         # duyệt qua các tên
  cat(key, stock[[key]], "\n")
}
# Kết quả:
# but 3
# vo 12
```

Bảng tra rỗng thì vòng lặp không chạy lượt nào (`names(list())` là `NULL`). Hai dict có cùng các cặp khoá–giá trị thì `==` cho `True`, dù thứ tự thêm khác nhau.

### 8.4. Bẫy của R: `$`, `[` và `[[`

- `$` với list **khớp một phần tên**: không có tên `bi` nhưng có đúng một tên bắt đầu bằng `bi` thì `ages$bi` trả phần tử đó. `[[ ]]` với chuỗi chỉ khớp nguyên tên.
- `[ ]` (một ngoặc) trả một **list con**; `[[ ]]` (hai ngoặc) trả **giá trị bên trong**.

```r
ages <- list(an = 20, binh = 25)
print(ages$bi)              # $ khớp một phần: ra giá trị của binh
print(ages[["bi"]])         # [[ ]] khớp nguyên tên: không có
cat(class(ages["an"]), class(ages[["an"]]), "\n")
# Kết quả:
# [1] 25
# NULL
# list numeric
```

Quy tắc: trong hàm, đọc và ghi named list bằng `[[ ]]` với chuỗi.

---

## 9. Đọc thông báo lỗi

### 9.1. Python: traceback

Khi lỗi, Python dừng và in **traceback**: các lời gọi hàm đang dở lúc lỗi xảy ra, ngoài cùng ở trên, chỗ lỗi thật ở dưới cùng. Đọc **từ dưới lên**: dòng cuối là loại lỗi và mô tả; ngay trên là file, số dòng, dòng code.

```python
# (cố tình lỗi)
def average(xs):
    return sum(xs) / len(xs)

print(average([2, 4]))
print(average([]))
# Kết quả (dòng cuối):
# 3.0
# ZeroDivisionError: division by zero
```

Toàn bộ những gì Terminal in khi chạy khối trên (lưu thành `average.py`):

```text
3.0
Traceback (most recent call last):
  File "/Users/ban/average.py", line 6, in <module>
    print(average([]))
          ^^^^^^^^^^^
  File "/Users/ban/average.py", line 3, in average
    return sum(xs) / len(xs)
           ~~~~~~~~^~~~~~~~~
ZeroDivisionError: division by zero
```

Đọc: chia cho 0 ở dòng 3, trong hàm `average`, được gọi từ dòng 6 với list rỗng.

| Loại lỗi Python | Thường do |
|---|---|
| `NameError` | gõ sai tên, hoặc dùng biến trước khi gán |
| `TypeError` | sai kiểu, ví dụ `"1" + 1` |
| `IndexError`, `KeyError`, `ValueError` | xem mục 4.2, 8.2, 2.4 |
| `SyntaxError`, `IndentationError` | thiếu `:`, thiếu ngoặc, thụt lề lệch |
| `AssertionError` | một điều test kiểm bị sai; câu sau dấu `:` nói điều gì |

### 9.2. R: `Error in ...` và `Warning`

R in lỗi dạng `Error in <lời gọi> : <mô tả>`, hoặc `Error: <mô tả>`; chạy bằng `Rscript` thì có thêm dòng `Calls:` (mục 6.2). Trong console, gõ `traceback()` ngay sau lỗi để xem chuỗi lời gọi; bộ chấm in khi thêm `-v`. **Warning** không dừng chương trình nhưng thường báo kết quả sai.

```r
# (cố tình lỗi)
average <- function(x) {
  sum(x) / length(x)
}
print(average(c(2, 4)))
print(average(numeric(0)))   # không báo lỗi: 0 / 0 là NaN
print(average(c("2", "4")))
# Kết quả:
# [1] 3
# [1] NaN
# Error in sum(x) : invalid 'type' (character) of argument
# Calls: print -> average
```

| Thông báo R | Thường do |
|---|---|
| `object 'x' not found` | gõ sai tên biến, hoặc dùng trước khi gán |
| `could not find function "f"` | gõ sai tên hàm, hoặc chưa `source` file |
| `non-numeric argument to binary operator` | tính toán với chuỗi, ví dụ `"1" + 1` |
| `missing value where TRUE/FALSE needed` | điều kiện của `if` là `NA` (mục 5.2) |
| `unexpected ...` | lỗi cú pháp: thiếu dấu, thiếu ngoặc, `else` sai dòng |

### 9.3. Cách gỡ lỗi

1. Đọc mô tả lỗi, tìm dòng code gây lỗi.
2. In giá trị các biến ngay trước dòng đó, xem có đúng như bạn nghĩ không.
3. Thử hàm trong console với đầu vào nhỏ tự tính được đáp án, nhất là trường hợp biên: dãy rỗng, một phần tử, giá trị 0.

---

## 10. Ma trận: NumPy và base R (đọc hiểu)

Mục này giúp đọc code các module sau; bài tập không dùng ma trận. **Ma trận** là bảng số gồm hàng và cột; ma trận 2 × 3 có 2 hàng, 3 cột.

```python
import numpy as np
A = np.array([[1, 2, 3],
              [4, 5, 6]])     # mỗi list con là một hàng
print(A.shape)                # (số hàng, số cột)
print(A[0, 1], A[:, 0])       # ô hàng 0 cột 1; cả cột 0
print(A @ A.T)                # A.T là chuyển vị; @ là nhân ma trận
# Kết quả:
# (2, 3)
# 2 [1 4]
# [[14 32]
#  [32 77]]
```

```r
A <- matrix(c(1, 2, 3,
              4, 5, 6), nrow = 2, byrow = TRUE)  # điền theo hàng
print(dim(A))                 # số hàng, số cột
cat(A[1, 2], "|", A[, 1], "\n")  # ô hàng 1 cột 2; cả cột 1
print(A %*% t(A))             # t() là chuyển vị; %*% là nhân ma trận
print(matrix(1:6, nrow = 2))  # không có byrow: điền theo CỘT
# Kết quả:
# [1] 2 3
# 2 | 1 4
#      [,1] [,2]
# [1,]   14   32
# [2,]   32   77
#      [,1] [,2] [,3]
# [1,]    1    3    5
# [2,]    2    4    6
```

| Việc | NumPy | base R |
|---|---|---|
| kích thước | `A.shape` | `dim(A)` |
| ô hàng i, cột j | `A[i, j]` (đếm từ 0) | `A[i, j]` (đếm từ 1) |
| cả một cột / hàng | `A[:, j]` / `A[i, :]` | `A[, j]` / `A[i, ]` |
| chuyển vị | `A.T` | `t(A)` |
| nhân ma trận | `A @ B` | `A %*% B` |
| nhân từng phần tử | `A * B` | `A * B` |

Bẫy: `matrix(...)` của R mặc định điền **theo cột**; muốn điền theo hàng như khi viết tay thì thêm `byrow = TRUE`.

---

## 11. Class và S3 (đọc hiểu)

Bài tập không bắt viết class. Các module sau gom dữ liệu của một mô hình cùng các hàm xử lý nó thành một **đối tượng**; dữ liệu gắn với đối tượng là **thuộc tính**, hàm gắn với nó là **phương thức**.

- Python dùng **class**, khuôn để tạo đối tượng. `__init__` chạy khi tạo đối tượng; `self` là chính đối tượng đó. Gọi phương thức bằng dấu chấm: `r.area()`.
- Base R dùng **S3**: đối tượng là một list gắn nhãn bằng `class(obj) <- "ten"`. Một **hàm generic** (gọi `UseMethod`) nhìn nhãn của đối số rồi chạy hàm tên `generic.ten`. Gọi như hàm thường: `area(r)`.

```python
class Rectangle:
    def __init__(self, width, height):   # chạy khi tạo đối tượng
        self.width = width                # lưu thuộc tính
        self.height = height

    def area(self):                      # phương thức
        return self.width * self.height

r = Rectangle(3, 4)
print(r.width, r.area())
# Kết quả:
# 3 12
```

```r
new_rectangle <- function(width, height) {
  obj <- list(width = width, height = height)
  class(obj) <- "rectangle"              # gắn nhãn class
  obj
}
area <- function(shape) UseMethod("area")                     # hàm generic
area.rectangle <- function(shape) shape$width * shape$height  # bản cho class rectangle

r <- new_rectangle(3, 4)
cat(r$width, area(r), class(r), "\n")
# Kết quả:
# 3 12 rectangle
```

Đọc `area(r)`: `area` gọi `UseMethod("area")`, thấy `class(r)` là `"rectangle"`, nên chạy `area.rectangle(r)`. `print`, `summary` cũng là generic theo cách này.

---

## Lỗi hay gặp

| Lỗi | Vì sao sai | Cách tránh |
|---|---|---|
| Lẫn chỉ số 0 và 1 | Python đếm từ 0, R từ 1 | phần tử đầu: `xs[0]` / `x[1]` (mục 4.2) |
| `x[-1]` trong R để lấy phần tử cuối | chỉ số âm trong R là bỏ đi | `x[length(x)]` (mục 4.4) |
| `xs[:-k]` hay `x[-seq_len(k)]` khi k có thể bằng 0 | ra dãy rỗng | chỉ số dương tường minh, thử k = 0 (mục 4.4) |
| `for (i in 1:length(x))` khi `x` có thể rỗng | `1:0` là `c(1, 0)` | `seq_along(x)` (mục 6.2) |
| `2 ^ 3` trong Python | `^` không phải lũy thừa | `2 ** 3` (mục 3.1) |
| So số thực bằng `==` | sai số làm tròn | `abs(a - b) < 1e-9` (mục 3.1) |
| Hàm Python quên `return` | trả `None` | mọi nhánh đều `return` (mục 7.1) |
| `b = a` rồi sửa `b` trong Python | sửa luôn `a` | `a.copy()` (mục 4.5, 7.3) |
| Đọc khoá không có | Python lỗi; R ra `NULL` | kiểm bằng `in` / `%in% names(l)` (mục 8.2) |
| Dùng `$` với khoá trong biến | `$` không đọc biến, khớp một phần tên | `l[[k]]` (mục 8.1, 8.4) |

---

## Câu hỏi ôn tập

1. Với `xs = [3, 6, 9, 12]` (Python) và `x <- c(3, 6, 9, 12)` (R), mỗi biểu thức cho gì: `xs[1]`, `xs[-1]`, `xs[1:3]`, `x[1]`, `x[-1]`, `x[2:3]`?
2. Python `2 ^ 3` cho gì, vì sao?
3. Vì sao `for (i in 1:length(x))` nguy hiểm trong R? Viết lại cho an toàn.
4. Python: `a = [1, 2]`, `b = a`, `b.append(3)`; in `a` ra gì? R: `a <- c(1, 2)`, `b <- a`, `b <- c(b, 3)`; in `a` ra gì?
5. R: `ages <- list(an = 1, binh = 2)`. `ages$b`, `ages[["b"]]`, `ages[["binh"]]` cho gì?
6. Hàm Python không có `return` trả gì? Hàm R không có `return()` trả gì?
7. R chạy `if (NA > 1) print("có")` thì sao?
8. `matrix(1:6, nrow = 2)` của R có ô `[1, 2]` bằng bao nhiêu? `np.array([[1, 2, 3], [4, 5, 6]])[1, 0]` bằng bao nhiêu?

<details><summary>Đáp án</summary>

1. Python: 6; 12 (phần tử cuối); `[6, 9]`. R: 3; `c(6, 9, 12)` (bỏ phần tử đầu); `c(6, 9)`.
2. Ra 1: `^` của Python là phép toán trên bit. Lũy thừa viết `2 ** 3`.
3. Khi `x` rỗng, `1:length(x)` là `1:0`, tức `c(1, 0)`: vòng lặp chạy hai lượt với chỉ số không tồn tại. Viết `for (i in seq_along(x))`.
4. Python in `[1, 2, 3]` vì `a` và `b` là cùng một list. R in `[1] 1 2` vì `b <- c(b, 3)` tạo vector mới cho `b`.
5. 2 (`$` khớp một phần tên, chỉ `binh` bắt đầu bằng `b`); `NULL`; 2.
6. Python trả `None`. R trả giá trị của biểu thức cuối cùng được chạy.
7. `NA > 1` là `NA`; `if` báo lỗi `missing value where TRUE/FALSE needed`.
8. R điền theo cột: cột 1 là `1, 2`, cột 2 là `3, 4`, nên ô `[1, 2]` là 3. NumPy: hàng 1 (hàng thứ hai), cột 0 là 4.
</details>

---

## Bài tập lập trình (`exercises.py` và `exercises.R`)

Cùng 9 bài, cùng tên hàm, cùng số thứ tự ở hai file; chú thích đầu mỗi hàm nói đủ kiểu đầu vào, kiểu trả về và trường hợp biên. Hai chỗ khác theo quy ước của từng ngôn ngữ: chỉ số trả về ở bài 4 và 9 (Python đếm từ 0, R từ 1) và giá trị "không thấy" ở bài 4 (Python `-1`, R `NA`).

| Bài | Hàm | Kiến thức dùng | Đọc mục |
|---|---|---|---|
| 1 | `to_fahrenheit(celsius)` | biến, phép toán, trả về | 2.1, 3.1, 7.1 |
| 2 | `grade(score)` | điều kiện nhiều nhánh, so sánh, logic, thoát sớm | 3.2, 3.3, 5.1, 7.1 |
| 3 | `sum_of_evens(xs)` | vòng lặp, điều kiện, chia lấy dư, biến tích lũy | 3.1, 3.2, 5.1, 6.1, 6.4, 7.1 |
| 4 | `first_index(xs, target)` | lặp theo chỉ số, điều kiện, thoát sớm, chỉ số 0/1, `NA` | 2.3, 3.2, 4.2, 5.1, 6.1, 6.2, 7.1 |
| 5 | `trim(xs, k=1)` | điều kiện, vector rỗng, cắt lát, chỉ số âm, tham số mặc định, không sửa đầu vào | 2.3, 3.1, 3.2, 4.1, 4.2, 4.3, 4.4, 5.1, 6.2, 7.1, 7.2, 7.3 |
| 6 | `count_words(words)` | vòng lặp, điều kiện, dict / named list: thêm, sửa, kiểm khoá | 3.1, 5.1, 6.1, 7.1, 8.1, 8.2, 8.4 |
| 7 | `total_cost(cart, prices)` | duyệt bảng tra, kiểm khoá, biến tích lũy | 3.1, 5.1, 6.1, 6.4, 7.1, 8.1, 8.2, 8.3, 8.4 |
| 8 | `moving_average(xs, k)` | cắt lát trong vòng lặp, dãy chỉ số có thể rỗng, vector rỗng | 2.3, 3.1, 3.2, 4.1, 4.2, 4.3, 4.5, 4.6, 5.1, 6.1, 6.2, 6.4, 7.1 |
| 9 | `pair_with_sum(xs, target)` | vòng lặp lồng nhau, giới hạn vòng trong, thoát sớm, vector rỗng | 2.3, 3.1, 3.2, 4.1, 4.2, 5.1, 6.1, 6.2, 6.5, 7.1 |

Chấm: `python run.py 000` và `Rscript run.R 000`. Nên làm xong một bài ở một ngôn ngữ rồi viết ngay bản kia để thấy chỗ khác nhau. Trước khi chạy test, tự tính tay ví dụ trong đề và thử trường hợp biên (dãy rỗng, k = 0) trong console (cách nạp bài làm: mục 1.2 và 1.3).
