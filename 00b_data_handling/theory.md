# 00b — Xử lý dữ liệu bảng: pandas, EDA, tiền xử lý, Pipeline, chống leakage

Module 00 làm việc với ma trận NumPy sạch. Dữ liệu thật thì khác: file CSV có cột chữ, ô trống, giá trị lạ, nhãn lệch lớp. Module này dạy quy trình từ một bảng thô tới ma trận số đưa được vào mô hình, và cách làm việc đó **không rò rỉ thông tin của tập test**.

Quy trình chuẩn cho dữ liệu bảng:

```
đọc dữ liệu → xem nhanh (dtypes, missing, describe) → chia train/test (stratified)
→ EDA trên train → tiền xử lý (impute, scale, one-hot) gói trong Pipeline
→ fit trên train → đánh giá trên test đúng một lần
```

Vài từ và ký hiệu dùng suốt bài:

| Từ / ký hiệu | Nghĩa |
|---|---|
| mẫu, `n` | một hàng của bảng; số hàng |
| `X`, `y`, `ŷ` | các cột đầu vào (đặc trưng); cột cần dự đoán (nhãn); nhãn mô hình đoán |
| lớp, `c`, `n_c` | một giá trị của nhãn phân loại, số mẫu thuộc lớp đó |
| `col` | tên một cột của `df` |
| train, test | phần dùng để học; phần giữ riêng để chấm, coi như chưa từng thấy |
| fit, transform | học một thứ từ dữ liệu; dùng thứ đã học để biến đổi dữ liệu |
| impute, scale, one-hot | điền ô thiếu; đưa cột số về cùng thang đo; đổi cột chữ thành các cột 0/1 |
| leakage, stratified | thông tin đáng lẽ chưa có lại lọt vào lúc học (mục 5); chia giữ tỉ lệ lớp (mục 6) |

## 1. pandas cơ bản

`DataFrame` là bảng: mỗi cột là một `Series` có một kiểu dữ liệu (dtype) riêng; mỗi hàng có một nhãn `index`.

```python
import pandas as pd
df = pd.read_csv("customers.csv")   # ô trống → NaN
df.head()                 # 5 hàng đầu
df.shape                  # (số hàng, số cột)
df.dtypes                 # int64, float64, bool, category, datetime64; cột chữ: object (pandas 2) hoặc str (pandas 3)
df.info()                 # dtype + số giá trị khác null mỗi cột
df.describe()             # cột số: count, mean, std (chia n−1), min, 25%, 50% (= median), 75%, max
df.describe(exclude="number")   # count, unique, top, freq cho cột chữ (và các cột không phải số khác)
df["city"].value_counts(dropna=False)        # đếm từng giá trị, kể cả NaN
df["city"].value_counts(normalize=True)      # tỉ lệ thay vì số đếm
df.groupby("city")["churn"].mean()           # tỉ lệ rời bỏ theo thành phố (churn: 1 = khách đã rời)
df.groupby("plan").agg(n=("age", "size"), age_tb=("age", "mean"))
```

### 1.1. Chọn hàng theo nhãn và theo vị trí (bài 4)

Chọn dữ liệu:

| Cú pháp | Ý nghĩa |
|---|---|
| `df["age"]`, `df[["age", "city"]]` | một cột (Series), nhiều cột (DataFrame) |
| `df.loc[nhãn_hàng, nhãn_cột]` | chọn theo **nhãn** index |
| `df.iloc[vị_trí_hàng, vị_trí_cột]` | chọn theo **vị trí** 0, 1, 2… |
| `df[df["age"] > 30]` | lọc theo điều kiện (mask boolean: mỗi hàng một giá trị True/False) |

Bẫy hay gặp: sau khi lọc hoặc xáo trộn, index không còn là 0..n−1. Lấy hàng theo vị trí từ `np.random.permutation` thì phải dùng `.iloc`, không dùng `.loc`.

Gọi `.iloc` với một mảng vị trí thì giữ nguyên kiểu (DataFrame ra DataFrame, Series ra Series, nhãn index đi theo hàng). Còn viết `df[[2, 0]]` không có `.iloc` thì pandas đi tìm **cột** tên 2 và 0. Với mảng NumPy, `X[idx]` đã chọn hàng theo vị trí.

### 1.2. Kiểu dữ liệu và việc tách cột (bài 2)

Kiểu dữ liệu quyết định cách xử lý:

- **Số** (`int64`, `float64`, `float32`…): `pd.api.types.is_numeric_dtype(df[col])` trả True. Với kiểu mặc định, cột số nguyên có NaN bị pandas đổi thành `float64`.
- **Phân loại**: cột chữ và `category`. Cột chữ có dtype `object` ở pandas 2, `str` ở pandas 3, nên đừng nhận diện bằng `df[col].dtype == object` (pandas 3 trả False). Mã bưu điện, mã sản phẩm "007" là phân loại dù trông như số — đọc bằng `dtype={"zip": str}` để giữ số 0 đầu.
- `bool` cũng được `is_numeric_dtype` coi là số (True = 1).

Bài 2 dùng đúng phép kiểm tra `is_numeric_dtype` để chia các cột thành danh sách số và danh sách phân loại, cả hai giữ thứ tự cột của `df`. Ví dụ các cột `city` (chữ), `age` (số thực), `plan` (category), `is_vip` (bool) tách thành `["age", "is_vip"]` và `["city", "plan"]`.

Lối tắt `df.select_dtypes("number")` **không** tương đương: nó bỏ cột `bool` (và lại lấy cả cột khoảng thời gian `timedelta64`). Nếu dùng cho bảng có cột bool, viết `include=["number", "bool"]` trong **một** lần gọi để không đảo thứ tự cột.

## 2. EDA — phân tích khám phá

Mục tiêu: hiểu dữ liệu và phát hiện vấn đề **trước** khi chọn mô hình. Chỉ làm EDA kỹ trên tập train; nhìn kỹ tập test rồi chọn cách xử lý theo nó cũng là một dạng leakage.

**Giá trị thiếu (missing).**

```python
df.isna().sum()           # số ô thiếu mỗi cột
df.isna().mean()          # tỉ lệ thiếu, trong [0, 1]
df.nunique()              # số giá trị khác nhau (mặc định không đếm NaN)
```

`isna()` tính cả `NaN` lẫn `None`, nhưng không tính chuỗi rỗng. Thiếu có thể ngẫu nhiên, hoặc mang thông tin (khách không khai thu nhập thường khác khách có khai). Khi nghi ngờ thiếu mang thông tin, thêm cột cờ `income_missing` (`SimpleImputer(add_indicator=True)`). Cột thiếu > 50–70% thường bỏ hoặc chỉ giữ cờ.

**Phân phối.** `df.hist(bins=30)`; xem `describe()`: mean ≫ median thường cho thấy phân phối lệch phải (thu nhập, giá nhà). **Mean** là trung bình cộng; **median** (trung vị) là giá trị đứng giữa khi đã sắp xếp (số giá trị chẵn thì lấy trung bình hai giá trị giữa). Ví dụ `[2, 3, 3, 4, 28]` có median 3, mean 8. Biến lệch phải mạnh thường lấy `np.log1p`, tức `ln(1 + x)` (cần `x > −1`), trước khi scale.

**Ngoại lai (outlier).** Quy tắc IQR: với Q1, Q3 là phân vị 25%, 75% (mốc mà khoảng 25%, 75% số giá trị nằm dưới) và `IQR = Q3 − Q1`, điểm ngoài `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]` là nghi ngờ ngoại lai. Ví dụ `[1, 3, 4, 5, 6, 7, 30]` có `Q1 = 3.5`, `Q3 = 6.5` (theo `Series.quantile`), `IQR = 3`, khoảng `[−1, 11]`: chỉ 30 bị đánh dấu. Trước khi xoá, hỏi: lỗi nhập liệu (tuổi = 250) hay giá trị thật hiếm (khách VIP)? Lỗi thì sửa/đặt NaN; giá trị thật thì giữ, dùng mô hình/biến đổi ít nhạy (median, log, cây quyết định).

**Tương quan.** `df.corr(numeric_only=True)` cho hệ số Pearson giữa các cột số, đo quan hệ **tuyến tính** trong [−1, 1]. Với hai cột `a`, `b` có trung bình `ā`, `b̄` (`Σᵢ` là cộng trên mọi hàng i):

```
r = Σᵢ (aᵢ − ā)(bᵢ − b̄)  /  √( Σᵢ (aᵢ − ā)² · Σᵢ (bᵢ − b̄)² )

a = [1, 2, 3, 4], b = [2, 3, 5, 6]:  r = 7 / √(5 · 10) ≈ 0.990
```

Nếu một cột là hằng số thì mẫu số bằng 0 và pandas trả NaN. Tương quan ≈ 0 không có nghĩa là độc lập (ví dụ y = x² trên đoạn đối xứng). Hai đặc trưng tương quan rất cao (|r| > 0.95) gần như trùng thông tin. Một đặc trưng tương quan gần ±1 với nhãn: nghi ngờ leakage trước khi mừng.

**Mất cân bằng lớp.** `y.value_counts(normalize=True)`. Nếu 95% là lớp 0, mô hình "luôn đoán 0" đạt accuracy (tỉ lệ dự đoán đúng) 95% mà vô dụng. Luôn so với baseline (mốc so sánh đơn giản) đoán lớp đa số; với dữ liệu lệch, chia stratified, dùng thêm metric khác accuracy (precision/recall — học ở module 02) và xem ma trận nhầm lẫn (bảng đếm số mẫu theo cặp nhãn thật, nhãn đoán).

### 2.1. Tóm tắt từng cột thành một bảng (bài 1)

Bảng bốn khách dưới đây còn dùng lại ở mục 4.3:

```python
import numpy as np
import pandas as pd

kh = pd.DataFrame({"age": [20, np.nan, 30, 40],
                   "city": ["HN", "DN", np.nan, "HN"],
                   "vip": [True, False, True, False]})
```

Bài 1 trả về một DataFrame mà **mỗi cột của bảng gốc thành một hàng**: index là tên cột, giữ nguyên thứ tự. Kết quả đúng cho `kh`:

```
       dtype               n_missing  pct_missing  n_unique
age    float64                     1         0.25         3
city   str hoặc object             1         0.25         2
vip    bool                        0         0.00         2
```

- `dtype` là tên kiểu dạng chuỗi lấy từ chính cột đó (`str(kh["age"].dtype)` cho `"float64"`). Cột chữ là `"str"` ở pandas 3, `"object"` ở pandas 2, nên đừng gõ cứng.
- `pct_missing` là tỉ lệ (0.25, không phải 25); `n_unique` không đếm NaN.
- Hàm chỉ **đọc** `df`, không được sửa nó (bộ test so bảng trước và sau khi gọi).

Về công cụ: `pd.DataFrame` nhận dict `{tên cột mới: Series}` và ghép các Series theo index; các thống kê theo cột như `isna().sum()` đều trả Series có index là tên cột.

## 3. Tiền xử lý

| Bước | Cột số | Cột phân loại |
|---|---|---|
| Điền thiếu (impute) | median (ít nhạy ngoại lai hơn mean) | giá trị hay gặp nhất (`most_frequent`) hoặc hằng `"missing"` |
| Biến đổi | `StandardScaler`: `z = (x − mean) / std` | `OneHotEncoder`: mỗi giá trị thành một cột 0/1 |

- **Vì sao scale**: mô hình dựa trên khoảng cách (KNN, SVM, K-Means), mô hình có phạt độ lớn trọng số (Ridge, Lasso ở module 01) và gradient descent nhạy với đơn vị đo. Cây quyết định không cần scale.
- **Vì sao one-hot thay vì đánh số 0, 1, 2**: đánh số áp đặt thứ tự giả (HN < HCM < DN). Đánh số (ordinal) chỉ hợp khi có thứ tự thật (S < M < L) hoặc với mô hình cây.
- **Giá trị lạ ở test**: thành phố chỉ có ở test chưa từng được học. `OneHotEncoder(handle_unknown="ignore")` cho cả khối one-hot của nó bằng 0 thay vì báo lỗi.
- **Lực lượng (cardinality) lớn**: cột có hàng nghìn giá trị (mã khách hàng) → one-hot nổ số cột. Bỏ cột định danh; gộp giá trị hiếm (`min_frequency=` của OneHotEncoder).
- `SimpleImputer` mặc định chỉ coi `np.nan` là thiếu. `read_csv` đã đọc ô trống thành NaN; nếu tự tạo DataFrame có `None` trong cột chữ thì đổi sang `np.nan` trước. Pandas 2 giữ nguyên `None` đó (imputer không điền), còn pandas 3 tự đổi nó thành `NaN` trong cột kiểu `str`. Dòng `df[col] = df[col].where(df[col].notna(), np.nan)` đúng cho cả hai.

### 3.1. Điền thiếu: học từ train

`SimpleImputer.fit` tính cho mỗi cột một giá trị từ train: median (bỏ qua ô thiếu) hoặc giá trị hay gặp nhất; nhiều giá trị cùng hay gặp nhất thì lấy giá trị nhỏ nhất (chuỗi: đứng đầu khi sắp xếp). `transform` điền đúng giá trị đó cho cả train lẫn test. Cột trống hoàn toàn trên train thì mặc định bị bỏ khỏi đầu ra. Vì vậy, nếu danh sách tên cột số (`num_cols` ở bài 3) khác rỗng nhưng **mọi** cột trong đó đều trống trên train, bước `StandardScaler` đứng sau imputer nhận 0 cột và báo `ValueError`. Danh sách rỗng `num_cols = []` là chuyện khác và hợp lệ (mục 4.2).

### 3.2. Chuẩn hoá: std chia n

```
mean = (1/n) Σᵢ xᵢ
std  = √( (1/n) Σᵢ (xᵢ − mean)² )
z    = (x − mean) / std
```

`x` là một cột số, `n` là số giá trị của nó trong train. Mẫu số trong căn có dạng `n − ddof`: `StandardScaler` và `np.std` dùng `ddof=0` (chia n), còn `Series.std()` và `describe()` của pandas dùng `ddof=1` (chia n − 1). Ví dụ train `x = [2, 4, 6, 8]`, mean = 5, tổng bình phương độ lệch = 20:

```
StandardScaler:     std = √(20/4) ≈ 2.236  →  z = [−1.342, −0.447, 0.447, 1.342]
pandas .std():      std = √(20/3) ≈ 2.582  →  khác
```

Sau imputer, mean và std được tính trên cột **đã điền**. Cột hằng số trên train (std = 0) không gây chia cho 0: scaler dùng mẫu số 1, cột train thành toàn 0.

## 4. Pipeline và ColumnTransformer

`ColumnTransformer` áp phép biến đổi khác nhau cho từng nhóm cột rồi ghép kết quả theo chiều ngang. `Pipeline` nối các bước thành một **estimator** (đối tượng có `fit`) duy nhất, có `predict` hay `transform` tuỳ bước cuối.

Ví dụ cho bảng khách hàng có cột số `age` và hai cột phân loại `city`, `plan`. `make_pipeline(a, b)` tạo một `Pipeline` và tự đặt tên cho các bước; viết `Pipeline([("tên", bước), ...])` khi bạn muốn tự đặt tên.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# X_train, y_train, X_test là dữ liệu của bạn (X là DataFrame có các cột age, city, plan)
prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["age"]),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore", sparse_output=False)), ["city", "plan"]),
])
model = make_pipeline(prep, LogisticRegression(max_iter=1000))

model.fit(X_train, y_train)      # mọi bước fit trên train
model.predict(X_test)            # mọi bước chỉ transform test bằng thống kê đã học
```

### 4.1. fit, transform, predict

`fit` cất thứ đã học vào thuộc tính có tên kết thúc bằng `_`: `statistics_` của imputer (giá trị điền), `mean_` và `scale_` (std) của scaler, `categories_` của encoder (danh sách giá trị). `fit_transform` là `fit` rồi `transform` trên cùng dữ liệu: khi gọi `model.fit`, mỗi bước tiền xử lý làm đúng việc đó trên train rồi chuyển kết quả cho bước sau; khi gọi `model.predict`, các bước chỉ `transform`.

### 4.2. ColumnTransformer: cột nào đi đâu (bài 3)

Thứ tự cột đầu ra theo thứ tự khai báo: các cột số, rồi các cột one-hot. `prep.get_feature_names_out()` (gọi sau khi fit) cho tên cột (`num__age`, `cat__city_HN`…).

- Bài 3 nhận hai danh sách tên cột: `num_cols` (cột số) và `cat_cols` (cột phân loại).
- Trong khối one-hot, các cột gốc theo thứ tự `cat_cols`; mỗi giá trị thấy lúc fit thành một cột, xếp theo mã ký tự (chữ hoa trước chữ thường: `["DN", "HCM", "HN", "hue"]`).
- Cột được chọn theo tên nên đầu vào phải là DataFrame. Cột không được khai báo **bị bỏ** (mặc định `remainder="drop"`) mà không báo lỗi.
- Danh sách rỗng là hợp lệ, nhánh đó được bỏ qua: `ColumnTransformer` bạn trả về ở bài 3 phải fit được cả khi `num_cols = []`.
- `OneHotEncoder` mặc định trả ma trận **sparse** (thưa: chỉ lưu các ô khác 0); `sparse_output=False` cho mảng NumPy thường (dense).
- Bài 3 chỉ **tạo** đối tượng, không gọi `fit`.

### 4.3. Ví dụ số: một preprocessor chạy trọn

Lấy bốn khách `kh` (mục 2.1) làm train, `num_cols = ["age"]`, `cat_cols = ["city"]` (cột `vip` không khai báo nên bị bỏ). Test có hai khách: `(50, "Hue")` và `(NaN, NaN)`.

```
fit trên train:
  age:  median của {20, 30, 40} = 30   → điền xong [20, 30, 30, 40]
        mean = 30,  std = √((100 + 0 + 0 + 100)/4) = √50 ≈ 7.071
  city: hay gặp nhất là HN             → điền xong [HN, DN, HN, HN]
        categories = [DN, HN]

transform           num__age  cat__city_DN  cat__city_HN
  train (20, HN)      -1.414             0             1
  train (NaN, DN)      0.000             1             0
  train (30, NaN)      0.000             0             1
  train (40, HN)       1.414             0             1
  test  (50, Hue)      2.828             0             0    ← Hue chưa gặp: khối city toàn 0
  test  (NaN, NaN)     0.000             0             1    ← điền 30 và HN học từ train
```

Kết quả là mảng NumPy: train shape `(4, 3)`, test shape `(2, 3)`.

### 4.4. Chấm điểm bằng Pipeline (bài 5)

**Cross-validation (CV)**: chia dữ liệu thành k phần (fold); mỗi lượt fit trên k − 1 fold, chấm trên fold còn lại (tập validation), rồi lấy trung bình k điểm. Hàm `cross_val_score` của sklearn làm việc này trên các bản sao, nên đối tượng bạn truyền vào giữ nguyên trạng thái (chưa fit thì vẫn chưa fit).

Lợi ích của Pipeline:

1. Không thể quên áp cùng phép biến đổi cho test.
2. `cross_val_score(model, X, y, cv=5)` fit lại **cả** preprocessor trên từng fold train → không còn leakage qua tiền xử lý trong CV.
3. Lưu một đối tượng duy nhất (`joblib.dump(model, ...)`) để triển khai. Cảnh báo: `joblib.load` có thể chạy mã tuỳ ý, chỉ nạp file bạn tin cậy.

Bài 5 ghép preprocessor của bài 3 với một mô hình bất kỳ rồi trả accuracy trên test:

```
accuracy = (số mẫu test có ŷᵢ = yᵢ) / (số mẫu test)
ví dụ:  y = [1, 0, 1, 1],  ŷ = [1, 0, 0, 1]  →  3/4 = 0.75
```

Từ đây dùng tên viết tắt: `X_tr`, `y_tr` là đầu vào và nhãn của train; `X_te`, `y_te` là của test (khối code đầu mục 4 viết đầy đủ `X_train`, `X_test`).

Mô hình được fit **đúng một lần**, trên train (không chạy CV hay fit lại trong hàm); `X_te` chỉ đi qua `predict`, `y_te` chỉ dùng để chấm. Kết quả trả về là một `float`.

## 5. Data leakage

Leakage: thông tin không có lúc dự đoán thật lọt vào quá trình huấn luyện → điểm đánh giá đẹp giả, mô hình hỏng khi triển khai.

**Leakage qua tiền xử lý.** `StandardScaler().fit(X_all)` dùng mean/std có phần đóng góp của test; `SimpleImputer` lấy median của toàn bộ; `OneHotEncoder` biết trước giá trị chỉ có ở test. Quy tắc: **mọi thứ học từ dữ liệu** (mean, std, median, danh sách giá trị, đặc trưng được chọn, siêu tham số) chỉ được học từ train. Test chỉ được `transform`, không bao giờ `fit`. **Siêu tham số** là thứ bạn chọn trước khi fit (ví dụ số láng giềng trong KNN); so các lựa chọn bằng CV trong train, không nhìn test.

```python
# SAI
X_scaled = StandardScaler().fit_transform(X)       # đã thấy test
X_tr, X_te = split(X_scaled)                       # split: hàm chia giả định

# ĐÚNG
X_tr, X_te = split(X)
scaler = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
```

**Leakage qua đặc trưng (target leakage).** Đặc trưng được ghi **sau** sự kiện cần dự đoán: dự đoán khách rời bỏ mà dùng cột "ngày huỷ hợp đồng"; dự đoán sống sót trên Titanic mà dùng số xuồng cứu sinh. Kiểm tra: lúc dự đoán thật, cột này đã có giá trị chưa?

**Leakage qua cách chia.** Cùng một khách xuất hiện ở cả train và test (khắc phục bằng chia theo nhóm, ví dụ `GroupKFold`: mọi hàng của một khách nằm chung một fold); dữ liệu chuỗi thời gian chia ngẫu nhiên khiến mô hình "nhìn thấy tương lai" (chia theo thời gian: train là quá khứ, test là tương lai).

Dấu hiệu nghi ngờ: điểm test cao bất thường, một đặc trưng quan trọng vượt trội mọi đặc trưng khác, điểm sụt mạnh khi triển khai.

## 6. Chia stratified

Chia ngẫu nhiên thuần có thể làm tỉ lệ lớp ở test lệch khỏi tổng thể, nhất là khi lớp hiếm và test nhỏ: 1000 mẫu với 2% dương, test 100 mẫu kỳ vọng 2 mẫu dương, có thể ra 0 (xác suất khoảng 12%) → không đánh giá được.

**Stratified split**: chia riêng trong từng lớp. Với lớp c có `n_c` mẫu: xáo trộn chỉ số của lớp c, đưa `round(n_c · test_size)` mẫu vào test. Tỉ lệ lớp ở train và test gần bằng tổng thể.

`round` làm tròn số đúng nửa về số chẵn (`round(2.5) = 2`, `round(3.5) = 4`); lớp quá nhỏ có thể không góp mẫu nào cho test (`round(2 × 0.2) = 0`).

Ví dụ số (thứ tự sau khi xáo là giả sử, để tính tay được):

```
vị trí:  0 1 2 3 4 5 6 7 8 9
y:       0 1 0 0 1 0 0 1 0 1        lớp 1 chiếm 4/10;  test_size = 0.25

lớp 0: vị trí [0, 2, 3, 5, 6, 8], xáo thành [5, 0, 8, 2, 6, 3];  round(6 × 0.25) = round(1.5) = 2 → test [5, 0]
lớp 1: vị trí [1, 4, 7, 9],       xáo thành [7, 1, 9, 4];        round(4 × 0.25) = 1              → test [7]

test = {0, 5, 7} (lớp 1: 1/3)    train = {1, 2, 3, 4, 6, 8, 9} (lớp 1: 3/7)
```

**Công cụ NumPy.** Ba hàm hay dùng khi làm việc với vị trí, minh hoạ riêng từng hàm trên dữ liệu không liên quan tới chia tập:

```python
import numpy as np

sky = np.array(["mưa", "nắng", "nắng", "mây", "mưa", "nắng"])   # trời của sáu ngày
temp = np.array([24, 33, 35, 28, 23, 31])                       # nhiệt độ sáu ngày đó

print(np.unique(sky))                    # các giá trị khác nhau, đã sắp xếp: ['mây' 'mưa' 'nắng']
print(np.flatnonzero(temp > 30))         # vị trí những ngày trên 30 độ: [1 2 5]

rng = np.random.default_rng(7)           # bộ sinh số ngẫu nhiên, khởi tạo bằng số 7
names = np.array(["An", "Bình", "Chi", "Dũng"])
print(rng.permutation(names))            # trả bản đã xáo; names giữ nguyên
```

Khởi tạo `rng` bằng cùng một số (ví dụ `seed`) thì chạy lại cho cùng kết quả. `np.flatnonzero` luôn trả **vị trí** 0..n−1 của các phần tử thoả điều kiện, kể cả khi điều kiện lấy từ một Series có index khác; muốn lấy hàng theo các vị trí đó từ pandas thì dùng `.iloc` (mục 1.1).

**Từ từng lớp tới hai tập (bài 4).** Mô tả và ví dụ số ở trên cho biết mỗi lớp góp mẫu nào vào test. Kết quả cuối phải thoả:

- test gồm phần test của **mọi** lớp, train là toàn bộ vị trí còn lại;
- `X` và `y` lấy bằng cùng một dãy vị trí, cùng thứ tự, và giữ kiểu đầu vào (mục 1.1);
- trả về theo thứ tự `(X_tr, X_te, y_tr, y_te)`.

Vị trí gom theo lớp đang xếp thành khối; nếu bước sau nhạy với thứ tự hàng (CV không xáo, học theo lô nhỏ ở module 10) thì nên xáo lại thứ tự bằng bộ sinh số tạo từ `seed`.

sklearn: `train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)`; trong CV dùng `StratifiedKFold` (mặc định của `cross_val_score` với mô hình phân loại khi `cv` là số nguyên). `train_test_split` làm tròn **lên** tổng số mẫu test rồi mới chia cho các lớp, nên số mẫu mỗi lớp có thể không khớp công thức trên.

---

## Câu hỏi ôn tập

1. Vì sao không được fit `StandardScaler` trên toàn bộ dữ liệu rồi mới chia train/test? Điểm test sai lệch theo hướng nào?
2. Cột `zip_code` được pandas đọc thành `int64`. Có nên scale nó như cột số không? Xử lý thế nào?
3. Khi nào nên điền thiếu bằng median thay vì mean? Khi nào nên thêm cột cờ "bị thiếu"?
4. Mô hình đạt accuracy 96% trên dữ liệu có 95% lớp 0. Đánh giá kết quả này.
5. Bạn dùng `cross_val_score` với scaler đã fit sẵn trên toàn bộ X. Sai ở đâu, sửa thế nào?
6. Hệ số tương quan Pearson giữa x và y bằng 0. Có kết luận được x và y độc lập không?
7. Vì sao `OneHotEncoder(handle_unknown="ignore")` cần thiết khi triển khai?

<details><summary>Đáp án</summary>

1. Mean/std khi đó chứa thông tin của test (leakage). Điểm test thường lạc quan hơn điểm thật khi triển khai, vì test không còn là "dữ liệu chưa từng thấy". Chia trước, fit trên train, transform cả hai.
2. Không. Mã bưu điện là nhãn, khoảng cách giữa 10000 và 70000 vô nghĩa. Đọc thành chuỗi rồi one-hot (gộp giá trị hiếm), hoặc thay bằng đặc trưng có nghĩa (vùng, khoảng cách tới trung tâm).
3. Median khi phân phối lệch hoặc có ngoại lai (mean bị kéo). Thêm cờ khi việc thiếu có thể liên quan tới nhãn (không khai thu nhập ↔ hành vi khác).
4. Baseline "luôn đoán 0" đã đạt 95% → mô hình chỉ hơn 1 điểm. Cần xem ma trận nhầm lẫn, precision/recall của lớp 1 (module 02), và chia stratified để test có đủ mẫu lớp 1.
5. Mỗi fold validation đã góp vào mean/std → điểm CV lạc quan. Gói scaler vào Pipeline cùng mô hình rồi truyền Pipeline cho `cross_val_score`, để scaler được fit lại trên từng fold train.
6. Không. Pearson chỉ đo quan hệ tuyến tính. Ví dụ x đối xứng quanh 0 và y = x² có tương quan 0 nhưng y phụ thuộc hoàn toàn vào x.
7. Dữ liệu mới luôn có thể chứa giá trị chưa gặp lúc train (chi nhánh mới, sản phẩm mới). Mặc định encoder báo lỗi và hệ thống dự đoán sập; với `"ignore"` khối one-hot của giá trị đó toàn 0.
</details>

## Bài tính tay

**B1.** Cột `income` của train: `[2, NaN, 4, 10, NaN]`. Tính `n_missing`, `pct_missing`, `n_unique`. Điền thiếu bằng median rồi chuẩn hoá (std chia n). Giá trị 10 thành bao nhiêu?

**B2.** Train có `x = [1, 2, 3]`, test có một điểm `x = 10`. (a) Fit scaler trên train, giá trị chuẩn hoá của điểm test là bao nhiêu? (b) Nếu fit scaler trên cả 4 điểm thì sao? Kết luận gì?

**B3.** Cột `city` của train: `[HN, HCM, HN, NaN, DN]`. Áp `SimpleImputer(most_frequent)` rồi `OneHotEncoder(handle_unknown="ignore")` (cột xếp theo thứ tự chữ cái). Viết vector one-hot cho hàng có NaN và cho giá trị test `Hue`.

**B4.** Dữ liệu 200 mẫu: 180 lớp 0, 20 lớp 1. Chia stratified với `test_size = 0.25`. Test có bao nhiêu mẫu mỗi lớp? Accuracy của mô hình "luôn đoán 0" trên test là bao nhiêu?

<details><summary>Đáp án</summary>

**B1.** `n_missing = 2`, `pct_missing = 2/5 = 0.4`, `n_unique = 3` (2, 4, 10; NaN không tính). Median của {2, 4, 10} là 4 → `[2, 4, 4, 10, 4]`. Mean = 24/5 = 4.8. Phương sai = (2.8² + 0.8² + 0.8² + 5.2² + 0.8²)/5 = 36.8/5 = 7.36, std ≈ 2.713. Giá trị 10 → (10 − 4.8)/2.713 ≈ 1.917.

**B2.** (a) mean = 2, std = √(2/3) ≈ 0.816 → (10 − 2)/0.816 ≈ 9.80: điểm test nằm rất xa vùng train — đúng sự thật. (b) mean = 4, std = √((9 + 4 + 1 + 36)/4) = √12.5 ≈ 3.536 → (10 − 4)/3.536 ≈ 1.70: điểm test trông bình thường. Fit trên cả test làm thay đổi cách mô hình nhìn dữ liệu bằng thông tin không có lúc triển khai.

**B3.** Giá trị hay gặp nhất là HN → NaN thành HN. Thứ tự cột: DN, HCM, HN. Hàng NaN → `[0, 0, 1]`. `Hue` chưa gặp → `[0, 0, 0]`.

**B4.** Lớp 0: round(180 × 0.25) = 45; lớp 1: round(20 × 0.25) = 5; test 50 mẫu. "Luôn đoán 0" đạt 45/50 = 90% mà không phát hiện được mẫu lớp 1 nào.
</details>

## Bài tập lập trình (`exercises.py`)

| Bài | Hàm | Kỹ năng | Đọc mục |
|---|---|---|---|
| 1 | `summarize_columns(df)` | dtype, đếm thiếu (tỉ lệ trong [0, 1]), `nunique` | 2.1 |
| 2 | `split_columns(df)` | tách cột số / phân loại theo dtype | 1.2 |
| 3 | `build_preprocessor(num_cols, cat_cols)` | `ColumnTransformer`: impute + scale, impute + one-hot | 3, 4.2, 4.3 |
| 4 | `stratified_split(X, y, test_size, seed)` | chia giữ tỉ lệ lớp bằng NumPy, `.iloc` | 1.1, 6 |
| 5 | `make_pipeline_and_score(model, X_tr, y_tr, X_te, y_te, num_cols, cat_cols)` | Pipeline, fit chỉ trên train, accuracy | 4.4, 5 |

Dữ liệu kiểm thử được sinh tổng hợp (không cần mạng): cột số và cột chữ có NaN, nhãn lệch lớp, và một thành phố chỉ xuất hiện ở test. Test kiểm tra cả leakage: model phải nhận dữ liệu đã chuẩn hoá bằng thống kê của train.

## Dùng thử scikit-learn

Toàn bộ quy trình trên dữ liệu Titanic (cần mạng lần đầu để tải từ OpenML):

```python
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# parser="liac-arff": parser mặc định (scikit-learn 1.9) lỗi với pandas 3 ở bộ dữ liệu này
df = fetch_openml("titanic", version=1, as_frame=True, parser="liac-arff").frame
df = df.drop(columns=["boat", "body", "home.dest", "name", "ticket", "cabin"])
# boat, body: ghi SAU tai nạn → target leakage. name, ticket, cabin: định danh / thiếu nhiều.
y = df.pop("survived").astype(int)

print(df.dtypes)
print(df.isna().mean().sort_values(ascending=False))
print(y.value_counts(normalize=True))                         # ~38% sống sót
print(df.assign(survived=y).groupby("sex", observed=True)["survived"].mean())

num_cols = ["pclass", "age", "sibsp", "parch", "fare"]
cat_cols = ["sex", "embarked"]

X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.2, stratify=y, random_state=0)

prep = make_column_transformer(          # như ColumnTransformer (mục 4) nhưng tự đặt tên nhóm cột
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
    (make_pipeline(SimpleImputer(strategy="most_frequent"),
                   OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cat_cols),
)
model = make_pipeline(prep, LogisticRegression(max_iter=1000))

print("CV accuracy:", cross_val_score(model, X_tr, y_tr, cv=5).mean())   # preprocessor fit lại mỗi fold
model.fit(X_tr, y_tr)
print("Test accuracy:", model.score(X_te, y_te))
print("Baseline lớp đa số:", max(y_te.mean(), 1 - y_te.mean()))
print(model[0].get_feature_names_out())      # model[0] là preprocessor; pipeline-1__: cột số, pipeline-2__: one-hot
```

Thử thêm: giữ lại cột `boat` và xem điểm test tăng vọt — đó là leakage, không phải mô hình giỏi hơn.

Muốn vậy, bỏ `"boat"` khỏi danh sách `drop` **và** thêm nó vào `cat_cols`; cột không khai báo thì bị bỏ (mục 4.2).
