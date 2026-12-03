# Dữ liệu cho bản R

Bản Python lấy dữ liệu thẳng từ scikit-learn (`load_iris()`, …). R chuẩn không có scikit-learn, nên bốn bộ dữ liệu test cần được xuất sẵn ra CSV ở thư mục này. Test R đọc chúng qua biến `data_dir` mà `run.R` cung cấp (đường dẫn tuyệt đối tới thư mục `data/`).

| File | Hàm scikit-learn | Hàng | Đặc trưng | Nhãn `target` |
|---|---|---|---|---|
| `iris.csv` | `load_iris()` | 150 | 4 | 0, 1, 2 (setosa, versicolor, virginica) |
| `wine.csv` | `load_wine()` | 178 | 13 | 0, 1, 2 (class_0, class_1, class_2) |
| `breast_cancer.csv` | `load_breast_cancer()` | 569 | 30 | 0 = malignant, 1 = benign |
| `digits.csv` | `load_digits()` | 1797 | 64 (ảnh 8×8, giá trị 0..16) | 0..9 (chữ số) |

## Định dạng

- Hàng đầu là tên cột. Các cột đặc trưng theo đúng thứ tự `feature_names` của scikit-learn, tên đổi sang chữ thường và thay mọi ký tự khác chữ/số bằng `_` (`sepal length (cm)` → `sepal_length_cm`, `mean radius` → `mean_radius`, `od280/od315_of_diluted_wines` → `od280_od315_of_diluted_wines`). Cột cuối là `target`.
- Thứ tự hàng giữ nguyên như scikit-learn: hàng thứ i của CSV (đếm từ 1, không tính hàng tên cột) là mẫu `i - 1` bên Python.
- Số thực ghi bằng `repr()` của Python, là chuỗi ngắn nhất đọc lại đúng từng bit; số nguyên ghi không có phần thập phân. Đã kiểm trên R 4.6.2 (macOS arm64): `read.csv()` đọc ra đúng từng bit mảng `float64` của scikit-learn 1.9.1 ở cả bốn file.

## Quy ước nhãn

CSV giữ **nhãn gốc `0..K-1`** như scikit-learn, không cộng 1. Bài nào trong bản R dùng nhãn `1..K` (one-hot, softmax, chỉ số lớp) thì test tự cộng `1L` khi đọc. Bài nhị phân dùng `{0, 1}` thì dùng thẳng. Đọc trong test:

```r
d <- read.csv(file.path(data_dir, "iris.csv"), colClasses = "numeric")
X <- unname(as.matrix(d[, names(d) != "target"]))   # ma trận số thực 150 x 4
y <- as.integer(d$target)                           # 0, 1, 2
y1 <- y + 1L                                        # 1, 2, 3 cho bài dùng nhãn 1..K
```

`colClasses = "numeric"` để `digits.csv` (toàn số nguyên) cũng ra ma trận số thực như bên Python.

## Nguồn

Lấy bằng scikit-learn 1.9.1. Thông tin dưới đây chép từ thuộc tính `DESCR` của từng bộ (cũng là `sklearn/datasets/descr/*.rst`):

- **iris**: ":Creator: R.A. Fisher", ":Donor: Michael Marshall", ":Date: July, 1988". DESCR ghi dữ liệu lấy từ bài báo của Fisher (1936), giống bộ `iris` của R, khác bản trên UCI Machine Learning Repository ở hai điểm dữ liệu sai.
- **wine**: "a copy of UCI ML Wine recognition datasets", <https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data>. Original Owners: Forina, M. et al, PARVUS, Institute of Pharmaceutical and Food Analysis and Technologies, Genoa, Italy. Trích dẫn: Lichman, M. (2013). UCI Machine Learning Repository. (Các dòng ":Creator:", ":Donor:", ":Date:" trong DESCR của wine trùng nguyên văn với iris.)
- **breast_cancer**: "a copy of UCI ML Breast Cancer Wisconsin (Diagnostic) datasets". ":Creator: Dr. William H. Wolberg, W. Nick Street, Olvi L. Mangasarian", ":Donor: Nick Street", ":Date: November, 1995".
- **digits**: "a copy of the test set of the UCI ML hand-written digits datasets", <https://archive.ics.uci.edu/ml/datasets/Optical+Recognition+of+Handwritten+Digits>. ":Creator: E. Alpaydin", ":Date: July; 1998".

## Giấy phép

DESCR của cả bốn bộ **không ghi giấy phép** (đã tìm chữ "licen" trong bốn file `descr/*.rst` của scikit-learn 1.9.1: không có). Giấy phép BSD 3-Clause của scikit-learn áp cho phần mềm scikit-learn; scikit-learn không ghi giấy phép riêng cho các bộ dữ liệu này. Muốn dùng ngoài mục đích tự học hoặc phân phối lại, hãy kiểm điều khoản ở nguồn gốc (các trang UCI ở trên).

## Tạo lại

```bash
python data/export.py     # chạy từ thư mục nào cũng được; cần scikit-learn (requirements.txt)
```

Script ghi đè bốn file CSV, đọc lại và so từng giá trị với mảng của scikit-learn, sai thì dừng. Với scikit-learn 1.9.1, bốn file có SHA-256:

```
432ff316e7bfb60b70a275064b4401315cc39f09c9099d031013a23647e98687  breast_cancer.csv
9f7fca3251c178a06039990b75e3023f8b888151d2e2d4579c3ba0d2744a1d00  digits.csv
1e52d3d96ba49c50fe132731766e8b9b3d456d7b44163a4d62d2a256e19005e5  iris.csv
47946bdb6b5017961c6e2b5daa8a74b0d98779c1c66f21645d1d737eded7e8cb  wine.csv
```

## `data/ref/`: giá trị tham chiếu theo module

Dữ liệu sinh ngẫu nhiên (`make_blobs`, `make_moons`, …), chỉ số chia train/test và kết quả của scikit-learn mà test R cần đối chiếu nằm ở `data/ref/`, mỗi module một nhóm file riêng:

- `data/ref/make_NN.py` tạo mọi file `data/ref/NN_*.csv` của module `NN`. Các module hiện có: `00b`, `01`, `02`.
- Cột chỉ số (tên kết thúc bằng `_idx`) đã cộng 1, dùng thẳng trong R. Cột nhãn giữ như scikit-learn trả (thường là `0..K-1`).
