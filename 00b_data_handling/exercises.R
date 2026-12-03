# Module 00b — Xử lý dữ liệu bảng (bản R). Thay mỗi dòng
#     stop(errorCondition("TODO", class = "not_implemented"))
# bằng code của bạn.
#
# Chấm bài (gõ trong Terminal, đứng ở thư mục gốc của repo):
#     Rscript run.R 00b              # chấm bài làm trong file này
#     Rscript run.R 00b -v           # in thêm traceback khi FAIL
#     Rscript run.R 00b --solution   # chạy test trên bài giải mẫu solutions.R
#
# Thử tay trong console R (gõ R trong Terminal, hoặc mở RStudio):
#     source("00b_data_handling/exercises.R")
#     kh <- data.frame(age = c(20, NA, 30, 40), city = c("HN", "DN", NA, "HN"), vip = c(TRUE, FALSE, TRUE, FALSE))
#     summarize_columns(kh)
#
# Chỉ dùng base R (không cần cài gói nào). Đọc kèm 00b_data_handling/theory_r.md.
#
# Vài điều về data.frame cần nhớ khi làm bài (theory_r.md mục 1):
# - data.frame là bảng: một list các cột cùng độ dài, mỗi cột một kiểu (numeric, integer,
#   character, logical, factor). names(df) là tên cột, nrow(df) là số hàng.
# - df[["age"]] (hoặc df$age) lấy một cột ra thành vector. df[i, ] lấy hàng theo vị trí.
# - Ô thiếu là NA (NaN cũng tính là thiếu): is.na(x) trả TRUE ở các ô đó.
# - vapply(df, f, kiểu) chạy hàm f trên TỪNG CỘT và gom kết quả thành vector có tên là tên cột,
#   ví dụ vapply(df, function(col) sum(is.na(col)), integer(1)).
#
# Bài 3 và bài 5 dùng lớp S3 theo kiểu hai bước (khác Python, nơi .fit() sửa đối tượng tại chỗ):
#     prep <- build_preprocessor(num_cols, cat_cols)    # tạo, chưa học gì
#     prep <- fit(prep, X_train)                        # fit TRẢ VỀ bản đã học; phải gán lại vào prep
#     Z <- transform_data(prep, X_new)                  # dùng thứ đã học để biến đổi
# Mỗi đối tượng là một list có class; thuộc tính đọc bằng prep$medians_, prep$categories_, ...


# Generic: fit(obj, ...) gọi fit.<class của obj>(obj, ...); transform_data tương tự. Không sửa hai dòng này.
# predict() là generic có sẵn của R, không khai lại. (Không đặt tên transform: base R đã có hàm transform.)
fit <- function(object, ...) UseMethod("fit")
transform_data <- function(object, ...) UseMethod("transform_data")


# Bài 1. Tóm tắt từng cột của data.frame.
#
# Đầu vào: df là data.frame bất kỳ (cột số, chữ, logical, factor; có thể có NA hoặc NaN).
# Việc cần làm: với mỗi cột col của df, tính
#   - dtype:       class(col)[1], ví dụ "numeric", "integer", "character", "logical", "factor".
#                  (Dùng class, không dùng typeof: typeof của factor là "integer".)
#   - n_missing:   số ô thiếu (is.na bắt cả NA lẫn NaN).
#   - pct_missing: TỈ LỆ thiếu trong [0, 1] (không nhân 100).
#   - n_unique:    số giá trị khác nhau, không tính NA (như df.nunique() của pandas).
#                  Với factor: đếm giá trị có mặt trong cột, không phải nlevels().
#   Chỉ đọc df, không sửa nó.
# Trả về: data.frame có 4 cột dtype, n_missing, pct_missing, n_unique, mỗi hàng ứng với một cột của df;
#   tên hàng (rownames) là tên cột của df, giữ thứ tự.
#
# Gợi ý: data.frame(dtype = ..., n_missing = ..., ..., row.names = names(df)).
#   unique(x) cho các giá trị khác nhau; x[!is.na(x)] bỏ ô thiếu; length() đếm phần tử.
summarize_columns <- function(df) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 2. Tách tên cột thành cột số và cột phân loại.
#
# Đầu vào: df là data.frame.
# Việc cần làm: cột col là cột SỐ khi is.numeric(col) || is.logical(col) là TRUE
#   (numeric, integer và logical; logical tính là số như bool bên pandas). Các cột còn lại
#   (character, factor, ...) là cột phân loại. Chuỗi chữ số như "007" vẫn là phân loại.
#   Chú ý: is.numeric(factor) là FALSE, nên factor tự rơi vào nhóm phân loại.
# Trả về: list(num_cols = <vector tên cột số>, cat_cols = <vector tên cột phân loại>),
#   cả hai giữ thứ tự cột như trong df.
#
# Gợi ý: một vector logical cùng độ dài names(df), rồi names(df)[mask] và names(df)[!mask].
split_columns <- function(df) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 3. Bộ tiền xử lý (bản R của ColumnTransformer trong sklearn), gồm ba hàm.
#
# Cột số:        điền thiếu bằng median của train, rồi chuẩn hoá (x - mean) / std.
# Cột phân loại: điền thiếu bằng giá trị hay gặp nhất của train, rồi one-hot.
# Đầu ra của transform_data: ma trận số, các cột số trước (theo thứ tự num_cols),
# rồi các cột one-hot (theo thứ tự cat_cols, trong mỗi cột gốc theo thứ tự sắp xếp của giá trị).
#
# 3a. build_preprocessor(num_cols, cat_cols): CHỈ TẠO, không học gì.
#   num_cols, cat_cols: vector tên cột (có thể rỗng: character(0)).
#   Trả về: structure(list(...), class = "ColumnTransformer") với các phần tử
#     num_cols, cat_cols (lưu đúng như nhận được),
#     medians_, means_, scales_, modes_, categories_ (đều là NULL: chưa fit).
build_preprocessor <- function(num_cols, cat_cols) {
  stop(errorCondition("TODO", class = "not_implemented"))
}

# 3b. fit.ColumnTransformer(object, X): học từ X (data.frame train), trả object đã điền:
#   - với mỗi cột số col (đổi sang số bằng as.numeric, để cột logical cũng chạy):
#       medians_[col]: median bỏ qua NA;
#       sau khi điền NA bằng median đó: means_[col] = mean, scales_[col] = std CHIA n
#       (sd() của R chia n - 1, không dùng); std bằng 0 (cột hằng) thì scales_[col] = 1.
#   - với mỗi cột phân loại col (đổi sang chữ bằng as.character):
#       modes_[col]: giá trị hay gặp nhất, bỏ qua NA; hoà thì lấy giá trị đứng đầu khi sắp xếp;
#       categories_[[col]]: vector các giá trị khác nhau SAU khi điền NA, đã sắp xếp.
#   medians_, means_, scales_ là vector số có tên; modes_ là vector chữ có tên; categories_ là list có tên.
#   Trả về object (người gọi phải gán lại: prep <- fit(prep, X_train)).
# Gợi ý: v <- numeric(0); v["age"] <- 30 tạo vector có tên. median(x, na.rm = TRUE).
#   x[is.na(x)] <- gia_tri điền chỗ thiếu (x là bản sao, cột trong X không đổi).
#   table(x) đếm từng giá trị (bỏ NA, tên đã sắp xếp); which.max() cho vị trí lớn nhất ĐẦU TIÊN;
#   names(bang_dem)[vi_tri] lấy ra giá trị.
#   sort(x, method = "radix") sắp xếp theo mã ký tự như sklearn (chữ hoa trước chữ thường);
#   sort(x) thường sắp theo ngôn ngữ của máy, có thể khác khi có cả "HN" và "hue".
fit.ColumnTransformer <- function(object, X, ...) {
  stop(errorCondition("TODO", class = "not_implemented"))
}

# 3c. transform_data.ColumnTransformer(object, X): biến đổi X (data.frame train hoặc test) bằng thứ đã học.
#   - cột số: điền NA bằng medians_[[col]], rồi (x - means_[[col]]) / scales_[[col]].
#   - cột phân loại: điền NA bằng modes_[[col]], rồi mỗi giá trị trong categories_[[col]] thành một cột 0/1.
#     Giá trị chưa gặp lúc fit (ví dụ "Hue" chỉ có ở test) cho cả khối one-hot của cột đó bằng 0, không báo lỗi.
#   Cột của X không có trong num_cols, cat_cols thì bỏ qua.
# Trả về: ma trận số (matrix, không phải data.frame; one-hot là 0/1 chứ không phải TRUE/FALSE) có nrow(X) hàng,
#   kể cả khi X chỉ có 1 hàng hoặc num_cols rỗng. Đặt tên cột (ví dụ "age", "city_HN") là tuỳ bạn, test không kiểm.
# Gợi ý: outer(x, lev, "==") cho ma trận logical length(x) x length(lev); nhân 1 để thành số.
#   cbind(A, B) ghép ma trận theo chiều ngang. Gom các khối vào một list rồi do.call(cbind, ds_khoi).
#   Bẫy: khi không có khối nào, do.call(cbind, list()) trả NULL; matrix(numeric(0), nrow = n, ncol = 0)
#   là ma trận n x 0 dùng làm khối đầu được.
transform_data.ColumnTransformer <- function(object, X, ...) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 4. Chia train/test giữ tỉ lệ lớp (stratified), tự cài bằng base R.
#
# Đầu vào:
#   X: ma trận hoặc data.frame, n hàng.
#   y: vector nhãn độ dài n (nhãn bất kỳ: 0/1, 1..K, chữ; có thể có tên).
#   test_size: tỉ lệ đưa vào test, mặc định 0.2.  seed: số nguyên, mặc định 0.
# Việc cần làm:
#   - Gọi set.seed(seed) một lần ở đầu hàm (đổi bộ sinh số ngẫu nhiên của cả phiên R).
#   - Với mỗi lớp c trong sort(unique(y)): lấy vị trí các mẫu lớp c, xáo trộn,
#     đưa round(n_c * test_size) vị trí đầu vào test.
#   - Test là phần test của mọi lớp; train là mọi vị trí còn lại.
#     Nên xáo lại thứ tự hai tập để các lớp không xếp thành khối (test không bắt buộc).
#   - Lấy hàng của X và phần tử của y bằng CÙNG một dãy vị trí, giữ kiểu đầu vào:
#     X[idx, , drop = FALSE] chạy cho cả ma trận lẫn data.frame và giữ dạng bảng kể cả khi X có một cột;
#     y[idx] giữ tên của y (nếu có).
# Trả về: list(X_train = , X_test = , y_train = , y_test = ).
#
# Gợi ý: which(y == c) cho các vị trí (đếm từ 1). setdiff(seq_along(y), test_idx) cho phần còn lại.
#   Xáo vector chỉ số idx bằng idx[sample.int(length(idx))].
#   Bẫy: sample(idx) khi idx chỉ có một số k >= 1 lại xáo 1..k (lớp chỉ có một mẫu sẽ sai).
#   round() của R làm tròn số đúng nửa về số chẵn, giống Python: round(2.5) là 2.
stratified_split <- function(X, y, test_size = 0.2, seed = 0) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 5. Ghép bộ tiền xử lý của bài 3 với một mô hình, trả accuracy trên test.
#
# Đầu vào:
#   model: mô hình CHƯA fit bất kỳ có method fit(model, Z, y) (trả bản đã fit) và predict(model, Z),
#          với Z là ma trận số. Test truyền vào hồi quy logistic, 1-NN và một mô hình ghi lại dữ liệu nhận được.
#   X_tr, y_tr, X_te, y_te: data.frame và vector nhãn của train, test.
#   num_cols, cat_cols: như bài 3.
# Việc cần làm:
#   - Tạo bộ tiền xử lý bằng build_preprocessor, fit nó CHỈ trên X_tr.
#   - fit model đúng một lần, trên X_tr đã biến đổi và y_tr.
#   - predict trên X_te đã biến đổi bằng bộ tiền xử lý đã fit trên train.
#   Không fit gì trên X_te hay trên dữ liệu gộp train + test.
# Trả về: một số = tỉ lệ dự đoán đúng trên (X_te, y_te).
#
# Gợi ý: fit trả bản đã fit, nên viết model <- fit(model, ...); thiếu "model <- " thì
#   predict chạy trên mô hình chưa fit. mean(y_pred == y_te) là tỉ lệ đúng.
make_pipeline_and_score <- function(model, X_tr, y_tr, X_te, y_te, num_cols, cat_cols) {
  stop(errorCondition("TODO", class = "not_implemented"))
}
