# Test cho module 00b (bản R). Bộ chấm run.R gọi từng hàm test_*(m) theo thứ tự trong file;
# m là environment chứa các hàm của bài làm, gọi bằng m$ten_ham(...).
# Biến data_dir (đường dẫn tuyệt đối tới data/) do run.R đặt sẵn.


# ---- Hàm phụ cho test ----

# Dừng test với thông báo msg nếu ok không phải đúng một giá trị TRUE.
assert_true <- function(ok, msg = "điều kiện kiểm tra sai") {
  if (!isTRUE(ok)) stop(errorCondition(msg, class = "assertion_error", call = sys.call(-1)))
}

# Giống np.allclose: |a - b| <= atol + rtol * |b| ở mọi phần tử; b có thể là một số.
# Khác np.allclose: a rỗng chỉ khớp b rỗng.
all_close <- function(a, b, atol = 1e-8, rtol = 1e-5) {
  a <- as.numeric(a)
  b <- as.numeric(b)
  if (length(b) == 1 && length(a) > 0) b <- rep(b, length(a))
  length(a) == length(b) && isTRUE(all(abs(a - b) <= atol + rtol * abs(b)))
}

# Kiểm out là list có đủ các tên fields.
assert_named_list <- function(out, fields, fn_name) {
  assert_true(is.list(out) && all(fields %in% names(out)),
              sprintf("%s phải trả về list có tên: %s", fn_name, paste(fields, collapse = ", ")))
}

# Kiểm Z là ma trận số thường (double hoặc integer; không phải data.frame, không phải logical) có n hàng, d cột.
assert_numeric_matrix <- function(Z, n, d, what) {
  assert_true(is.matrix(Z) && is.numeric(Z),
              sprintf("%s phải là ma trận số (matrix; không phải data.frame, list hay ma trận TRUE/FALSE)", what))
  assert_true(identical(dim(Z), c(as.integer(n), as.integer(d))),
              sprintf("%s phải có kích thước %d x %d, đang là %s", what, n, d, paste(dim(Z), collapse = " x ")))
}

# Std chia n (ddof = 0) của từng cột, tính độc lập với bài làm.
col_std_n <- function(X) sqrt(colMeans(sweep(X, 2, colMeans(X))^2))

NUM <- c("age", "income", "n_items")
CAT <- c("city", "plan")
FITTED_FIELDS <- c("medians_", "means_", "scales_", "modes_", "categories_")


# ---- Đọc dữ liệu ----

# File tham chiếu trong data/ref/ của module (tạo bằng data/ref/make_00b.py).
read_ref <- function(file, ...) read.csv(file.path(data_dir, "ref", file), ...)

# 400 khách hàng tổng hợp, sinh y hệt _make_data() của test.py: cột số và cột chữ có ô thiếu (NA),
# nhãn y lệch lớp (~30% là 1). X là data.frame 5 cột (age, city, income, plan, n_items).
read_customers <- function() {
  d <- read_ref("00b_customers.csv", na.strings = "",
                colClasses = c("numeric", "character", "numeric", "character", "integer", "integer"))
  list(X = d[, c("age", "city", "income", "plan", "n_items")], y = d$target)
}

# Như _train_test() của test.py: chia cố định 300/100; 5 hàng test đầu có city "Hue" (chỉ có ở test),
# hàng test thứ 6 thiếu cả age lẫn income.
train_test <- function() {
  d <- read_customers()
  X_tr <- d$X[1:300, ]
  X_te <- d$X[301:400, ]
  X_te$city[1:5] <- "Hue"
  X_te[6, c("age", "income")] <- NA
  list(X_tr = X_tr, X_te = X_te, y_tr = d$y[1:300], y_te = d$y[301:400])
}

# Đầu ra của ColumnTransformer tham chiếu của scikit-learn trên đúng train/test ở trên (300 x 8, 100 x 8).
sklearn_output <- function() {
  list(R_tr = unname(as.matrix(read_ref("00b_sk_train.csv"))),
       R_te = unname(as.matrix(read_ref("00b_sk_test.csv"))))
}

# Dữ liệu khách hàng sinh bằng bộ sinh số của R (cùng dạng _make_data nhưng số khác Python).
make_customers <- function(n, seed) {
  set.seed(seed)
  age <- rnorm(n, 40, 12)
  income <- rlnorm(n, 3, 0.6)
  n_items <- sample.int(10, n, replace = TRUE) - 1L
  city <- sample(c("HN", "HCM", "DN"), n, replace = TRUE, prob = c(0.5, 0.3, 0.2))
  plan <- sample(c("basic", "pro"), n, replace = TRUE, prob = c(0.7, 0.3))
  logit <- 0.1 * (age - 40) + 1.2 * (city == "HN") - 1.0 * (plan == "pro") + 0.15 * n_items - 2.2
  y <- as.integer(runif(n) < 1 / (1 + exp(-logit)))
  age[runif(n) < 0.1] <- NA
  income[runif(n) < 0.05] <- NA
  city[runif(n) < 0.08] <- NA
  list(X = data.frame(age = age, city = city, income = income, plan = plan, n_items = n_items), y = y)
}


# ---- Mô hình đưa vào make_pipeline_and_score ----
#
# Python truyền LogisticRegression, DecisionTreeClassifier và một Spy vào hàm bài làm. Bản R dùng ba
# lớp S3 khai tại đây: Glm00b (hồi quy logistic bằng glm), OneNN00b (1 láng giềng gần nhất, nhớ thuộc
# lòng train), Spy00b (ghi lại ma trận nhận được). Method gán THẲNG vào m (use_models00b), vì code bài
# làm nằm trong m và không thấy hàm khai trong environment của test.

# Hồi quy logistic không phạt, fit bằng glm(family = binomial). Khối one-hot có cột trùng thông tin với
# hệ số chặn nên glm cho NA ở vài hệ số; đặt NA = 0 (tương đương bỏ cột đó) khi dự đoán.
Glm00b <- function() structure(list(coef = NULL), class = "Glm00b")

glm00b_fit <- function(object, X, y, ...) {
  Z <- unname(as.matrix(X))
  object$coef <- coef(glm(y ~ Z, family = binomial()))
  object
}

glm00b_predict <- function(object, X, ...) {
  if (is.null(object$coef)) stop("predict trên Glm00b chưa fit: nhớ gán lại model <- fit(model, X, y)", call. = FALSE)
  b <- object$coef
  b[is.na(b)] <- 0
  as.integer(drop(cbind(1, unname(as.matrix(X))) %*% b) > 0)
}

# 1 láng giềng gần nhất (khoảng cách Euclid); hoà thì lấy điểm train đứng trước.
OneNN00b <- function() structure(list(X = NULL, y = NULL), class = "OneNN00b")

onenn00b_fit <- function(object, X, y, ...) {
  object$X <- unname(as.matrix(X))
  object$y <- y
  object
}

onenn00b_predict <- function(object, X, ...) {
  if (is.null(object$X)) stop("predict trên OneNN00b chưa fit: nhớ gán lại model <- fit(model, X, y)", call. = FALSE)
  X <- unname(as.matrix(X))
  D <- outer(rowSums(X^2), rowSums(object$X^2), "+") - 2 * X %*% t(object$X)
  object$y[max.col(-D, ties.method = "first")]
}

# Ghi lại đúng ma trận mô hình nhận được; luôn đoán lớp 0. Nhật ký nằm trong environment (dùng chung
# giữa các bản sao của đối tượng S3).
Spy00b <- function() {
  log <- new.env()
  log$fits <- list()
  log$preds <- list()
  structure(list(log = log, fitted = FALSE), class = "Spy00b")
}

spy00b_fit <- function(object, X, y, ...) {
  object$log$fits[[length(object$log$fits) + 1]] <- list(Z = X, y = y)
  object$fitted <- TRUE
  object
}

spy00b_predict <- function(object, X, ...) {
  if (!isTRUE(object$fitted)) {
    stop("predict được gọi trên mô hình chưa fit: nhớ gán lại model <- fit(model, X, y)", call. = FALSE)
  }
  object$log$preds[[length(object$log$preds) + 1]] <- X
  rep(0L, NROW(X))
}

# Gọi ở đầu mỗi test dùng các mô hình trên, trước khi đưa chúng vào hàm bài làm.
use_models00b <- function(m) {
  m$fit.Glm00b <- glm00b_fit
  m$predict.Glm00b <- glm00b_predict
  m$fit.OneNN00b <- onenn00b_fit
  m$predict.OneNN00b <- onenn00b_predict
  m$fit.Spy00b <- spy00b_fit
  m$predict.Spy00b <- spy00b_predict
}

# Accuracy tham chiếu: model (mô hình test) fit trên đầu ra train của sklearn, chấm trên test hoặc train.
reference_scores <- function(model, sk, y_tr, y_te) {
  fitted <- fit(model, sk$R_tr, y_tr)
  list(test = mean(predict(fitted, sk$R_te) == y_te), train = mean(predict(fitted, sk$R_tr) == y_tr))
}


# ---- Test ----

test_summarize_columns <- function(m) {
  df <- data.frame(
    a = c(1, NaN, 3, 3, NA),                                         # NaN và NA đều là thiếu
    b = c("x", NA, "y", "x", "x"),
    c = 1:5,
    d = factor(c("u", "v", NA, "u", "u"), levels = c("u", "v", "w"))  # mức "w" không xuất hiện
  )
  before <- df
  out <- m$summarize_columns(df)
  assert_true(is.data.frame(out), "phải trả về data.frame")
  assert_true(identical(rownames(out), c("a", "b", "c", "d")),
              "tên hàng (rownames) phải là tên cột của df, giữ thứ tự")
  for (col in c("dtype", "n_missing", "pct_missing", "n_unique")) {
    assert_true(col %in% names(out), sprintf("thiếu cột '%s'", col))
  }
  expected_dtype <- vapply(before, function(col) class(col)[1], character(1), USE.NAMES = FALSE)
  assert_true(identical(expected_dtype, c("numeric", "character", "integer", "factor")),
              "(lỗi của chính test: kiểu cột đầu vào khác dự kiến)")
  assert_true(identical(as.character(out$dtype), expected_dtype),
              "dtype sai: dùng class(col)[1] (factor là \"factor\"; typeof() cho \"double\", \"integer\")")
  assert_true(identical(as.numeric(out$n_missing), c(2, 1, 0, 1)), "n_missing sai (is.na bắt cả NA lẫn NaN)")
  assert_true(all_close(out$pct_missing, c(0.4, 0.2, 0.0, 0.2)),
              "pct_missing phải là tỉ lệ trong [0, 1] (không nhân 100)")
  assert_true(identical(as.numeric(out$n_unique), c(2, 2, 5, 2)),
              paste("n_unique phải như df.nunique(): không đếm NA hay NaN (as.character(NaN) là chuỗi \"NaN\", không phải NA);",
                    "factor chỉ đếm giá trị có mặt, không phải nlevels"))
  assert_true(identical(df, before), "không được sửa df đầu vào")
}


test_summarize_columns_matches_pandas <- function(m) {
  X <- read_customers()$X
  out <- m$summarize_columns(X)
  pd <- read_ref("00b_summary.csv")                                 # kết quả của pandas trên cùng dữ liệu
  assert_true(identical(rownames(out), names(X)) && identical(pd$column, names(X)),
              "tên hàng phải là tên cột của X, giữ thứ tự")
  assert_true(identical(as.numeric(out$n_missing), as.numeric(pd$n_missing)), "n_missing khác X.isna().sum()")
  assert_true(identical(as.numeric(out$n_missing), as.numeric(colSums(is.na(X)))), "n_missing khác colSums(is.na(X))")
  assert_true(all_close(out$pct_missing, pd$pct_missing), "pct_missing khác X.isna().mean()")
  assert_true(identical(as.numeric(out$n_unique), as.numeric(pd$n_unique)), "n_unique khác X.nunique()")
}


test_split_columns <- function(m) {
  df <- data.frame(
    city = c("HN", "DN"),
    age = c(30.5, NA),
    plan = factor(c("basic", "pro")),
    n_items = c(1L, 2L),
    code = c("007", "042"),             # chuỗi chữ số vẫn là phân loại
    income = c(1, 2),
    is_vip = c(TRUE, FALSE)             # logical: quy ước tính là cột số (như bool bên pandas)
  )
  out <- m$split_columns(df)
  assert_named_list(out, c("num_cols", "cat_cols"), "split_columns")
  num_cols <- as.character(out$num_cols)
  cat_cols <- as.character(out$cat_cols)
  assert_true(identical(num_cols, c("age", "n_items", "income", "is_vip")),
              sprintf("cột số sai hoặc sai thứ tự (integer và logical cũng là cột số): %s",
                      paste(num_cols, collapse = ", ")))
  assert_true(identical(cat_cols, c("city", "plan", "code")),
              sprintf("cột phân loại sai hoặc sai thứ tự (factor là phân loại): %s", paste(cat_cols, collapse = ", ")))
}


test_build_preprocessor_unfitted <- function(m) {
  ct <- m$build_preprocessor(NUM, CAT)
  assert_true(is.list(ct) && inherits(ct, "ColumnTransformer"),
              "phải trả về list có class \"ColumnTransformer\" (structure(list(...), class = ...))")
  assert_true(identical(as.character(ct$num_cols), NUM) && identical(as.character(ct$cat_cols), CAT),
              "phải lưu num_cols và cat_cols vào ct$num_cols, ct$cat_cols")
  learned <- names(ct)[endsWith(names(ct), "_")]
  set <- learned[!vapply(ct[learned], is.null, logical(1))]
  assert_true(length(set) == 0,
              sprintf("build_preprocessor chỉ tạo, không được fit: %s phải là NULL", paste(set, collapse = ", ")))
}


test_build_preprocessor_matches_sklearn <- function(m) {
  tt <- train_test()
  sk <- sklearn_output()
  # Thêm một cột số và một cột chữ không khai báo trong NUM, CAT: đề bài 3 yêu cầu bỏ qua chúng.
  tt$X_tr$extra_num <- seq_len(nrow(tt$X_tr))
  tt$X_tr$extra_chr <- rep(c("a", "b"), length.out = nrow(tt$X_tr))
  tt$X_te$extra_num <- seq_len(nrow(tt$X_te))
  tt$X_te$extra_chr <- rep(c("a", "b"), length.out = nrow(tt$X_te))
  ct <- m$build_preprocessor(NUM, CAT)
  fitted <- fit(ct, tt$X_tr)
  assert_true(inherits(fitted, "ColumnTransformer"), "fit phải trả lại đối tượng ColumnTransformer")
  for (f in FITTED_FIELDS) {
    assert_true(!is.null(fitted[[f]]), sprintf("sau fit, %s phải có giá trị (thứ học từ train)", f))
    assert_true(is.null(ct[[f]]), "fit không sửa được ct gốc: nhớ gán lại ct <- fit(ct, X_tr)")
  }
  Z_tr <- transform_data(fitted, tt$X_tr)
  Z_te <- transform_data(fitted, tt$X_te)            # 'Hue' chưa gặp: không được báo lỗi
  assert_true(identical(dim(sk$R_tr), c(300L, 8L)), "(lỗi của chính test: tham chiếu sklearn sai kích thước)")
  assert_numeric_matrix(Z_tr, 300, 8,
                        "transform_data(train) (3 số + 3 city + 2 plan; cột không có trong num_cols, cat_cols phải bị bỏ)")
  assert_numeric_matrix(Z_te, 100, 8, "transform_data(test)")
  assert_true(all(is.finite(Z_te)), "còn NA: thiếu bước điền thiếu")
  assert_true(all_close(Z_tr, sk$R_tr), "train biến đổi khác sklearn (median → chuẩn hoá chia n; mode → one-hot)")
  assert_true(all_close(Z_te, sk$R_te), "test biến đổi khác sklearn")
  k <- length(NUM)
  assert_true(all_close(Z_te[1:5, k + 1:3], 0),
              "giá trị chưa gặp ('Hue') phải ra toàn 0 trong khối one-hot city")
  # Hoà giá trị hay gặp nhất (HN và DN cùng 2 lần): như SimpleImputer, lấy giá trị đứng đầu khi sắp xếp (DN).
  tie <- data.frame(city = c("HN", "DN", "DN", "HN", NA))
  Z_tie <- transform_data(fit(m$build_preprocessor(character(0), "city"), tie), tie)
  assert_true(all_close(Z_tie, cbind(c(0, 1, 1, 0, 1), c(1, 0, 0, 1, 0))),
              "hoà giá trị hay gặp nhất: điền bằng giá trị đứng đầu khi sắp xếp (DN), cột one-hot là DN, HN")
}


test_build_preprocessor_output_is_dense <- function(m) {
  # Bên Python test này bắt lỗi quên sparse_output=False (ra ma trận thưa). Base R không có ma trận thưa,
  # nên ở đây chỉ kiểm: num_cols rỗng vẫn chạy, đầu ra là ma trận số thường, cột one-hot theo thứ tự sắp xếp.
  levels <- letters[1:6]
  X <- data.frame(c = c(levels, levels, "a", "b"))
  ct <- fit(m$build_preprocessor(character(0), "c"), X)   # không có cột số: bỏ qua nhánh số, không lỗi
  Z <- transform_data(ct, X)
  expected <- outer(X$c, levels, "==") * 1
  assert_numeric_matrix(Z, 14, 6, "transform_data")
  assert_true(all_close(Z, expected), "one-hot sai (thứ tự cột = thứ tự sắp xếp của các giá trị)")
  one <- transform_data(ct, X[3, , drop = FALSE])          # một hàng vẫn là ma trận 1 x 6
  assert_numeric_matrix(one, 1, 6, "transform_data của một hàng (drop = FALSE)")
  assert_true(all_close(one, c(0, 0, 1, 0, 0, 0)), "one-hot của một hàng sai")
}


test_preprocessor_uses_train_statistics <- function(m) {
  tt <- train_test()
  ct <- fit(m$build_preprocessor(NUM, CAT), tt$X_tr)
  Z_tr <- transform_data(ct, tt$X_tr)
  Z_te <- transform_data(ct, tt$X_te)
  k <- length(NUM)
  assert_numeric_matrix(Z_tr, 300, 8, "transform_data(train)")
  assert_true(all_close(colMeans(Z_tr[, 1:k]), 0, atol = 1e-9), "cột số của train phải có mean 0")
  assert_true(all_close(col_std_n(Z_tr[, 1:k]), 1, atol = 1e-9),
              "cột số của train phải có std (chia n) bằng 1; sd() của R chia n - 1")
  for (j in seq_along(NUM)) {
    col <- NUM[j]
    x_tr <- as.numeric(tt$X_tr[[col]])
    med <- median(x_tr, na.rm = TRUE)
    filled <- ifelse(is.na(x_tr), med, x_tr)
    x_te <- as.numeric(tt$X_te[[col]])
    expected <- (ifelse(is.na(x_te), med, x_te) - mean(filled)) / sqrt(mean((filled - mean(filled))^2))
    assert_true(all_close(Z_te[, j], expected), sprintf("cột %s: test phải dùng median/mean/std của TRAIN", col))
  }
  # Cột hằng số trên train (std = 0): dùng mẫu số 1, cột train thành toàn 0, không chia cho 0.
  const_tr <- data.frame(x = c(5, 5, NA, 5), z = c(1, 2, 3, 4))
  ct2 <- fit(m$build_preprocessor(c("x", "z"), character(0)), const_tr)
  Z2_tr <- transform_data(ct2, const_tr)
  Z2_te <- transform_data(ct2, data.frame(x = 7, z = 2.5))
  assert_true(all(is.finite(Z2_tr)) && all_close(Z2_tr[, 1], 0, atol = 1e-12),
              "cột hằng trên train (std = 0): thay std bằng 1, cột train thành toàn 0 (không chia cho 0)")
  assert_true(all(is.finite(Z2_te)) && all_close(Z2_te, c(2, 0)), "cột hằng: test (x = 7) thành (7 - 5) / 1 = 2")
}


test_stratified_split_proportions <- function(m) {
  # c(20, 2): lớp 2 mẫu có round(2 x 0.2) = 0 nên không góp mẫu nào vào test (bẫy: 1:0 trong R là c(1, 0)).
  for (counts in list(c(50, 30, 20), c(7, 13, 5), c(120, 15), c(20, 2))) {
    y <- rep(seq_along(counts) - 1L, counts)                  # nhãn 0..K-1 như Python
    n <- length(y)
    X <- cbind(seq_len(n), seq_len(n) * 10)                   # cột 1 = vị trí hàng: lần ra hàng gốc
    out <- m$stratified_split(X, y, test_size = 0.2, seed = 0)
    assert_named_list(out, c("X_train", "X_test", "y_train", "y_test"), "stratified_split")
    assert_true(is.matrix(out$X_train) && is.matrix(out$X_test) && ncol(out$X_test) == 2,
                "X là ma trận thì X_train, X_test phải là ma trận (drop = FALSE)")
    assert_true(nrow(out$X_train) == length(out$y_train) && nrow(out$X_test) == length(out$y_test))
    ids <- c(out$X_train[, 1], out$X_test[, 1])
    assert_true(identical(as.integer(sort(ids)), seq_len(n)), "mất hoặc trùng mẫu")
    assert_true(identical(y[out$X_train[, 1]], out$y_train) && identical(y[out$X_test[, 1]], out$y_test),
                "X và y bị lệch nhau")
    test_counts <- as.vector(table(factor(out$y_test, levels = seq_along(counts) - 1L)))
    assert_true(all(abs(test_counts - 0.2 * counts) < 1),
                sprintf("tỉ lệ lớp ở test (%s) không giữ được (%s) x 0.2",
                        paste(test_counts, collapse = ", "), paste(counts, collapse = ", ")))
    assert_true(all(test_counts == round(0.2 * counts)),
                sprintf(paste("mỗi lớp góp đúng round(n_c x 0.2) mẫu vào test: mong đợi (%s), thấy (%s)",
                              "(khi số cần lấy là 0: idx[1:0] vẫn lấy một mẫu, idx[seq_len(0)] thì không)"),
                        paste(round(0.2 * counts), collapse = ", "), paste(test_counts, collapse = ", ")))
  }
  # Lớp chỉ có một mẫu, nằm ở hàng 12, nhãn chữ: round(1 x 0.6) = 1 nên mẫu đó phải vào test.
  # Bẫy: sample(12) xáo 1..12 chứ không phải vector c(12).
  y <- c(rep("a", 11), "b")
  X <- cbind(1:12, (1:12) * 10)
  out <- m$stratified_split(X, y, test_size = 0.6, seed = 0)
  assert_true(identical(y[out$X_test[, 1]], out$y_test) && identical(y[out$X_train[, 1]], out$y_train),
              "lớp một mẫu: X và y lệch nhau (xáo vector chỉ số bằng idx[sample.int(length(idx))], không dùng sample(idx))")
  assert_true(12 %in% out$X_test[, 1] && sum(out$y_test == "a") == 7,
              "lớp một mẫu với test_size 0.6: mẫu đó phải vào test; lớp 'a' góp round(11 x 0.6) = 7 mẫu")
}


test_stratified_split_pandas <- function(m) {
  d <- make_customers(200, seed = 3)
  X <- d$X
  rownames(X) <- 1000:1199                                    # tên hàng không phải 1..n: phải lấy theo vị trí
  y <- setNames(d$y, rownames(X))
  out <- m$stratified_split(X, y, test_size = 0.25, seed = 1)
  assert_named_list(out, c("X_train", "X_test", "y_train", "y_test"), "stratified_split")
  assert_true(is.data.frame(out$X_train) && is.data.frame(out$X_test), "X là data.frame thì giữ data.frame")
  assert_true(is.null(dim(out$y_train)) && is.null(dim(out$y_test)), "y_train, y_test phải là vector")
  assert_true(identical(names(out$X_train), names(X)), "phải giữ đủ các cột, đúng thứ tự")
  assert_true(identical(rownames(out$X_train), names(out$y_train)) &&
                identical(rownames(out$X_test), names(out$y_test)), "X và y bị lệch nhau")
  all_ids <- c(rownames(out$X_train), rownames(out$X_test))
  assert_true(length(all_ids) == 200 && setequal(all_ids, rownames(X)), "mất hoặc trùng mẫu")
  for (cls in c(0, 1)) {
    n_c <- sum(y == cls)
    assert_true(abs(sum(out$y_test == cls) - 0.25 * n_c) < 1, sprintf("lớp %d không giữ tỉ lệ ở test", cls))
  }
}


test_stratified_split_seed_and_shuffle <- function(m) {
  y <- rep(c(0, 1), c(80, 20))
  X <- matrix(0:99, ncol = 1)                                 # một cột: bẫy drop
  test_ids <- function(seed) {
    out <- m$stratified_split(X, y, test_size = 0.2, seed = seed)
    assert_true(is.matrix(out$X_train) && is.matrix(out$X_test),
                "X một cột: X_train và X_test vẫn phải là ma trận (drop = FALSE)")
    sort(out$X_test[, 1])
  }
  assert_true(identical(test_ids(0), test_ids(0)), "cùng seed phải cho cùng kết quả")
  assert_true(!identical(test_ids(0), test_ids(1)), "seed khác phải cho cách chia khác")
  head_per_class <- c(0:15, 80:83)
  assert_true(!identical(as.numeric(test_ids(0)), as.numeric(head_per_class)),
              "phải xáo trộn trong từng lớp, không lấy mẫu đầu")
}


test_make_pipeline_and_score_matches_sklearn <- function(m) {
  # Python dùng LogisticRegression; bản R dùng Glm00b (glm, family = binomial) và so với chính Glm00b
  # fit trên đầu ra của ColumnTransformer sklearn.
  use_models00b(m)
  tt <- train_test()
  acc <- m$make_pipeline_and_score(Glm00b(), tt$X_tr, tt$y_tr, tt$X_te, tt$y_te, NUM, CAT)
  ref <- reference_scores(Glm00b(), sklearn_output(), tt$y_tr, tt$y_te)
  assert_true(is.double(acc) && length(acc) == 1 && is.null(dim(acc)), "phải trả về một số thực")
  assert_true(abs(acc - ref$test) < 1e-12, sprintf("accuracy %s, mong đợi %s", format(acc), format(ref$test)))
  assert_true(abs(ref$test - ref$train) > 1e-9, "dữ liệu kiểm thử chưa phân biệt được accuracy train và test")
}


test_make_pipeline_score_is_on_test_not_train <- function(m) {
  # 1-NN nhớ thuộc lòng train (accuracy train = 1), accuracy test thấp hơn nhiều: cài trả accuracy trên
  # train (hoặc trộn train/test) sẽ lệch rõ. Bản Python dùng cây không giới hạn độ sâu cho việc này.
  use_models00b(m)
  tt <- train_test()
  acc <- m$make_pipeline_and_score(OneNN00b(), tt$X_tr, tt$y_tr, tt$X_te, tt$y_te, NUM, CAT)
  ref <- reference_scores(OneNN00b(), sklearn_output(), tt$y_tr, tt$y_te)
  assert_true(ref$train - ref$test > 0.2, "dữ liệu kiểm thử chưa phân biệt được accuracy train và test")
  assert_true(is.double(acc) && length(acc) == 1 && abs(acc - ref$test) < 1e-12,
              sprintf("accuracy %s, mong đợi %s (accuracy trên train của 1-NN là %s: tính nhầm trên train?)",
                      format(acc), format(ref$test), format(ref$train)))
}


test_make_pipeline_no_leakage <- function(m) {
  use_models00b(m)
  tt <- train_test()
  spy <- Spy00b()
  acc <- m$make_pipeline_and_score(spy, tt$X_tr, tt$y_tr, tt$X_te, tt$y_te, NUM, CAT)
  fits <- spy$log$fits
  preds <- spy$log$preds
  assert_true(length(fits) == 1, sprintf("model phải fit đúng 1 lần, thấy %d", length(fits)))
  Z_fit <- fits[[1]]$Z
  assert_true(is.matrix(Z_fit) && nrow(Z_fit) == nrow(tt$X_tr) && identical(as.integer(fits[[1]]$y), tt$y_tr),
              "model chỉ được fit trên train (ma trận 300 hàng, nhãn y_tr)")
  sk <- sklearn_output()
  k <- length(NUM)
  assert_true(ncol(Z_fit) >= k && all_close(Z_fit[, 1:k], sk$R_tr[, 1:k]),
              "cột số model nhận lúc fit khác bản fit trên train (leakage: preprocessor đã thấy X_te?)")
  assert_true(identical(dim(Z_fit), dim(sk$R_tr)) && all_close(Z_fit, sk$R_tr),
              "model phải nhận X_tr đã qua preprocessor fit CHỈ trên train (giá trị chỉ có ở test không được thành cột)")
  ok_pred <- vapply(preds, function(Z) {
    is.matrix(Z) && identical(dim(Z), dim(sk$R_te)) && all_close(Z, sk$R_te)
  }, logical(1))
  assert_true(any(ok_pred),
              "X_te phải được transform bằng thống kê của TRAIN (leakage: fit preprocessor trên test hoặc train + test)")
  assert_true(abs(acc - mean(tt$y_te == 0)) < 1e-12, "accuracy phải tính trên (X_te, y_te)")
}
