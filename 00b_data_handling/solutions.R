# Module 00b — Bài giải mẫu (bản R).
#
# Chấm: Rscript run.R 00b --solution


# Generic dùng chung trong module: fit(obj, X, ...) trả bản đã fit; transform_data(obj, X) biến đổi X.
# predict() là generic có sẵn của R (gói stats), không khai lại.
fit <- function(object, ...) UseMethod("fit")
transform_data <- function(object, ...) UseMethod("transform_data")


# Bài 1. Tóm tắt từng cột của data.frame.
summarize_columns <- function(df) {
  n_missing <- vapply(df, function(col) sum(is.na(col)), integer(1))   # is.na bắt cả NA lẫn NaN
  data.frame(
    dtype = vapply(df, function(col) class(col)[1], character(1)),     # factor là "factor"
    n_missing = n_missing,
    pct_missing = n_missing / nrow(df),                                # tỉ lệ trong [0, 1], không phải %
    n_unique = vapply(df, function(col) length(unique(col[!is.na(col)])), integer(1)),
    row.names = names(df)
  )
}


# Bài 2. Tách tên cột thành cột số và cột phân loại.
split_columns <- function(df) {
  is_num <- vapply(df, function(col) is.numeric(col) || is.logical(col), logical(1))
  list(num_cols = names(df)[is_num], cat_cols = names(df)[!is_num])
}


# Bài 3. Bộ tiền xử lý: điền thiếu + chuẩn hoá cho cột số, điền thiếu + one-hot cho cột phân loại.
build_preprocessor <- function(num_cols, cat_cols) {
  structure(
    list(num_cols = num_cols, cat_cols = cat_cols,
         medians_ = NULL, means_ = NULL, scales_ = NULL, modes_ = NULL, categories_ = NULL),
    class = "ColumnTransformer"
  )
}

# Giá trị hay gặp nhất; hoà thì lấy giá trị đứng đầu khi sắp xếp (như SimpleImputer).
most_frequent <- function(x) {
  counts <- table(x)                                   # table bỏ NA, tên đã sắp xếp
  names(counts)[which.max(counts)]                     # which.max lấy vị trí đầu khi hoà
}

fit.ColumnTransformer <- function(object, X, ...) {
  object$medians_ <- object$means_ <- object$scales_ <- numeric(0)
  for (col in object$num_cols) {
    x <- as.numeric(X[[col]])
    med <- median(x, na.rm = TRUE)
    x[is.na(x)] <- med
    mu <- mean(x)
    s <- sqrt(mean((x - mu)^2))                        # std chia n như StandardScaler
    object$medians_[col] <- med
    object$means_[col] <- mu
    object$scales_[col] <- if (s == 0) 1 else s
  }
  object$modes_ <- character(0)
  object$categories_ <- list()
  for (col in object$cat_cols) {
    x <- as.character(X[[col]])
    mode <- most_frequent(x)
    x[is.na(x)] <- mode
    object$modes_[col] <- mode
    object$categories_[[col]] <- sort(unique(x), method = "radix")   # thứ tự mã ký tự như sklearn
  }
  object                                               # trả bản đã fit: người gọi gán lại
}

transform_data.ColumnTransformer <- function(object, X, ...) {
  if (is.null(object$categories_)) stop("ColumnTransformer chưa fit: gọi prep <- fit(prep, X_train) trước")
  n <- nrow(X)
  blocks <- list()
  for (col in object$num_cols) {
    x <- as.numeric(X[[col]])
    x[is.na(x)] <- object$medians_[[col]]
    z <- matrix((x - object$means_[[col]]) / object$scales_[[col]], ncol = 1, dimnames = list(NULL, col))
    blocks[[length(blocks) + 1]] <- z
  }
  for (col in object$cat_cols) {
    x <- as.character(X[[col]])
    x[is.na(x)] <- object$modes_[[col]]
    lev <- object$categories_[[col]]
    onehot <- outer(x, lev, "==") * 1                  # giá trị lạ: cả hàng toàn 0
    dim(onehot) <- c(n, length(lev))                   # giữ dạng ma trận cả khi n = 1
    colnames(onehot) <- paste0(col, "_", lev)
    blocks[[length(blocks) + 1]] <- onehot
  }
  # Khối rỗng n x 0 đứng đầu: num_cols và cat_cols đều rỗng thì vẫn ra ma trận n x 0.
  do.call(cbind, c(list(matrix(numeric(0), nrow = n, ncol = 0)), blocks))
}


# Bài 4. Chia train/test giữ tỉ lệ lớp.
stratified_split <- function(X, y, test_size = 0.2, seed = 0) {
  set.seed(seed)
  test_idx <- integer(0)
  for (cls in sort(unique(y))) {
    idx_c <- which(y == cls)
    idx_c <- idx_c[sample.int(length(idx_c))]          # xáo trong từng lớp (tránh bẫy sample(x) khi length 1)
    n_test_c <- round(length(idx_c) * test_size)
    test_idx <- c(test_idx, idx_c[seq_len(n_test_c)])
  }
  test_idx <- test_idx[sample.int(length(test_idx))]
  train_idx <- setdiff(seq_along(y), test_idx)
  train_idx <- train_idx[sample.int(length(train_idx))]
  list(
    X_train = X[train_idx, , drop = FALSE],            # chạy cho cả ma trận lẫn data.frame
    X_test  = X[test_idx, , drop = FALSE],
    y_train = y[train_idx],
    y_test  = y[test_idx]
  )
}


# Bài 5. Ghép bộ tiền xử lý với mô hình, trả accuracy trên test.
make_pipeline_and_score <- function(model, X_tr, y_tr, X_te, y_te, num_cols, cat_cols) {
  prep <- fit(build_preprocessor(num_cols, cat_cols), X_tr)      # chỉ thấy X_tr: không leakage
  model <- fit(model, transform_data(prep, X_tr), y_tr)
  y_pred <- predict(model, transform_data(prep, X_te))           # test chỉ transform bằng thống kê train
  mean(y_pred == y_te)
}
