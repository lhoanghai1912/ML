# Test cho module 01 (bản R). Bộ chấm run.R gọi từng hàm test_*(m) theo thứ tự trong file;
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

# Kiểm v là vector số thường (không có dim) độ dài n.
assert_vector <- function(v, n, what) {
  assert_true(is.numeric(v) && is.null(dim(v)) && length(v) == n,
              sprintf("%s phải là vector số thường độ dài %d (không phải ma trận; dùng drop() hoặc as.vector())",
                      what, n))
}

# Kiểm M là ma trận số có đúng các ô của expected (so bằng ==, như np.array_equal).
# hint: gợi ý thêm vào cuối thông báo khi sai kích thước.
assert_matrix_equal <- function(M, expected, what, hint = "") {
  assert_true(is.matrix(M) && is.numeric(M) && identical(dim(M), dim(expected)),
              sprintf("%s phải là ma trận %d x %d%s", what, nrow(expected), ncol(expected), hint))
  assert_true(isTRUE(all(M == expected)), sprintf("%s sai giá trị", what))
}


# ---- Đọc dữ liệu ----

# File tham chiếu trong data/ref/ (tạo bằng data/ref/make_01.py, chép dữ liệu sinh của test.py).
read_ref <- function(file) read.csv(file.path(data_dir, "ref", file))

# Dữ liệu _data() của test.py: 200 hàng, y = 4 + 2 x1 − x2 + 0.5 x3 + nhiễu.
linreg_data <- function() {
  d <- read_ref("01_linreg_data.csv")
  list(X = unname(as.matrix(d[, c("x1", "x2", "x3")])), y = d$y)
}

# Dữ liệu _poly_data() của test.py: 32 điểm, y = 2x − 4x³ + nhiễu.
poly_data <- function() {
  d <- read_ref("01_poly_data.csv")
  list(x = d$x, y = d$y)
}


# ---- Tham chiếu tính độc lập với bài làm ----

# OLS bằng lm.fit (phân rã QR của R), trả vector hệ số, phần tử đầu là bias.
ols_reference <- function(X, y) unname(lm.fit(cbind(1, X), y)$coefficients)

# Validation curve theo đúng quy trình của đề: set.seed(seed); idx <- sample(n);
# n_val chỉ số ĐẦU của idx là val, phần còn lại là train. alpha = 0 giải bằng lm.fit,
# alpha > 0 giải bằng solve (hệ khả nghịch). Đặc trưng đa thức viết bằng vòng lặp.
validation_reference <- function(x, y, degrees, alpha, val_ratio, seed) {
  n <- length(x)
  set.seed(seed)
  idx <- sample.int(n)
  n_val <- round(val_ratio * n)
  val <- idx[seq_len(n_val)]
  tr <- idx[n_val + seq_len(n - n_val)]
  poly <- function(v, p) {
    M <- matrix(1, nrow = length(v), ncol = p + 1)     # cột 1 là bias
    for (k in seq_len(p)) M[, k + 1] <- v^k
    M
  }
  train_mse <- val_mse <- numeric(length(degrees))
  for (k in seq_along(degrees)) {
    A <- poly(x[tr], degrees[k])
    if (alpha == 0) {
      w <- lm.fit(A, y[tr])$coefficients
    } else {
      P <- diag(c(0, rep(1, degrees[k])))
      w <- solve(crossprod(A) + alpha * P, crossprod(A, y[tr]))
    }
    train_mse[k] <- mean((y[tr] - A %*% w)^2)
    val_mse[k] <- mean((y[val] - poly(x[val], degrees[k]) %*% w)^2)
  }
  list(train_mse = train_mse, val_mse = val_mse)
}


# ---- Test ----

test_add_bias <- function(m) {
  out <- m$add_bias(matrix(c(2, 3,
                             4, 5), nrow = 2, byrow = TRUE))
  assert_matrix_equal(out, matrix(c(1, 2, 3,
                                    1, 4, 5), nrow = 2, byrow = TRUE), "add_bias(2 x 2)")
  one_row <- m$add_bias(matrix(c(7, 8, 9), nrow = 1))
  assert_matrix_equal(one_row, matrix(c(1, 7, 8, 9), nrow = 1),
                      "add_bias của ma trận một hàng", " (dùng drop = FALSE nếu có lấy hàng/cột)")
  one_col <- m$add_bias(matrix(c(2, 5, 9), ncol = 1))
  assert_matrix_equal(one_col, cbind(c(1, 1, 1), c(2, 5, 9)), "add_bias của ma trận một cột")
}


test_normal_equation <- function(m) {
  d <- linreg_data()
  w <- m$fit_normal_equation(d$X, d$y)
  assert_vector(w, 4, "w")
  assert_true(all_close(w, c(4.0, 2.0, -1.0, 0.5), atol = 0.05),
              "w phải gần [4, 2, -1, 0.5] (w[1] là bias)")
  assert_true(all_close(w, ols_reference(d$X, d$y)), "w khác nghiệm OLS của lm.fit")
}


test_hand_example <- function(m) {
  w <- m$fit_normal_equation(matrix(c(1, 2, 3), ncol = 1), c(2, 4, 5))
  assert_vector(w, 2, "w")
  assert_true(all_close(w, c(2 / 3, 1.5)), "xem lại bài tính tay B1")
}


test_gd_matches_closed_form <- function(m) {
  d <- linreg_data()
  model <- m$LinearRegressionGD(lr = 0.1, n_iters = 2000)
  fitted <- fit(model, d$X, d$y)
  assert_true(inherits(fitted, "LinearRegressionGD"),
              "fit phải trả lại đối tượng LinearRegressionGD (dòng cuối của fit là object)")
  assert_true(is.null(model$w), "fit không được sửa model gốc (R không sửa tại chỗ)")
  assert_vector(fitted$w, 4, "model$w")
  assert_true(all_close(fitted$w, m$fit_normal_equation(d$X, d$y), atol = 1e-3),
              "GD 2000 bước phải gần nghiệm normal equation (atol 1e-3)")
  loss <- fitted$loss_history
  assert_true(is.numeric(loss) && length(loss) == 2000, "loss_history phải có đúng n_iters = 2000 số")
  assert_true(loss[length(loss)] < loss[1], "loss phải giảm")
  pred <- predict(fitted, d$X)
  assert_vector(pred, 200, "predict(model, X)")

  # predict trên tập khác cỡ tập train, kể cả một hàng
  X_new <- matrix(c(0, 0, 0,
                    1, -1, 2,
                    0.5, 0.5, 0.5,
                    -2, 1, 0,
                    3, 0, -1,
                    0, 2, 2,
                    1, 1, 1), ncol = 3, byrow = TRUE)
  expected <- drop(cbind(1, X_new) %*% fitted$w)
  pred_new <- predict(fitted, X_new)
  assert_vector(pred_new, 7, "predict trên 7 hàng mới")
  assert_true(all_close(pred_new, expected), "predict phải là add_bias(X) %*% w trên chính X được truyền vào")
  pred_one <- predict(fitted, X_new[2, , drop = FALSE])
  assert_vector(pred_one, 1, "predict trên ma trận một hàng")
  assert_true(all_close(pred_one, expected[2]), "predict trên ma trận một hàng sai")

  # lr và n_iters phải lấy từ mô hình: 5 bước với lr = 0.01, so với vòng lặp viết tại chỗ
  short <- fit(m$LinearRegressionGD(lr = 0.01, n_iters = 5), d$X, d$y)
  Xb <- cbind(1, d$X)
  w <- rep(0, 4)
  for (k in 1:5) w <- w - 0.01 * (2 / 200) * drop(t(Xb) %*% (Xb %*% w - d$y))
  assert_true(length(short$loss_history) == 5, "n_iters = 5 thì loss_history có 5 số")
  assert_true(all_close(short$w, w),
              "w sau 5 bước (lr = 0.01, w khởi tạo 0) sai: dùng object$lr, object$n_iters và gradient (2/n) t(Xb) %*% (Xb w - y)")
}


test_polynomial_features <- function(m) {
  out <- m$polynomial_features(c(1, 2, 3), 3)
  assert_matrix_equal(out, matrix(c(1, 1, 1,
                                    2, 4, 8,
                                    3, 9, 27), nrow = 3, byrow = TRUE), "polynomial_features(c(1, 2, 3), 3)")
  deg1 <- m$polynomial_features(c(1, 2, 3), 1)
  assert_matrix_equal(deg1, matrix(c(1, 2, 3), ncol = 1),
                      "polynomial_features(c(1, 2, 3), 1)", " (degree = 1 vẫn là ma trận n x 1; lấy cột bằng M[, 1:degree] thì cần drop = FALSE)")
  one <- m$polynomial_features(2, 3)
  assert_matrix_equal(one, matrix(c(2, 4, 8), nrow = 1),
                      "polynomial_features(2, 3)", " (x chỉ có một giá trị vẫn ra ma trận 1 x p; sapply khi đó trả vector)")
  col <- m$polynomial_features(matrix(c(1, 2, 3), ncol = 1), 2)
  assert_matrix_equal(col, cbind(c(1, 2, 3), c(1, 4, 9)),
                      "polynomial_features(<ma trận 3 x 1>, 2)", " (đổi x về vector bằng as.vector(x) trước khi gọi outer)")
}


test_ridge <- function(m) {
  d <- linreg_data()
  w0 <- m$ridge_closed_form(d$X, d$y, 0.0)
  assert_vector(w0, 4, "w")
  assert_true(all_close(w0, m$fit_normal_equation(d$X, d$y), atol = 1e-8), "alpha=0 phải bằng OLS")
  w_big <- m$ridge_closed_form(d$X, d$y, 1e8)
  assert_true(all_close(w_big[-1], 0, atol = 1e-4), "alpha lớn → trọng số về 0")
  assert_true(abs(w_big[1] - mean(d$y)) < 0.05, "bias không bị phạt → ≈ mean(y)")
  sk <- read_ref("01_ridge_sklearn.csv")                # sklearn Ridge trên cùng dữ liệu
  for (i in seq_len(nrow(sk))) {
    w <- m$ridge_closed_form(d$X, d$y, sk$alpha[i])
    assert_true(all_close(w[-1], unlist(sk[i, c("coef1", "coef2", "coef3")])) &&
                  all_close(w[1], sk$intercept[i]),
                sprintf("alpha = %g: w khác sklearn Ridge (w[1] là intercept_, w[-1] là coef_)", sk$alpha[i]))
  }
  # một đặc trưng (d = 1): độ dốc = Sxy / (Sxx + alpha), đường đi qua (mean x, mean y) — theory.md mục 8.2
  x <- d$X[, 1]
  w1 <- m$ridge_closed_form(d$X[, 1, drop = FALSE], d$y, 5)
  slope <- sum((x - mean(x)) * (d$y - mean(d$y))) / (sum((x - mean(x))^2) + 5)
  assert_vector(w1, 2, "w với một đặc trưng")
  assert_true(all_close(w1, c(mean(d$y) - slope * mean(x), slope)), "ridge một đặc trưng sai")
  # bài tính tay B4
  assert_true(all_close(m$ridge_closed_form(matrix(c(1, 2, 3), ncol = 1), c(2, 4, 5), 1), c(5 / 3, 1)),
              "xem lại bài tính tay B4")
}


test_r2 <- function(m) {
  y <- c(2.0, 4.0, 5.0)
  r <- m$r2_score(y, y)
  assert_true(is.numeric(r) && length(r) == 1, "r2_score phải trả về một số")
  assert_true(all_close(r, 1.0), "dự đoán đúng hết thì R² = 1")
  assert_true(all_close(m$r2_score(y, rep(mean(y), 3)), 0.0, atol = 1e-8), "luôn đoán mean(y) thì R² = 0")
  assert_true(all_close(m$r2_score(y, c(2 + 1 / 6, 3 + 2 / 3, 5 + 1 / 6)), 1 - (1 / 6) / (14 / 3)),
              "R² = 1 − SS_res / SS_tot (xem bài tính tay B2)")
  # Ba ca trên đều có phần dư trung bình 0. Đoán lệch đều +1 thì phần dư trung bình -1, nên bắt được
  # bài dùng var(y - y_pred) / var(y) (var() trừ mất trung bình của phần dư).
  assert_true(all_close(m$r2_score(y, y + 1), 1 - 3 / (14 / 3)),
              paste("đoán lệch đều +1 thì SS_res = 3, R² = 1 − 3 / (14 / 3):",
                    "SS_res là sum((y - y_pred)^2), không trừ trung bình phần dư như var()"))
}


test_ridge_singular <- function(m) {
  X <- matrix(c(1, 2,
                2, 4,
                3, 6), nrow = 3, byrow = TRUE)          # cột 2 = 2 × cột 1 → t(Xb) %*% Xb suy biến
  y <- c(1.0, 2.0, 3.0)
  # Bắt lỗi của solve() (ma trận suy biến) để báo gợi ý; TODO vẫn được đẩy tiếp ra run.R.
  # Chỉ một handler error: nếu khai thêm handler not_implemented riêng thì stop(e) trong nó
  # lại bị handler error (đăng ký bên ngoài) bắt.
  call_ridge <- function(X, y) {
    tryCatch(m$ridge_closed_form(X, y, 0.0),
             error = function(e) {
               if (inherits(e, "not_implemented")) stop(e)
               assert_true(FALSE, paste0("alpha=0 với X suy biến: giải bằng giả nghịch đảo qua svd() thay vì solve() (lỗi: ",
                                         conditionMessage(e), ")"))
             })
  }
  w <- call_ridge(X, y)
  assert_true(is.numeric(w) && is.null(dim(w)) && length(w) == 3 && all(is.finite(w)),
              "w phải hữu hạn, là vector độ dài 3")
  assert_true(all_close(drop(cbind(1, X) %*% w), y, atol = 1e-8),
              "dữ liệu khớp hoàn hảo được → dự đoán phải bằng y")

  # Cột hằng số: t(Xb) %*% Xb hạng 1, svd chỉ giữ một giá trị kỳ dị.
  # Nghiệm chuẩn nhỏ nhất của w1 + 2 w2 = mean(y) = 3 là 3 · c(1, 2) / 5.
  Xc <- matrix(2, nrow = 4, ncol = 1)
  yc <- c(1, 2, 3, 6)
  wc <- call_ridge(Xc, yc)
  assert_true(is.numeric(wc) && is.null(dim(wc)) && length(wc) == 2 && all(is.finite(wc)),
              "cột hằng số: w phải hữu hạn, là vector độ dài 2")
  assert_true(all_close(drop(cbind(1, Xc) %*% wc), 3, atol = 1e-8), "cột hằng số: dự đoán phải bằng mean(y) = 3")
  assert_true(all_close(wc, c(0.6, 1.2), atol = 1e-8),
              paste("cột hằng số: giả nghịch đảo cho nghiệm chuẩn nhỏ nhất c(0.6, 1.2);",
                    "nếu chỉ giữ một giá trị kỳ dị, diag(1 / d) với d một phần tử KHÔNG ra ma trận 1 x 1"))
}


test_validation_curve <- function(m) {
  pd <- poly_data()
  x <- pd$x
  y <- pd$y
  degrees <- 1:12
  # seed = 3: với set.seed của R, cách chia này cho đường cong rõ dạng chữ U như bản Python với seed = 0
  out <- m$validation_curve(x, y, degrees, seed = 3)
  assert_named_list(out, c("train_mse", "val_mse"), "validation_curve")
  tr <- out$train_mse
  va <- out$val_mse
  assert_true(is.numeric(tr) && is.null(dim(tr)) && length(tr) == 12 &&
                is.numeric(va) && is.null(dim(va)) && length(va) == 12,
              "train_mse, val_mse phải là hai vector độ dài length(degrees)")
  assert_true(all(tr >= 0) && all(va >= 0), "MSE không âm")
  assert_true(all(diff(tr) <= 1e-3 * tr[1]), "alpha=0: thêm bậc thì train MSE không được tăng")
  best <- which.min(va)
  assert_true(best > 1 && best < length(degrees),
              sprintf("val MSE nhỏ nhất ở bậc %d — phải ở bậc vừa (bậc 1 underfit, bậc cao overfit)", degrees[best]))
  assert_true(va[1] > 2 * va[best], "bậc 1 phải underfit rõ (val MSE lớn hơn nhiều so với bậc tốt nhất)")
  assert_true(va[length(va)] > 2 * va[best], "bậc cao nhất phải overfit rõ")
  big <- m$validation_curve(x, y, degrees, alpha = 1e8, seed = 3)
  tr_big <- big$train_mse
  assert_true(diff(range(tr_big)) < 1e-3 * mean(tr_big), "alpha rất lớn → mọi bậc đều gần dự đoán hằng số")
  assert_true(all(tr_big >= tr - 1e-12), "alpha lớn không thể cho train MSE nhỏ hơn alpha=0")

  # Đúng cách chia của đề: bắt bài quên xáo trộn (test bản Python cũng kiểm, theo cách chia của NumPy).
  hint <- paste("phải chia đúng như đề: set.seed(seed); idx <- sample(n); n_val <- round(val_ratio * n);",
                "n_val chỉ số ĐẦU của idx là val, còn lại là train")
  got <- m$validation_curve(x, y, c(1, 3, 5))           # mặc định alpha = 0, val_ratio = 0.25, seed = 0
  ref <- validation_reference(x, y, c(1, 3, 5), alpha = 0, val_ratio = 0.25, seed = 0)
  assert_true(all_close(got$train_mse, ref$train_mse) && all_close(got$val_mse, ref$val_mse),
              paste("với tham số mặc định, MSE khác giá trị tham chiếu:", hint))
  # val_ratio * n = 0.203125 * 32 = 6.5 → round() của R (như Python) làm tròn về số chẵn: n_val = 6
  got <- m$validation_curve(x, y, c(2, 4), alpha = 0.5, val_ratio = 0.203125, seed = 7)
  ref <- validation_reference(x, y, c(2, 4), alpha = 0.5, val_ratio = 0.203125, seed = 7)
  assert_true(all_close(got$train_mse, ref$train_mse) && all_close(got$val_mse, ref$val_mse),
              paste("với alpha = 0.5, val_ratio = 0.203125, seed = 7, MSE khác giá trị tham chiếu",
                    "(có dùng đủ alpha, val_ratio, seed?);", hint))
}
