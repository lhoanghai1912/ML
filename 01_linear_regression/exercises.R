# Module 01 — Linear Regression (bản R). Thay mỗi dòng
#     stop(errorCondition("TODO", class = "not_implemented"))
# bằng code của bạn.
#
# Chấm bài (gõ trong Terminal, đứng ở thư mục gốc của repo):
#     Rscript run.R 01              # chấm bài làm trong file này
#     Rscript run.R 01 -v           # in thêm traceback khi FAIL
#     Rscript run.R 01 --solution   # chạy test trên bài giải mẫu solutions.R
#
# Thử tay trong console R (gõ R trong Terminal, hoặc mở RStudio), đứng ở gốc repo:
#     source("01_linear_regression/exercises.R")
#     add_bias(matrix(c(2, 3, 4, 5), nrow = 2, byrow = TRUE))
#     X <- matrix(rnorm(300), ncol = 3); y <- drop(1 + X %*% c(2, -1, 0.5))
#     model <- fit(LinearRegressionGD(lr = 0.1, n_iters = 500), X, y)
#     model$w                                    # gần c(1, 2, -1, 0.5)
#
# Chỉ dùng base R (không cần cài gói nào).
#
# Bài 3 là lớp S3 đầu tiên của bộ bài. Cách dùng khác Python (nơi model.fit() sửa model tại chỗ):
#     model <- LinearRegressionGD(lr = 0.1, n_iters = 1000)   # tạo mô hình chưa fit
#     model <- fit(model, X, y)       # fit TRẢ VỀ mô hình đã fit; phải gán lại vào model
#     predict(model, X_new)           # dự đoán
# Mô hình là một list có class; thuộc tính đọc bằng model$w, model$loss_history.
# Xem 01_linear_regression/theory_r.md mục 5.3.
#
# Quy ước chung của module:
# - X là ma trận n x d (mỗi hàng một mẫu); y là vector độ dài n.
# - w là vector thường độ dài d + 1, w[1] là bias (bản Python là w[0]: R đếm từ 1).
# - Kết quả "vector" phải là vector thường, không phải ma trận một cột: X %*% w cho ra
#   ma trận n x 1, nên bọc drop(...) để bỏ dim. Test kiểm is.null(dim(ket_qua)).


# Generic: fit(model, ...) gọi fit.<class của model>(model, ...). Không sửa dòng này.
# predict() là generic có sẵn của R, không cần khai.
fit <- function(object, ...) UseMethod("fit")


# Bài 1. Thêm cột toàn số 1 vào BÊN TRÁI X.
#
# Đầu vào: X là ma trận n x d.
# Trả về: ma trận n x (d + 1), cột 1 toàn số 1, các cột sau là X.
#   Ví dụ: add_bias(matrix(c(2, 3, 4, 5), nrow = 2, byrow = TRUE)) cho
#       1 2 3
#       1 4 5
#   X chỉ có một hàng thì kết quả vẫn là ma trận 1 x (d + 1).
#
# Gợi ý: cbind(a, B) ghép theo chiều ngang, a đứng trước. Số 1 đơn lẻ được R tự lặp
#   cho đủ số hàng của B.
add_bias <- function(X) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 2. Giải OLS bằng công thức đóng (normal equation).
#
# Đầu vào: X ma trận n x d, y vector độ dài n.
# Việc cần làm: Xb <- add_bias(X), rồi tìm w làm nhỏ nhất sum((Xb %*% w - y)^2),
#   tức nghiệm của t(Xb) %*% Xb %*% w = t(Xb) %*% y.
#   KHÔNG tính ma trận nghịch đảo rồi nhân (solve(A) %*% b): chậm hơn, kém chính xác hơn.
# Trả về: vector thường độ dài d + 1, w[1] là bias.
#
# Gợi ý: hai cách, chọn một.
#   qr.solve(Xb, y)                      giải thẳng bài bình phương tối thiểu bằng phân rã QR
#                                        (giống np.linalg.lstsq, nhưng báo lỗi khi cột phụ thuộc).
#   solve(crossprod(Xb), crossprod(Xb, y))   giải hệ A w = c; crossprod(A, B) là t(A) %*% B,
#                                        crossprod(A) là t(A) %*% A. Kết quả là ma trận (d+1) x 1.
#   Bọc drop(...) để ra vector thường.
fit_normal_equation <- function(X, y) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 3. Linear regression bằng batch gradient descent trên MSE (lớp S3).
#
# Hàm dựng (cho sẵn): trả mô hình chưa fit, w = NULL, loss_history rỗng.
LinearRegressionGD <- function(lr = 0.1, n_iters = 1000) {
  structure(list(lr = lr, n_iters = n_iters, w = NULL, loss_history = numeric(0)),
            class = "LinearRegressionGD")
}

# fit.LinearRegressionGD(object, X, y):
#   Đầu vào: object là mô hình (đọc object$lr, object$n_iters), X ma trận n x d, y vector độ dài n.
#   Việc cần làm:
#     - Xb <- add_bias(X); khởi tạo w là vector d + 1 số 0 (kể cả bias).
#     - Lặp n_iters lần: tính phần dư r = Xb w − y; ghi MSE = mean(r^2) vào loss_history;
#       cập nhật w <- w − lr · (2 / n) · t(Xb) %*% r.
#     - Gán object$w <- w (vector thường) và object$loss_history <- vector n_iters số MSE.
#   Trả về: object (đã gán w, loss_history). Dòng cuối của hàm phải là object:
#     R không sửa model của người gọi, người gọi nhận bản đã fit qua model <- fit(model, X, y).
#
# Gợi ý: numeric(k) tạo vector k số 0. for (k in seq_len(object$n_iters)) { ... }.
#   Tạo sẵn loss <- numeric(object$n_iters) rồi gán loss[k] <- ... trong vòng lặp.
#   drop(Xb %*% w) cho vector độ dài n; drop(crossprod(Xb, r)) cho vector độ dài d + 1.
fit.LinearRegressionGD <- function(object, X, y, ...) {
  stop(errorCondition("TODO", class = "not_implemented"))
}

# predict.LinearRegressionGD(object, X):
#   Trả về: vector thường dự đoán, độ dài nrow(X) (X có thể khác số hàng với tập train,
#   kể cả một hàng): thêm cột bias giống lúc fit rồi nhân với object$w.
predict.LinearRegressionGD <- function(object, X, ...) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 4. Đặc trưng đa thức.
#
# Đầu vào: x là vector độ dài n (hoặc ma trận một cột n x 1); degree là số nguyên p ≥ 1.
# Trả về: ma trận n x p, cột k là x^k: x, x^2, ..., x^p. KHÔNG có cột x^0 = 1 (add_bias lo).
#   Ví dụ: polynomial_features(c(1, 2, 3), 3) cho
#       1 1  1
#       2 4  8
#       3 9 27
#   Luôn là ma trận, kể cả khi degree = 1 (n x 1) hoặc x chỉ có một giá trị (1 x p).
#
# Gợi ý: outer(u, v, "^") cho ma trận có ô [i, k] = u[i]^v[k]. seq_len(degree) là 1..p.
#   Đổi x về vector trước bằng as.vector(x): outer với một ma trận ra mảng 3 chiều.
#   Bẫy: sapply(1:degree, function(k) x^k) ra vector (mất dim) khi x chỉ có một giá trị.
polynomial_features <- function(x, degree) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 5. Ridge bằng công thức đóng: w = (t(Xb) Xb + alpha I')⁻¹ t(Xb) y,
#   I' là ma trận đơn vị (d+1) x (d+1) nhưng ô [1, 1] bằng 0 (không phạt bias).
#
# Đầu vào: X ma trận n x d, y vector độ dài n, alpha số ≥ 0.
# Việc cần làm:
#   - Xb <- add_bias(X); A <- t(Xb) %*% Xb + alpha * I'; c <- t(Xb) %*% y.
#   - Khi alpha = 0 và X có cột phụ thuộc tuyến tính, A suy biến: solve(A, c) báo lỗi.
#     Vì vậy giải bằng GIẢ NGHỊCH ĐẢO (pseudo-inverse) của A tính qua svd():
#       s <- svd(A) cho A = s$u %*% diag(s$d) %*% t(s$v), s$d giảm dần.
#       Ngưỡng tol <- max(dim(A)) * .Machine$double.eps * s$d[1] (giống np.linalg.lstsq).
#       Với mỗi giá trị kỳ dị: lớn hơn tol thì lấy 1 / d, còn lại lấy 0; gọi vector đó là d_inv.
#       Giả nghịch đảo: A⁺ = s$v %*% diag(d_inv) %*% t(s$u). Nghiệm: w = A⁺ %*% c.
#     A khả nghịch thì đây đúng là nghiệm duy nhất; A suy biến thì là nghiệm có ‖w‖ nhỏ nhất.
# Trả về: vector thường độ dài d + 1, w[1] là bias.
#
# Gợi ý: diag(k) với k là một số nguyên tạo ma trận đơn vị k x k; đổi ô [1, 1] bằng I[1, 1] <- 0.
#   ifelse(dieu_kien, a, b) chọn theo từng phần tử.
#   Bẫy: diag(v) với v chỉ có MỘT phần tử (ví dụ v = 0.05) không tạo ma trận 1 x 1 mà tạo ma trận
#   đơn vị cỡ v (ở đây 0 x 0). Viết diag(v, nrow = length(v)), hoặc tránh hẳn diag:
#   d_inv * t(s$u) nhân hàng i của t(s$u) với d_inv[i], đúng bằng diag(d_inv) %*% t(s$u).
ridge_closed_form <- function(X, y, alpha) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 6. Hệ số xác định R² = 1 − SS_res / SS_tot.
#
# Đầu vào: y, y_pred là hai vector cùng độ dài.
#   SS_res = tổng (y − y_pred)^2;  SS_tot = tổng (y − mean(y))^2.
# Trả về: một số.
r2_score <- function(y, y_pred) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 7. Validation curve theo bậc đa thức.
#
# Đầu vào: x, y vector độ dài n; degrees vector các bậc; alpha (mặc định 0);
#   val_ratio tỉ lệ tập validation (mặc định 0.25); seed (mặc định 0).
# Việc cần làm:
#   - Chia train/val MỘT lần, đúng như sau (test so với chính cách chia này):
#         set.seed(seed)
#         idx <- sample(n)                     # hoán vị ngẫu nhiên của 1..n
#         n_val <- round(val_ratio * n)        # round() của R làm tròn nửa về số chẵn, như Python
#         val <- idx[seq_len(n_val)]           # n_val chỉ số ĐẦU là val
#         tr  <- idx[n_val + seq_len(n - n_val)]   # còn lại là train
#   - Với mỗi bậc p trong degrees: w <- ridge_closed_form(polynomial_features(x[tr], p), y[tr], alpha)
#     (không chuẩn hoá thêm); dự đoán trên train và val bằng add_bias(polynomial_features(..., p)) %*% w;
#     tính MSE trên train và trên val.
# Trả về: list(train_mse = <vector độ dài length(degrees)>, val_mse = <vector độ dài length(degrees)>);
#   phần tử thứ k ứng với degrees[k].
#
# Gợi ý: numeric(length(degrees)) tạo sẵn hai vector kết quả; for (k in seq_along(degrees)) { ... }.
#   Cùng seed, set.seed của R và default_rng của NumPy cho hai cách chia KHÁC nhau: số của bạn
#   sẽ khác bảng ở theory.md mục 7.3, nhưng hình dạng đường cong thì tương tự.
validation_curve <- function(x, y, degrees, alpha = 0, val_ratio = 0.25, seed = 0) {
  stop(errorCondition("TODO", class = "not_implemented"))
}
