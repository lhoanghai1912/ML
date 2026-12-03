# Module 01 — Bài giải mẫu (bản R).
#
# Chấm: Rscript run.R 01 --solution


# Generic dùng chung cho mọi lớp trong module: fit(model, X, y) trả bản đã fit.
# predict() là generic có sẵn của R (gói stats), không khai lại.
fit <- function(object, ...) UseMethod("fit")


add_bias <- function(X) {
  cbind(1, X)                                          # cột 1 bên trái; 1 tự lặp đủ nrow(X) hàng
}


fit_normal_equation <- function(X, y) {
  Xb <- add_bias(X)
  # qr.solve giải min ‖Xb w − y‖² bằng phân rã QR, không lập t(Xb) %*% Xb, không nghịch đảo.
  drop(qr.solve(Xb, y))                                # drop: bỏ dim (nếu có), trả vector thường
}


LinearRegressionGD <- function(lr = 0.1, n_iters = 1000) {
  structure(list(lr = lr, n_iters = n_iters, w = NULL, loss_history = numeric(0)),
            class = "LinearRegressionGD")
}

fit.LinearRegressionGD <- function(object, X, y, ...) {
  Xb <- add_bias(X)
  n <- nrow(Xb)
  w <- numeric(ncol(Xb))                               # w = 0, kể cả bias
  loss <- numeric(object$n_iters)
  for (k in seq_len(object$n_iters)) {
    residual <- drop(Xb %*% w) - y                     # vector độ dài n
    loss[k] <- mean(residual^2)
    grad <- drop(crossprod(Xb, residual)) * (2 / n)    # t(Xb) %*% residual, độ dài d + 1
    w <- w - object$lr * grad
  }
  object$w <- w
  object$loss_history <- loss
  object                                               # trả bản đã fit: người gọi gán lại
}

predict.LinearRegressionGD <- function(object, X, ...) {
  if (is.null(object$w)) stop("LinearRegressionGD chưa fit: gọi model <- fit(model, X, y) trước")
  drop(add_bias(X) %*% object$w)
}


polynomial_features <- function(x, degree) {
  outer(as.vector(x), seq_len(degree), "^")            # ô [i, k] = x[i]^k; luôn là ma trận n x degree
}


# Giả nghịch đảo (pseudo-inverse) của A qua SVD: A = U diag(d) t(V) → A⁺ = V diag(1/d) t(U),
# trong đó giá trị kỳ dị nào nhỏ hơn ngưỡng tol thì coi là 0 (1/d thay bằng 0).
# Ngưỡng giống np.linalg.lstsq(rcond=None): max(số hàng, số cột) · eps máy · d lớn nhất.
pinv_svd <- function(A) {
  s <- svd(A)
  tol <- max(dim(A)) * .Machine$double.eps * s$d[1]
  d_inv <- ifelse(s$d > tol, 1 / s$d, 0)
  s$v %*% (d_inv * t(s$u))                             # nhân d_inv theo hàng: không cần diag()
}

ridge_closed_form <- function(X, y, alpha) {
  Xb <- add_bias(X)
  I_prime <- diag(ncol(Xb))                            # ma trận đơn vị (d+1) x (d+1)
  I_prime[1, 1] <- 0                                   # không phạt bias
  A <- crossprod(Xb) + alpha * I_prime                 # t(Xb) %*% Xb + alpha I'
  drop(pinv_svd(A) %*% crossprod(Xb, y))               # A suy biến vẫn cho nghiệm chuẩn nhỏ nhất
}


r2_score <- function(y, y_pred) {
  ss_res <- sum((y - y_pred)^2)
  ss_tot <- sum((y - mean(y))^2)
  1 - ss_res / ss_tot
}


validation_curve <- function(x, y, degrees, alpha = 0, val_ratio = 0.25, seed = 0) {
  x <- as.vector(x)
  n <- length(x)
  set.seed(seed)
  idx <- sample(n)                                     # hoán vị ngẫu nhiên của 1..n
  n_val <- round(val_ratio * n)                        # round của R cũng làm tròn nửa về số chẵn
  val <- idx[seq_len(n_val)]
  tr <- idx[n_val + seq_len(n - n_val)]
  train_mse <- numeric(length(degrees))
  val_mse <- numeric(length(degrees))
  for (k in seq_along(degrees)) {
    p <- degrees[k]
    w <- ridge_closed_form(polynomial_features(x[tr], p), y[tr], alpha)
    pred_tr <- drop(add_bias(polynomial_features(x[tr], p)) %*% w)
    pred_val <- drop(add_bias(polynomial_features(x[val], p)) %*% w)
    train_mse[k] <- mean((y[tr] - pred_tr)^2)
    val_mse[k] <- mean((y[val] - pred_val)^2)
  }
  list(train_mse = train_mse, val_mse = val_mse)
}
