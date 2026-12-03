# Test cho module 02 (bản R). Bộ chấm run.R gọi từng hàm test_*(m) theo thứ tự trong file;
# m là environment chứa các hàm của bài làm, gọi bằng m$ten_ham(...).
# Biến data_dir (đường dẫn tuyệt đối tới data/) do run.R đặt sẵn.
# Giá trị tham chiếu của scikit-learn nằm ở data/ref/02_*.csv (tạo bằng data/ref/make_02.py).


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

# Kiểm v là đúng một số (không NA, không phải ma trận 1 x 1).
assert_number <- function(v, what) {
  assert_true(is.numeric(v) && is.null(dim(v)) && length(v) == 1 && !is.na(v),
              sprintf("%s phải là một số (không NA/NaN, không phải ma trận 1 x 1: dùng drop())", what))
}

# Kiểm labels là vector số 0/1 độ dài n.
assert_labels <- function(labels, n, what) {
  assert_true(!is.logical(labels),
              sprintf("%s phải trả SỐ 0/1, không phải TRUE/FALSE: đổi bằng as.integer(...) hoặc as.numeric(...)", what))
  assert_vector(labels, n, what)
  assert_true(all(labels %in% c(0, 1)), sprintf("%s chỉ được gồm 0 và 1", what))
}


# ---- Đọc dữ liệu ----

# File tham chiếu trong data/ref/ của module.
read_ref <- function(file) read.csv(file.path(data_dir, "ref", file))

# data/breast_cancer.csv: nhãn 0 = ác tính, 1 = lành tính.
# Train/test và mean/scale chuẩn hoá lấy đúng như bản Python: train_test_split(test_size = 0.25,
# random_state = 0, stratify = y) rồi StandardScaler fit trên train.
breast_cancer_split <- function() {
  d <- read.csv(file.path(data_dir, "breast_cancer.csv"), colClasses = "numeric")
  X <- unname(as.matrix(d[, names(d) != "target"]))
  y <- d$target
  tr <- read_ref("02_bc_train.csv")$train_idx
  te <- read_ref("02_bc_test.csv")$test_idx
  sc <- read_ref("02_bc_scaler.csv")
  scale_like_train <- function(M) sweep(sweep(M, 2, sc$mean), 2, sc$scale, "/")
  list(X_train = scale_like_train(X[tr, ]), y_train = y[tr],
       X_test = scale_like_train(X[te, ]), y_test = y[te])
}


# ---- Hàm phụ cho bài 3 ----

# Tạo và fit mô hình, kiểm luôn kiểu của kết quả.
fit_logreg <- function(m, X, y, ...) {
  fitted <- fit(m$LogisticRegressionGD(...), X, y)
  assert_true(inherits(fitted, "LogisticRegressionGD"),
              "fit phải trả lại đối tượng LogisticRegressionGD (dòng cuối của fit là object)")
  assert_vector(fitted$w, ncol(X), "model$w")
  assert_number(fitted$b, "model$b")
  fitted
}

# Hàm mục tiêu tham chiếu J = BCE trung bình + (l2/2)‖w‖², không phạt bias.
# BCE viết theo z = Xw + b (theory.md mục 3.2): loss một mẫu = log(1 + e^z) − y·z.
ref_loss <- function(X, y, w, b, l2) {
  z <- drop(X %*% w) + b
  mean(log1p(exp(z)) - y * z) + 0.5 * l2 * sum(w^2)
}

# Gradient số (sai phân trung tâm) của ref_loss theo theta = c(w, b).
num_grad <- function(X, y, theta, l2, h = 1e-6) {
  d <- ncol(X)
  loss_at <- function(t) ref_loss(X, y, t[seq_len(d)], t[d + 1], l2)
  g <- numeric(length(theta))
  for (j in seq_along(theta)) {
    e <- numeric(length(theta))
    e[j] <- h
    g[j] <- (loss_at(theta + e) - loss_at(theta - e)) / (2 * h)
  }
  g
}


# ---- Test ----

test_sigmoid <- function(m) {
  n_warn <- 0
  s <- withCallingHandlers(m$sigmoid(c(-1000, 0, 1000)),
                           warning = function(w) {
                             n_warn <<- n_warn + 1
                             invokeRestart("muffleWarning")
                           })
  assert_true(n_warn == 0, "sigmoid không được sinh warning với z = ±1000")
  assert_vector(s, 3, "sigmoid(c(-1000, 0, 1000))")
  assert_true(all_close(s, c(0.0, 0.5, 1.0)),
              "sigmoid(c(-1000, 0, 1000)) phải là 0, 0.5, 1 (NaN thường do tính Inf / Inf)")
  assert_true(all_close(m$sigmoid(-0.5), 0.37754066), "sigmoid(-0.5) ≈ 0.37754066")
  assert_true(all_close(m$sigmoid(c(2, -2)), c(0.880797077977882, 0.119202922022118)),
              "sigmoid(2) ≈ 0.8808, sigmoid(-2) ≈ 0.1192")
  tiny <- m$sigmoid(-720)
  assert_true(is.numeric(tiny) && length(tiny) == 1 && isTRUE(tiny > 0),
              paste("sigmoid(-720) phải lớn hơn 0 (khoảng 2e-313): exp(720) tràn thành Inf nên",
                    "công thức 1 / (1 + exp(-z)), kể cả bọc trong log1p, cho đúng 0"))
  # Chỉ so sai số tương đối (atol = 0): giá trị cỡ 2e-313 nên mọi sai số tuyệt đối đều quá rộng.
  assert_true(all_close(tiny, exp(-720), atol = 0, rtol = 1e-6),
              paste("sigmoid(-720) phải gần exp(-720), cỡ 2e-313 (sai số tương đối 1e-6): đừng kẹp z vào",
                    "khoảng hẹp như [-500, 500]. Test bản Python không kiểm điểm này"))
}


test_bce <- function(m) {
  y <- c(1, 0, 1)
  out <- m$binary_cross_entropy(y, c(0.9, 0.1, 0.8))
  assert_number(out, "binary_cross_entropy")
  assert_true(all_close(out, -mean(log(c(0.9, 0.9, 0.8)))),
              "BCE là TRUNG BÌNH của −log(xác suất gán cho nhãn đúng), log tự nhiên")
  hard <- m$binary_cross_entropy(y, c(0.0, 1.0, 1.0))
  assert_number(hard, "binary_cross_entropy với p = 0 hoặc 1")
  assert_true(is.finite(hard), "nhớ kẹp p vào [eps, 1 - eps] trước khi lấy log")
  # eps mặc định 1e-12: một mẫu sai hoàn toàn bị tính −log(1e-12)
  assert_true(all_close(m$binary_cross_entropy(1, 0), -log(1e-12)), "eps mặc định phải là 1e-12")
  # eps do người gọi truyền: kẹp cả hai đầu
  clipped <- m$binary_cross_entropy(c(1, 0), c(0, 1), eps = 0.1)
  assert_true(all_close(clipped, -log(0.1)),
              "phải kẹp p vào [eps, 1 - eps] theo đúng đối số eps (cả đầu dưới lẫn đầu trên)")
}


test_logistic_breast_cancer <- function(m) {
  d <- breast_cancer_split()
  model <- m$LogisticRegressionGD(lr = 0.1, n_iters = 2000, l2 = 0.01)
  fitted <- fit(model, d$X_train, d$y_train)
  assert_true(inherits(fitted, "LogisticRegressionGD"),
              "fit phải trả lại đối tượng LogisticRegressionGD (dòng cuối của fit là object)")
  assert_true(is.null(model$w), "fit không được sửa model gốc (R không sửa tại chỗ)")
  assert_vector(fitted$w, 30, "model$w")
  assert_number(fitted$b, "model$b")

  n_test <- nrow(d$X_test)
  pred <- predict(fitted, d$X_test)
  assert_labels(pred, n_test, "predict(model, X)")
  acc <- mean(pred == d$y_test)
  assert_true(acc > 0.95, sprintf("accuracy %.3f quá thấp", acc))
  p <- predict_proba(fitted, d$X_test)
  assert_vector(p, n_test, "predict_proba(model, X)")
  assert_true(min(p) >= 0 && max(p) <= 1, "xác suất phải nằm trong [0, 1]")
  assert_true(all((p >= 0.5) == (pred == 1)), "predict mặc định phải dùng ngưỡng 0.5 trên predict_proba")

  for (threshold in c(0.05, 0.95)) {
    out <- predict(fitted, d$X_test, threshold = threshold)
    assert_labels(out, n_test, "predict(model, X, threshold = ...)")
    assert_true(all(out == (p >= threshold)),
                sprintf("predict(threshold = %g) phải trả 1 đúng ở các mẫu có xác suất >= %g", threshold, threshold))
  }

  # xác suất đúng bằng ngưỡng thì đoán 1: w = 0, b = 0 cho p = 0.5 ở mọi mẫu
  flat <- fitted
  flat$w <- numeric(30)
  flat$b <- 0
  assert_true(all(predict(flat, d$X_test) == 1), "p đúng bằng threshold thì nhãn là 1 (dùng >=, không phải >)")

  # X một hàng
  one <- d$X_test[3, , drop = FALSE]
  p_one <- predict_proba(fitted, one)
  assert_vector(p_one, 1, "predict_proba trên ma trận một hàng")
  assert_true(all_close(p_one, p[3]), "predict_proba trên một hàng phải bằng phần tử tương ứng khi tính cả tập")
  assert_labels(predict(fitted, one), 1, "predict trên ma trận một hàng")

  # chỉ một đặc trưng: w vẫn là vector độ dài 1
  small <- fit_logreg(m, d$X_train[, 1, drop = FALSE], d$y_train, lr = 0.1, n_iters = 20)
  assert_vector(predict_proba(small, d$X_test[, 1, drop = FALSE]), n_test, "predict_proba với một đặc trưng")
}


test_l2_shrinks_weights <- function(m) {
  set.seed(0)
  X <- matrix(rnorm(600), ncol = 3)
  y <- as.numeric(X[, 1] + 0.5 * X[, 2] > 0)
  w0 <- fit_logreg(m, X, y, n_iters = 1000, l2 = 0.0)$w
  w1 <- fit_logreg(m, X, y, n_iters = 1000, l2 = 1.0)$w
  assert_true(sqrt(sum(w1^2)) < sqrt(sum(w0^2)), "l2 lớn hơn phải làm ‖w‖ nhỏ lại")
}


test_l2_gradient_check <- function(m) {
  # Chạy n_iters = 1, 2, 3 bước GD và so với GD dùng gradient số của hàm mục tiêu tham chiếu.
  set.seed(1)
  X <- matrix(rnorm(120), ncol = 3) + 0.5
  y <- as.numeric(X[, 1] - X[, 2] + rnorm(40, sd = 0.5) > 0.8)   # lệch lớp -> b khác 0
  lr <- 0.5
  l2 <- 0.8
  theta <- numeric(4)                                            # w1, w2, w3, b
  for (k in 1:3) {
    theta <- theta - lr * num_grad(X, y, theta, l2)
    model <- fit_logreg(m, X, y, lr = lr, n_iters = k, l2 = l2)
    assert_true(all_close(model$w, theta[1:3], atol = 1e-6),
                sprintf("sau %d bước GD, w lệch gradient của BCE trung bình + (l2/2)‖w‖²: %s vs %s", k,
                        paste(signif(model$w, 6), collapse = " "), paste(signif(theta[1:3], 6), collapse = " ")))
    assert_true(all_close(model$b, theta[4], atol = 1e-6),
                sprintf("sau %d bước GD, b = %.6f khác %.6f (bias không bị phạt L2)", k, model$b, theta[4]))
  }
}


test_l2_does_not_penalize_bias <- function(m) {
  # Đặc trưng trực giao với 1 và y -> w giữ nguyên 0 ở mọi bước, chỉ b thay đổi.
  set.seed(2)
  n <- 40
  y <- as.numeric(seq_len(n) <= 30)                  # 75% dương
  X <- matrix(rnorm(n * 3), ncol = 3)
  X <- qr.resid(qr(cbind(1, y)), X)                  # colSums(X) = 0 và t(X) %*% y = 0
  lr <- 0.15
  l2 <- 10.0                                         # lr * l2 < 2 để GD ổn định
  # bước 1 từ (w = 0, b = 0): b1 = lr (mean(y) - 0.5); bước 2 từ b = b1 khác 0 không được có l2 * b
  b1 <- lr * (mean(y) - 0.5)
  b2 <- b1 - lr * (1 / (1 + exp(-b1)) - mean(y))
  model <- fit_logreg(m, X, y, lr = lr, n_iters = 2, l2 = l2)
  assert_true(all_close(model$w, 0.0, atol = 1e-9), "w phải giữ bằng 0 trên dữ liệu này")
  assert_true(all_close(model$b, b2, atol = 1e-9),
              sprintf("bước cập nhật b chứa L2? b = %.6f, mong đợi %.6f", model$b, b2))
  # hội tụ: b -> logit(mean(y)) dù l2 lớn
  model <- fit_logreg(m, X, y, lr = lr, n_iters = 1000, l2 = l2)
  assert_true(all_close(model$b, log(3.0), atol = 1e-4),
              sprintf("b hội tụ về %.4f, mong đợi log(0.75/0.25) = %.4f: đừng phạt bias", model$b, log(3)))
}


test_l2_matches_sklearn <- function(m) {
  # sklearn tối thiểu C·Σ loss + ½‖w‖², trùng mean loss + (l2/2)‖w‖² khi C = 1/(n·l2)
  d <- read_ref("02_l2_data.csv")
  ref <- read_ref("02_l2_sklearn.csv")
  X <- unname(as.matrix(d[, c("x1", "x2", "x3")]))
  model <- fit_logreg(m, X, d$y, lr = 1.0, n_iters = 1500, l2 = ref$l2)
  coef <- c(ref$coef1, ref$coef2, ref$coef3)
  assert_true(all_close(model$w, coef, atol = 1e-4),
              sprintf("w = %s khác sklearn %s", paste(round(model$w, 5), collapse = " "),
                      paste(round(coef, 5), collapse = " ")))
  assert_true(all_close(model$b, ref$intercept, atol = 1e-4),
              sprintf("b = %.5f khác sklearn %.5f", model$b, ref$intercept))
}


test_confusion_and_prf <- function(m) {
  check_cm <- function(y_true, y_pred, expected, what) {
    cm <- m$confusion_matrix(y_true, y_pred)
    assert_true(is.numeric(cm) && length(dim(cm)) == 2 && identical(as.integer(dim(cm)), c(2L, 2L)),
                paste(what, ": confusion_matrix phải luôn là ma trận số 2 x 2, kể cả khi vắng một lớp",
                      "(table() trên vector thường bỏ mất hàng/cột của lớp vắng mặt)"))
    assert_true(all(cm == matrix(expected, nrow = 2, byrow = TRUE)),
                paste(what, ": sai. Hàng 1 là TN, FP; hàng 2 là FN, TP (matrix() cần byrow = TRUE)"))
  }
  check_prf <- function(y_true, y_pred, expected, what) {
    out <- m$precision_recall_f1(y_true, y_pred)
    assert_named_list(out, c("precision", "recall", "f1"), "precision_recall_f1")
    for (nm in c("precision", "recall", "f1")) {
      assert_number(out[[nm]], paste0(what, ": ", nm, " (mẫu số 0 thì trả 0)"))
    }
    assert_true(all_close(c(out$precision, out$recall, out$f1), expected),
                sprintf("%s: precision, recall, f1 phải là %s", what, paste(signif(expected, 4), collapse = ", ")))
  }

  yt <- c(1, 0, 1, 1, 0, 0, 1, 0)
  yp <- c(1, 0, 0, 1, 1, 0, 1, 0)
  check_cm(yt, yp, c(3, 1, 1, 3), "ví dụ B2")
  check_prf(yt, yp, c(0.75, 0.75, 0.75), "ví dụ B2")

  # bốn ô khác nhau: TN = 4, FP = 3, FN = 1, TP = 2
  yt <- c(0, 0, 0, 0, 0, 0, 0, 1, 1, 1)
  yp <- c(0, 0, 0, 0, 1, 1, 1, 0, 1, 1)
  check_cm(yt, yp, c(4, 3, 1, 2), "ca TN = 4, FP = 3, FN = 1, TP = 2")
  check_prf(yt, yp, c(2 / 5, 2 / 3, 0.5), "ca TN = 4, FP = 3, FN = 1, TP = 2")

  # vắng lớp
  check_cm(c(1, 1), c(0, 0), c(0, 0, 2, 0), "y_true toàn 1, y_pred toàn 0")
  check_cm(c(0, 0), c(0, 0), c(2, 0, 0, 0), "mọi nhãn đều 0")

  # mẫu số bằng 0 thì giá trị đó bằng 0
  zero <- m$precision_recall_f1(c(1, 1), c(0, 0))
  assert_named_list(zero, c("precision", "recall", "f1"), "precision_recall_f1")
  assert_true(isTRUE(zero$precision == 0) && isTRUE(zero$recall == 0) && isTRUE(zero$f1 == 0),
              "y_true = c(1, 1), y_pred = c(0, 0): cả ba phải bằng 0, không NaN")
  check_prf(c(0, 0), c(1, 0), c(0, 0, 0), "không có positive thật (recall là 0/0)")
}


test_roc_auc <- function(m) {
  auc <- m$roc_auc(c(0, 0, 1, 1), c(0.1, 0.4, 0.35, 0.8))
  assert_number(auc, "roc_auc")
  assert_true(all_close(auc, 0.75), "ví dụ B3: AUC = 0.75")
  # theory.md mục 8.3: có điểm bằng nhau giữa positive và negative
  assert_true(all_close(m$roc_auc(c(0, 1, 0, 1, 0), c(0.3, 0.5, 0.5, 0.8, 0.9)), 3.5 / 6),
              "ví dụ mục 8.3: AUC = 3.5/6; cặp bằng điểm được tính 0.5")
  d <- read_ref("02_roc_data.csv")                       # có nhiều điểm bằng nhau
  ref <- read_ref("02_roc_sklearn.csv")$roc_auc
  auc <- m$roc_auc(d$y, d$score)
  assert_number(auc, "roc_auc trên 300 mẫu")
  assert_true(all_close(auc, ref), sprintf("%.6f khác sklearn %.6f trên 300 mẫu", auc, ref))
}


test_pr_auc <- function(m) {
  # tính tay: thứ tự giảm dần 0.8(+), 0.4(−), 0.35(+), 0.1(−) -> AP = ½·1 + ½·(2/3)
  ap <- m$pr_auc(c(0, 0, 1, 1), c(0.1, 0.4, 0.35, 0.8))
  assert_number(ap, "pr_auc")
  assert_true(all_close(ap, 5 / 6), "AP bậc thang khác 5/6: không nội suy hình thang, dùng Σ (R_n − R_{n−1})·P_n")

  d <- read_ref("02_pr_data.csv")
  ref <- read_ref("02_pr_sklearn.csv")
  check_case <- function(name, msg) {
    y <- d$y[d$case == name]
    s <- d$score[d$case == name]
    want <- ref$average_precision[ref$case == name]
    got <- m$pr_auc(y, s)
    assert_number(got, "pr_auc")
    assert_true(all_close(got, want), sprintf("%s: %.6f khác sklearn %.6f", msg, got, want))
  }
  for (trial in 0:4) check_case(paste0("trial", trial), sprintf("lần %d", trial))
  # điểm trùng giữa positive và negative: phải gộp chung một ngưỡng
  # (ba điểm 0.5 có nhãn 1, 1, 0: cài không gộp, xếp positive trước negative, cho 0.5833 thay vì 0.5)
  check_case("ties", "xử lý điểm bằng nhau sai")
  # theory.md mục 9.3 và bài tính tay B4
  assert_true(all_close(m$pr_auc(c(1, 0, 1, 1, 0), c(0.9, 0.6, 0.6, 0.6, 0.3)), 5 / 6),
              "ví dụ mục 9.3: các mẫu cùng điểm 0.6 đi chung một ngưỡng, AP = 0.8333")
  assert_true(all_close(m$pr_auc(c(1, 0, 1, 1, 0), c(0.9, 0.7, 0.7, 0.4, 0.2)), 29 / 36), "bài tính tay B4: AP = 29/36")
  # positive nằm ở điểm THẤP NHẤT: ngưỡng cuối cùng (mọi mẫu đoán dương) vẫn phải được tính
  assert_true(all_close(m$pr_auc(c(1, 0, 1), c(0.9, 0.5, 0.2)), 5 / 6),
              "y = c(1, 0, 1), scores = c(0.9, 0.5, 0.2): AP = 5/6; dự đoán dương khi score >= ngưỡng (không phải >)")
}


test_best_threshold_by_cost <- function(m) {
  cost_of <- function(y, pred, cost_fn, cost_fp) {
    cost_fn * sum(y == 1 & !pred) + cost_fp * sum(y == 0 & pred)
  }
  check_threshold <- function(y, s, cost_fn, cost_fp) {
    out <- m$best_threshold_by_cost(y, s, cost_fn, cost_fp)
    assert_named_list(out, c("threshold", "total_cost"), "best_threshold_by_cost")
    thr <- out$threshold
    total <- out$total_cost
    assert_number(thr, "threshold")
    assert_number(total, "total_cost")
    # vét cạn: mọi tập dự đoán dương ứng với một ngưỡng trong unique(s) và +Inf
    best <- min(vapply(c(sort(unique(s)), Inf), function(t) cost_of(y, s >= t, cost_fn, cost_fp), numeric(1)))
    assert_true(all_close(total, best), sprintf("total_cost %g khác chi phí nhỏ nhất %g", total, best))
    own <- cost_of(y, s >= thr, cost_fn, cost_fp)
    assert_true(all_close(own, total),
                sprintf("(scores >= %g) cho chi phí %g, khác total_cost %g", thr, own, total))
    thr
  }

  set.seed(6)
  y <- as.numeric(runif(300) < 0.3)
  s <- round(runif(300) + 0.5 * y, 2)
  for (costs in list(c(1, 1), c(10, 1), c(1, 10), c(3, 2))) check_threshold(y, s, costs[1], costs[2])
  # FN đắt hơn -> ngưỡng tối ưu thấp hơn (bắt nhiều positive hơn)
  thr_fn <- check_threshold(y, s, 20, 1)
  thr_fp <- check_threshold(y, s, 1, 20)
  assert_true(sum(s >= thr_fn) > sum(s >= thr_fp), "FN đắt phải dự đoán dương nhiều hơn")
  # tối ưu là dự đoán toàn âm: positive duy nhất kẹp giữa hai negative, FP rất đắt
  y <- c(0, 1, 0)
  s <- c(0.9, 0.8, 0.1)
  out <- m$best_threshold_by_cost(y, s, 1, 10)
  assert_true(isTRUE(out$total_cost == 1) && !any(s >= out$threshold),
              "phải chọn được ngưỡng lớn hơn max(scores) (dự đoán toàn âm, chi phí 1)")
  check_threshold(y, s, 1, 10)
}
