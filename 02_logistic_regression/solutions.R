# Module 02 — Bài giải mẫu (bản R).
#
# Chấm: Rscript run.R 02 --solution


# Generic dùng trong module: fit(model, X, y) trả bản đã fit, predict_proba(model, X) trả xác suất.
# predict() là generic có sẵn của R (gói stats), không khai lại.
fit <- function(object, ...) UseMethod("fit")
predict_proba <- function(object, ...) UseMethod("predict_proba")


# Bài 1. Hai nhánh theo dấu: mỗi công thức chỉ chạy trên phần tử mà nó không tràn số.
sigmoid <- function(z) {
  pos <- z >= 0
  out <- numeric(length(z))
  out[pos] <- 1 / (1 + exp(-z[pos]))                   # e^{-z} <= 1
  e <- exp(z[!pos])                                    # e^{z} < 1
  out[!pos] <- e / (1 + e)
  out
}


binary_cross_entropy <- function(y, p, eps = 1e-12) {
  p <- pmin(pmax(p, eps), 1 - eps)                     # p đứng đầu để pmax giữ thuộc tính của p
  -mean(y * log(p) + (1 - y) * log(1 - p))
}


LogisticRegressionGD <- function(lr = 0.1, n_iters = 2000, l2 = 0.0) {
  structure(list(lr = lr, n_iters = n_iters, l2 = l2, w = NULL, b = 0), class = "LogisticRegressionGD")
}

fit.LogisticRegressionGD <- function(object, X, y, ...) {
  n <- nrow(X)
  w <- numeric(ncol(X))
  b <- 0
  for (k in seq_len(object$n_iters)) {
    p <- sigmoid(drop(X %*% w) + b)
    error <- p - y                                     # vector độ dài n
    grad_w <- drop(crossprod(X, error)) / n + object$l2 * w
    grad_b <- mean(error)                              # bias không bị phạt L2
    w <- w - object$lr * grad_w
    b <- b - object$lr * grad_b
  }
  object$w <- w
  object$b <- b
  object                                               # trả bản đã fit: người gọi gán lại
}

predict_proba.LogisticRegressionGD <- function(object, X, ...) {
  if (is.null(object$w)) stop("LogisticRegressionGD chưa fit: gọi model <- fit(model, X, y) trước")
  sigmoid(drop(X %*% object$w) + object$b)
}

predict.LogisticRegressionGD <- function(object, X, threshold = 0.5, ...) {
  as.integer(predict_proba(object, X) >= threshold)    # TRUE/FALSE -> 1/0
}


confusion_matrix <- function(y_true, y_pred) {
  tn <- sum(y_true == 0 & y_pred == 0)
  fp <- sum(y_true == 0 & y_pred == 1)
  fn <- sum(y_true == 1 & y_pred == 0)
  tp <- sum(y_true == 1 & y_pred == 1)
  matrix(c(tn, fp,
           fn, tp), nrow = 2, byrow = TRUE)
}


precision_recall_f1 <- function(y_true, y_pred) {
  cm <- confusion_matrix(y_true, y_pred)
  fp <- cm[1, 2]
  fn <- cm[2, 1]
  tp <- cm[2, 2]
  precision <- if (tp + fp > 0) tp / (tp + fp) else 0
  recall <- if (tp + fn > 0) tp / (tp + fn) else 0
  f1 <- if (precision + recall > 0) 2 * precision * recall / (precision + recall) else 0
  list(precision = precision, recall = recall, f1 = f1)
}


roc_auc <- function(y_true, scores) {
  pos <- scores[y_true == 1]
  neg <- scores[y_true == 0]
  # mọi cặp (pos, neg): hàng theo pos, cột theo neg. Bộ nhớ O(n+ · n-), đủ cho bài tập.
  greater <- sum(outer(pos, neg, ">"))
  ties <- sum(outer(pos, neg, "=="))
  (greater + 0.5 * ties) / (as.numeric(length(pos)) * length(neg))
}


pr_auc <- function(y_true, scores) {
  thresholds <- sort(unique(scores), decreasing = TRUE)  # điểm bằng nhau chung một ngưỡng
  tp <- vapply(thresholds, function(t) sum(y_true == 1 & scores >= t), numeric(1))
  predicted <- vapply(thresholds, function(t) sum(scores >= t), numeric(1))
  precision <- tp / predicted                          # predicted >= 1 ở mọi ngưỡng
  recall <- tp / sum(y_true == 1)
  sum(diff(c(0, recall)) * precision)
}


best_threshold_by_cost <- function(y_true, scores, cost_fn, cost_fp) {
  candidates <- c(sort(unique(scores)), max(scores) + 1)   # phần tử cuối: dự đoán toàn âm
  costs <- vapply(candidates, function(t) {
    pred <- scores >= t
    cost_fn * sum(y_true == 1 & !pred) + cost_fp * sum(y_true == 0 & pred)
  }, numeric(1))
  best <- which.min(costs)
  list(threshold = candidates[best], total_cost = costs[best])
}
