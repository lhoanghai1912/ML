# Module 00 — Bài giải mẫu (bản R).
#
# Chấm: Rscript run.R 00 --solution


standardize <- function(X_train, X_test) {
  mu <- colMeans(X_train)
  centered <- sweep(X_train, 2, mu)                    # trừ mean của từng cột
  s <- sqrt(colSums(centered^2) / nrow(X_train))       # std chia n, giống NumPy .std()
  s[s == 0] <- 1                                       # cột hằng số: tránh chia 0
  list(
    X_train = sweep(centered, 2, s, "/"),
    X_test  = sweep(sweep(X_test, 2, mu), 2, s, "/")   # dùng mean/std của train
  )
}


train_test_split <- function(X, y, test_size = 0.2, seed = 0) {
  n <- nrow(X)
  set.seed(seed)
  idx <- sample(n)                                     # hoán vị ngẫu nhiên của 1..n
  n_test <- round(n * test_size)
  test_idx <- idx[seq_len(n_test)]
  train_idx <- idx[n_test + seq_len(n - n_test)]       # tránh bẫy idx[-integer(0)]
  list(
    X_train = X[train_idx, , drop = FALSE],
    X_test  = X[test_idx, , drop = FALSE],
    y_train = y[train_idx],
    y_test  = y[test_idx]
  )
}


one_hot <- function(y, n_classes) {
  out <- matrix(0, nrow = length(y), ncol = n_classes)
  out[cbind(seq_along(y), y)] <- 1                     # hàng i, cột y[i]
  out
}


softmax <- function(Z) {
  Z <- Z - apply(Z, 1, max)   # vector độ dài n lặp dọc cột → trừ max của đúng hàng đó
  E <- exp(Z)
  E / rowSums(E)
}


numerical_gradient <- function(f, x, eps = 1e-5) {
  x <- as.numeric(x)
  g <- numeric(length(x))
  for (i in seq_along(x)) {
    e <- numeric(length(x))
    e[i] <- eps
    g[i] <- (f(x + e) - f(x - e)) / (2 * eps)
  }
  g
}


gradient_descent <- function(grad, x0, lr = 0.1, n_iters = 100) {
  x <- as.numeric(x0)
  history <- vector("list", n_iters + 1)
  history[[1]] <- x
  for (t in seq_len(n_iters)) {
    x <- x - lr * grad(x)
    history[[t + 1]] <- x
  }
  list(x = x, history = history)
}


pairwise_sq_distances <- function(A, B) {
  A_sq <- rowSums(A^2)                                 # độ dài m
  B_sq <- rowSums(B^2)                                 # độ dài n
  D <- outer(A_sq, B_sq, "+") - 2 * A %*% t(B)         # m x n
  D[D < 0] <- 0                                        # kẹp sai số làm tròn
  D
}
