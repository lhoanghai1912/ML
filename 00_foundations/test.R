# Test cho module 00 (bản R). Bộ chấm run.R gọi từng hàm test_*(m) theo thứ tự trong file;
# m là environment chứa các hàm của bài làm, gọi bằng m$ten_ham(...).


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

# Std chia n (ddof = 0) của từng cột, tính độc lập với bài làm.
col_std_n <- function(X) sqrt(colMeans(sweep(X, 2, colMeans(X))^2))

# Kiểm out là list có đúng các tên fields.
assert_named_list <- function(out, fields, fn_name) {
  assert_true(is.list(out) && all(fields %in% names(out)),
              sprintf("%s phải trả về list có tên: %s", fn_name, paste(fields, collapse = ", ")))
}


# ---- Test ----

test_standardize <- function(m) {
  set.seed(1)
  Xtr <- matrix(rnorm(100 * 3, mean = 5, sd = 3), nrow = 100, ncol = 3)
  Xtr[, 3] <- 7  # cột hằng số
  Xte <- matrix(rnorm(20 * 3, mean = 5, sd = 3), nrow = 20, ncol = 3)
  out <- m$standardize(Xtr, Xte)
  assert_named_list(out, c("X_train", "X_test"), "standardize")
  a <- out$X_train
  b <- out$X_test
  assert_true(is.matrix(a) && identical(dim(a), c(100L, 3L)), "X_train phải là ma trận 100 x 3")
  assert_true(is.matrix(b) && identical(dim(b), c(20L, 3L)), "X_test phải là ma trận 20 x 3")
  assert_true(all_close(colMeans(a[, 1:2]), 0, atol = 1e-9), "mean train phải = 0")
  assert_true(all_close(col_std_n(a[, 1:2]), 1, atol = 1e-9),
              "std train (chia n) phải = 1; sd() của R chia n - 1")
  assert_true(all(is.finite(a)), "cột hằng số gây chia 0")
  assert_true(all_close(a[, 3], 0, atol = 1e-12), "cột hằng số sau chuẩn hoá phải toàn 0")
  mu <- colMeans(Xtr)
  s <- col_std_n(Xtr)
  s[3] <- 1
  expected <- sweep(sweep(Xte, 2, mu), 2, s, "/")
  assert_true(all_close(b[, 1], expected[, 1]), "test phải dùng mean/std của train")
  assert_true(all_close(b, expected), "test phải dùng mean/std của train (mọi cột)")
}


test_train_test_split <- function(m) {
  X <- matrix(0:49, nrow = 25, ncol = 2, byrow = TRUE)  # hàng i = c(2(i-1), 2(i-1)+1) → X[, 1] %/% 2 = y
  y <- 0:24
  out <- m$train_test_split(X, y, test_size = 0.2, seed = 0)
  fields <- c("X_train", "X_test", "y_train", "y_test")
  assert_named_list(out, fields, "train_test_split")
  Xtr <- out$X_train; Xte <- out$X_test; ytr <- out$y_train; yte <- out$y_test
  assert_true(is.matrix(Xtr) && is.matrix(Xte), "X_train và X_test phải là ma trận")
  assert_true(is.null(dim(ytr)) && is.null(dim(yte)), "y_train và y_test phải là vector thường")
  assert_true(nrow(Xte) == 5 && length(yte) == 5 && nrow(Xtr) == 20 && length(ytr) == 20,
              "kích thước sai: phải có 20 mẫu train, 5 mẫu test")
  assert_true(ncol(Xtr) == 2 && ncol(Xte) == 2, "X_train và X_test phải giữ đủ 2 cột")
  assert_true(all(Xtr[, 1] %/% 2 == ytr), "X train và y train bị lệch nhau")
  assert_true(all(Xte[, 1] %/% 2 == yte), "X test và y test bị lệch nhau")
  assert_true(identical(as.integer(sort(c(ytr, yte))), 0:24), "mất/trùng mẫu")

  # cùng seed → kết quả giống hệt
  again <- m$train_test_split(X, y, test_size = 0.2, seed = 0)
  for (f in fields) {
    assert_true(identical(out[[f]], again[[f]]), "cùng seed phải cho cùng một cách chia")
  }

  # có xáo trộn: tập test không phải 5 mẫu đầu hay 5 mẫu cuối
  test_set <- sort(as.integer(yte))
  assert_true(!identical(test_set, 0:4) && !identical(test_set, 20:24),
              "tập test là khối liên tiếp ở đầu/cuối → chưa xáo trộn")

  # seed khác nhau → (với các seed này) phải có cách chia khác nhau
  sets <- character(0)
  for (s in 0:4) {
    yt <- m$train_test_split(X, y, test_size = 0.2, seed = s)$y_test
    sets <- c(sets, paste(sort(yt), collapse = ","))
  }
  assert_true(length(unique(sets)) > 1, "đổi seed mà tập test không đổi → seed bị bỏ qua?")

  # test_size = 0 → tập test rỗng, train giữ đủ 25 mẫu (bẫy idx[-integer(0)])
  zero <- m$train_test_split(X, y, test_size = 0, seed = 0)
  assert_true(is.matrix(zero$X_train) && nrow(zero$X_train) == 25 && length(zero$y_train) == 25,
              "test_size = 0 phải giữ đủ 25 mẫu train (bẫy idx[-integer(0)] cho vector rỗng)")
  assert_true(is.matrix(zero$X_test) && nrow(zero$X_test) == 0 && length(zero$y_test) == 0,
              "test_size = 0 phải cho tập test rỗng (ma trận 0 hàng)")

  # Tập train hoặc tập test chỉ còn 0 hay 1 hàng: X vẫn phải là ma trận 2 cột.
  got_shape <- function(x) {
    if (is.matrix(x)) sprintf("nhận %d x %d, kiểm lại bộ chỉ số", nrow(x), ncol(x))
    else "kết quả không còn là ma trận, nhớ drop = FALSE"
  }
  for (size in c(1, 0.04, 0.96)) {
    n_test <- as.integer(round(25 * size))  # 25, 1, 24
    n_train <- 25L - n_test
    part <- m$train_test_split(X, y, test_size = size, seed = 0)
    assert_named_list(part, fields, "train_test_split")
    assert_true(is.matrix(part$X_train) && identical(dim(part$X_train), c(n_train, 2L)),
                sprintf("test_size = %s: X_train phải là ma trận %d x 2; %s",
                        size, n_train, got_shape(part$X_train)))
    assert_true(is.matrix(part$X_test) && identical(dim(part$X_test), c(n_test, 2L)),
                sprintf("test_size = %s: X_test phải là ma trận %d x 2; %s",
                        size, n_test, got_shape(part$X_test)))
    assert_true(length(part$y_train) == n_train && length(part$y_test) == n_test,
                sprintf("test_size = %s: y_train phải dài %d, y_test dài %d", size, n_train, n_test))
    assert_true(all(part$X_train[, 1] %/% 2 == part$y_train) && all(part$X_test[, 1] %/% 2 == part$y_test),
                sprintf("test_size = %s: X và y bị lệch nhau", size))
    assert_true(identical(as.integer(sort(c(part$y_train, part$y_test))), 0:24),
                sprintf("test_size = %s: mất/trùng mẫu", size))
  }
}


test_one_hot <- function(m) {
  out <- m$one_hot(c(1L, 3L, 2L, 3L), 3)  # nhãn 1..K (bản Python: 0..K-1)
  assert_true(is.matrix(out) && identical(dim(out), c(4L, 3L)), "one_hot phải trả ma trận 4 x 3")
  expected <- matrix(c(1, 0, 0,
                       0, 0, 1,
                       0, 1, 0,
                       0, 0, 1), nrow = 4, byrow = TRUE)
  assert_true(is.numeric(out) && all(out == expected), "sai vị trí số 1 (nhãn bắt đầu từ 1)")
  wide <- m$one_hot(c(2L, 2L), 4)
  assert_true(is.matrix(wide) && identical(dim(wide), c(2L, 4L)),
              "số cột phải là n_classes, không phải max(y)")
  assert_true(all(wide == matrix(c(0, 1, 0, 0,
                                   0, 1, 0, 0), nrow = 2, byrow = TRUE)),
              "n_classes > max(y): số 1 phải ở cột y[i], các cột khác bằng 0")
  single <- m$one_hot(3L, 4)
  assert_true(is.matrix(single) && identical(dim(single), c(1L, 4L)),
              "y chỉ có 1 phần tử vẫn phải cho ma trận 1 x n_classes (lấy hàng thì nhớ drop = FALSE)")
  assert_true(all(single == c(0, 0, 1, 0)), "y = 3: số 1 phải ở cột 3")
}


test_softmax <- function(m) {
  Z <- rbind(c(1, 2, 3), c(1000, 1000, 1000))
  P <- m$softmax(Z)
  assert_true(is.matrix(P) && identical(dim(P), c(2L, 3L)), "softmax phải trả ma trận 2 x 3")
  assert_true(all(is.finite(P)), "tràn số — nhớ trừ max")
  assert_true(all_close(rowSums(P), 1), "tổng mỗi hàng phải = 1")
  assert_true(all_close(P[1, ], c(0.09003057, 0.24472847, 0.66524096)), "hàng 1 sai giá trị")
  assert_true(all_close(P[2, ], 1 / 3), "hàng 2 phải đều 1/3")
}


test_numerical_gradient <- function(m) {
  f <- function(x) x[1]^2 + 3 * x[1] * x[2] + x[2]^2
  g <- m$numerical_gradient(f, c(1, 2))
  assert_true(is.numeric(g) && is.null(dim(g)) && length(g) == 2,
              "phải trả vector thường độ dài 2")
  # rtol = 0: sai phân tiến lệch cỡ 1e-5 ở đây, sai phân trung tâm lệch nhỏ hơn 1e-6 nhiều.
  assert_true(all_close(g, c(8, 7), atol = 1e-6, rtol = 0),
              "gradient tại (1, 2) phải ≈ (8, 7); dùng sai phân trung tâm")
}


test_gradient_descent <- function(m) {
  # f(x) = ‖x − center‖², cực tiểu tại center
  center <- c(3, -2)
  x0 <- c(0, 0)
  out <- m$gradient_descent(function(x) 2 * (x - center), x0, lr = 0.1, n_iters = 200)
  assert_named_list(out, c("x", "history"), "gradient_descent")
  assert_true(is.numeric(out$x) && is.null(dim(out$x)) && length(out$x) == 2,
              "x phải là vector thường độ dài 2")
  assert_true(all_close(out$x, center, atol = 1e-6), "chưa hội tụ về cực tiểu (3, -2)")
  assert_true(is.list(out$history), "history phải là list")
  assert_true(length(out$history) == 201, "history phải gồm x0 và mỗi bước")
  assert_true(all_close(out$history[[1]], x0, atol = 0, rtol = 0), "history[[1]] phải là x0")
  assert_true(all_close(out$history[[201]], out$x, atol = 0, rtol = 0),
              "phần tử cuối của history phải là x cuối")
}


test_pairwise_sq_distances <- function(m) {
  set.seed(0)
  A <- matrix(rnorm(7 * 4), nrow = 7)
  B <- matrix(rnorm(5 * 4), nrow = 5)
  D <- m$pairwise_sq_distances(A, B)
  expected <- matrix(0, nrow = 7, ncol = 5)
  for (i in 1:7) for (j in 1:5) expected[i, j] <- sum((A[i, ] - B[j, ])^2)  # cách chậm để đối chiếu
  assert_true(is.matrix(D) && identical(dim(D), c(7L, 5L)), "kết quả phải là ma trận 7 x 5")
  assert_true(all_close(D, expected), "khoảng cách sai")
  DA <- m$pairwise_sq_distances(A, A)
  assert_true(is.matrix(DA) && identical(dim(DA), c(7L, 7L)), "khi B = A, kết quả phải là ma trận 7 x 7")
  assert_true(all(DA >= 0), "có ô âm: nhớ kẹp kết quả >= 0")
  assert_true(all_close(diag(DA), 0, atol = 1e-10), "khoảng cách từ một hàng tới chính nó phải ≈ 0")
  # Đề cấm vòng lặp và họ apply trong thân hàm
  banned <- c("for", "while", "repeat", "apply", "sapply", "lapply", "vapply", "mapply",
              "Map", "Reduce", "Filter", "rapply", "tapply", "Vectorize")
  used <- intersect(all.names(body(m$pairwise_sq_distances)), banned)
  assert_true(length(used) == 0,
              sprintf("không được dùng vòng lặp/họ apply, thấy: %s", paste(used, collapse = ", ")))
}
