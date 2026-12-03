# Module 00 — Nền tảng (bản R). Thay mỗi dòng
#     stop(errorCondition("TODO", class = "not_implemented"))
# bằng code của bạn.
#
# Chấm bài (gõ trong Terminal, đứng ở thư mục gốc của repo):
#     Rscript run.R 00              # chấm bài làm trong file này
#     Rscript run.R 00 -v           # in thêm traceback khi FAIL
#     Rscript run.R 00 --solution   # chạy test trên bài giải mẫu solutions.R
#
# Thử tay trong console R (gõ R trong Terminal, hoặc mở RStudio):
#     source("00_foundations/exercises.R")
#     standardize(matrix(1:6, nrow = 3), matrix(1:2, nrow = 1))
#
# Chỉ dùng base R (không cần cài gói nào).
#
# Vài điều về R cần nhớ khi làm bài:
# - Chỉ số bắt đầu từ 1: x[1] là phần tử đầu, X[i, j] là ô hàng i cột j.
# - "Vector" là dãy số thường như c(1, 2, 3); không có dim, nên is.null(dim(x)) là TRUE.
#   "Ma trận" là vector có thêm dim: matrix(1:6, nrow = 2) có 2 hàng 3 cột, dim là c(2, 3).
# - Lấy một cột của ma trận, X[, 1], sẽ ra vector (R tự bỏ chiều).
#   Muốn giữ dạng ma trận khi lấy hàng/cột thì viết X[idx, , drop = FALSE].
# - Hàm trả về giá trị của biểu thức cuối cùng trong thân hàm (không cần chữ return).
# - Hàm muốn trả nhiều giá trị thì trả một list có tên, ví dụ list(a = 1, b = 2);
#   người gọi lấy ra bằng out$a, out$b.
# - Phép +, -, *, /, ^ giữa hai ma trận cùng kích thước làm theo từng phần tử.
#   Nhân ma trận là %*%, chuyển vị là t(X).


# Bài 1. Chuẩn hoá về mean 0, std 1 theo từng cột.
#
# Đầu vào:
#   X_train: ma trận số n_train hàng, d cột (mỗi hàng là một mẫu, mỗi cột một đặc trưng).
#   X_test:  ma trận số n_test hàng, cùng d cột.
# Việc cần làm:
#   - Tính mean và std của từng cột TRÊN X_train, rồi dùng chính hai bộ số đó cho cả
#     X_train và X_test:  (giá_trị - mean_cột) / std_cột.
#   - std ở đây chia cho n (số hàng của X_train), giống NumPy .std():
#         std_cột = sqrt( trung bình của (x - mean_cột)^2 ).
#     Chú ý: hàm sd() có sẵn của R chia cho n - 1, nên KHÔNG dùng sd() trần.
#   - Cột nào có std = 0 (cột hằng số) thì thay std của cột đó bằng 1 để tránh chia cho 0.
# Trả về: list(X_train = <ma trận n_train x d đã chuẩn hoá>,
#              X_test  = <ma trận n_test x d đã chuẩn hoá>)
#
# Gợi ý: colMeans(X) cho vector mean của từng cột; colSums(X) cho tổng từng cột.
#   Trừ mỗi cột cho một số khác nhau: sweep(X, 2, mu) (số 2 nghĩa là "theo cột").
#   Chia mỗi cột cho một số: sweep(X, 2, s, "/").
#   Bẫy: viết X - colMeans(X) KHÔNG trừ theo cột (R lặp vector theo cột, đi dọc từng cột),
#   kết quả sai mà không báo lỗi. Dùng sweep().
#   Đổi các phần tử bằng 0 của vector s thành 1: s[s == 0] <- 1
standardize <- function(X_train, X_test) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 2. Xáo trộn rồi chia dữ liệu thành tập train và tập test.
#
# Đầu vào:
#   X: ma trận n hàng, d cột.
#   y: vector độ dài n; y[i] là nhãn của hàng X[i, ].
#   test_size: tỉ lệ mẫu đưa vào tập test (số từ 0 đến 1), mặc định 0.2.
#   seed: số nguyên cho bộ sinh số ngẫu nhiên, mặc định 0.
# Việc cần làm:
#   - Gọi set.seed(seed), rồi idx <- sample(n) để có một hoán vị ngẫu nhiên của 1..n.
#     (Cùng seed thì sample(n) cho cùng hoán vị, nhờ đó kết quả lặp lại được.)
#     Lưu ý: set.seed() đổi bộ sinh số ngẫu nhiên của CẢ phiên R, không chỉ trong hàm:
#     sau khi gọi hàm, các lệnh ngẫu nhiên khác (rnorm, sample...) cũng đi tiếp từ seed này.
#   - n_test <- round(n * test_size). n_test phần tử ĐẦU của idx là chỉ số hàng của tập test,
#     phần còn lại của idx là chỉ số hàng của tập train.
#   - Lấy hàng của X và phần tử của y theo CÙNG một bộ chỉ số để X và y không lệch nhau.
# Trả về: list(X_train = <ma trận (n - n_test) x d>,
#              X_test  = <ma trận n_test x d>,
#              y_train = <vector độ dài n - n_test>,
#              y_test  = <vector độ dài n_test>)
#   X_train và X_test phải luôn là ma trận, kể cả khi chỉ còn 0 hoặc 1 hàng: dùng drop = FALSE.
#
# Gợi ý: seq_len(k) cho 1, 2, ..., k (và cho vector rỗng khi k = 0).
#   idx[seq_len(n_test)] là n_test phần tử đầu của idx.
#   Bẫy: idx[-seq_len(n_test)] khi n_test = 0 thành idx[-integer(0)], cho vector RỖNG
#   chứ không phải cả idx. Dùng idx[n_test + seq_len(n - n_test)] để lấy phần còn lại.
#   Số hàng của ma trận: nrow(X).
train_test_split <- function(X, y, test_size = 0.2, seed = 0) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 3. Mã hoá one-hot.
#
# Đầu vào:
#   y: vector số nguyên độ dài n, mỗi phần tử là nhãn lớp trong 1..n_classes.
#      (Bản Python dùng nhãn 0..K-1; bản R dùng 1..K cho khớp chỉ số bắt đầu từ 1.)
#   n_classes: số lớp K.
# Trả về: ma trận số n hàng, n_classes cột, toàn 0, riêng hàng i có số 1 ở cột y[i].
#   Ví dụ: one_hot(c(1, 3, 2), 3) cho
#       1 0 0
#       0 0 1
#       0 1 0
#   Số cột luôn là n_classes, kể cả khi y không chứa đủ mọi lớp.
#
# Gợi ý: matrix(0, nrow = n, ncol = K) tạo ma trận toàn 0.
#   Đặt nhiều ô cùng lúc bằng ma trận chỉ số hai cột (hàng, cột):
#   M[cbind(c(1, 2), c(3, 1))] <- 1 đặt M[1, 3] và M[2, 1] bằng 1.
#   seq_along(y) cho 1, 2, ..., length(y).
one_hot <- function(y, n_classes) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 4. Softmax theo từng hàng, ổn định số.
#
# Đầu vào: Z là ma trận số n hàng, k cột (mỗi hàng là điểm số của một mẫu cho k lớp).
# Việc cần làm: với mỗi hàng z, tính exp(z - max(z)) / sum(exp(z - max(z))).
#   Trừ max của hàng không đổi kết quả nhưng tránh exp() tràn số: exp(1000) là Inf trong R.
# Trả về: ma trận n x k, mỗi hàng là các số dương có tổng bằng 1.
#
# Gợi ý: apply(Z, 1, max) cho vector max của từng hàng (số 1 nghĩa là "theo hàng").
#   rowSums(E) cho vector tổng từng hàng.
#   Ma trận n x k trừ (hoặc chia) một vector độ dài n: R lặp vector đi dọc từng cột,
#   nên phần tử [i, j] được trừ (chia) cho phần tử thứ i của vector, đúng là "theo hàng".
softmax <- function(Z) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 5. Gradient số bằng sai phân trung tâm.
#
# Đầu vào:
#   f: hàm nhận một vector số x (độ dài d) và trả về MỘT số thực.
#   x: vector số độ dài d, điểm cần tính gradient.
#   eps: bước nhỏ, mặc định 1e-5.
# Việc cần làm: với mỗi thành phần i = 1..d,
#   tạo vector e toàn 0 có e[i] = eps, rồi
#   gradient[i] = (f(x + e) - f(x - e)) / (2 * eps).
# Trả về: vector số độ dài d (vector thường, không phải ma trận).
#
# Gợi ý: numeric(d) tạo vector d số 0. Vòng lặp: for (i in seq_along(x)) { ... }.
numerical_gradient <- function(f, x, eps = 1e-5) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 6. Gradient descent cơ bản.
#
# Đầu vào:
#   grad: hàm nhận vector x và trả về vector gradient tại x (cùng độ dài với x).
#   x0: vector điểm xuất phát.
#   lr: learning rate, mặc định 0.1.
#   n_iters: số bước lặp, mặc định 100.
# Việc cần làm: bắt đầu từ x = x0, lặp n_iters lần:  x <- x - lr * grad(x).
# Trả về: list(x = <vector x sau bước cuối>,
#              history = <list gồm n_iters + 1 vector>)
#   history[[1]] là x0, history[[t + 1]] là x sau bước thứ t.
#
# Gợi ý: vector("list", k) tạo một list có k ô trống.
#   Phần tử thứ i của list đọc/ghi bằng hai ngoặc vuông: history[[i]] <- x.
#   for (t in seq_len(n_iters)) { ... } lặp t = 1, 2, ..., n_iters.
gradient_descent <- function(grad, x0, lr = 0.1, n_iters = 100) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 7. Ma trận khoảng cách Euclid BÌNH PHƯƠNG giữa mọi hàng của A và mọi hàng của B.
#
# Đầu vào:
#   A: ma trận m hàng, d cột.
#   B: ma trận n hàng, d cột.
# Trả về: ma trận m x n, ô [i, j] = sum((A[i, ] - B[j, ])^2).
# Ràng buộc: KHÔNG dùng vòng lặp (for, while, repeat) và không dùng họ apply
#   (apply, sapply, lapply, vapply, mapply...). Test sẽ kiểm điều này.
#
# Gợi ý: ‖a − b‖² = ‖a‖² + ‖b‖² − 2 a·b.
#   rowSums(A^2) cho vector ‖A[i, ]‖² (độ dài m).
#   outer(u, v, "+") cho ma trận m x n có ô [i, j] = u[i] + v[j].
#   A %*% t(B) cho ma trận m x n có ô [i, j] = A[i, ] · B[j, ].
#   Sai số làm tròn có thể cho số âm rất nhỏ như -1e-16: đổi các ô âm thành 0, D[D < 0] <- 0.
pairwise_sq_distances <- function(A, B) {
  stop(errorCondition("TODO", class = "not_implemented"))
}
