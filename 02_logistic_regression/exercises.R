# Module 02 — Logistic Regression & Metrics phân loại (bản R). Thay mỗi dòng
#     stop(errorCondition("TODO", class = "not_implemented"))
# bằng code của bạn.
#
# Chấm bài (gõ trong Terminal, đứng ở thư mục gốc của repo):
#     Rscript run.R 02              # chấm bài làm trong file này
#     Rscript run.R 02 -v           # in thêm traceback khi FAIL
#     Rscript run.R 02 --solution   # chạy test trên bài giải mẫu solutions.R
#
# Thử tay trong console R (gõ R trong Terminal, hoặc mở RStudio), đứng ở gốc repo:
#     source("02_logistic_regression/exercises.R")
#     sigmoid(c(-2, 0, 2))
#     X <- matrix(c(-3, -2, -1, 1, 2, 3), ncol = 1); y <- c(0, 1, 0, 1, 1, 1)   # ví dụ học sinh
#     model <- fit(LogisticRegressionGD(lr = 0.5, n_iters = 200), X, y)
#     c(model$w, model$b)                       # theory.md mục 5.3: gần 1.0019 và 1.4106
#     predict(model, X)
#
# Chỉ dùng base R (không cần cài gói nào).
#
# Bài 3 là lớp S3 hai bước như module 01 (theory_r.md của module 01, mục 5.3):
#     model <- LogisticRegressionGD(lr = 0.1, n_iters = 2000)   # tạo mô hình chưa fit
#     model <- fit(model, X, y)       # fit TRẢ VỀ mô hình đã fit; phải gán lại vào model
#     predict_proba(model, X_new)     # xác suất P(y = 1 | x)
#     predict(model, X_new)           # nhãn 0/1
# Mô hình là một list có class; thuộc tính đọc bằng model$w, model$b.
#
# Quy ước chung của module:
# - X là ma trận n x d (mỗi hàng một mẫu); nhãn y là vector 0/1 độ dài n (1 = lớp positive).
# - Khác module 01: KHÔNG gộp bias vào w. w là vector độ dài d, b là một số riêng.
# - Kết quả "vector" phải là vector thường, không phải ma trận một cột: X %*% w cho ra
#   ma trận n x 1, nên bọc drop(...) để bỏ dim. Test kiểm is.null(dim(ket_qua)).
# - Phép so sánh cho TRUE/FALSE. Chỗ đề đòi nhãn 0/1 thì phải trả SỐ (as.integer hoặc as.numeric).


# Generic: fit(model, ...) gọi fit.<class của model>(model, ...), predict_proba tương tự.
# Không sửa hai dòng này. predict() là generic có sẵn của R, không cần khai.
fit <- function(object, ...) UseMethod("fit")
predict_proba <- function(object, ...) UseMethod("predict_proba")


# Bài 1. Sigmoid ổn định số: σ(z) = 1 / (1 + e^{−z}).
#
# Đầu vào: z là vector số (có thể rất âm hoặc rất dương, ví dụ −1000, 1000).
# Trả về: vector cùng độ dài, mỗi phần tử là σ của phần tử tương ứng.
# Yêu cầu:
#   - Không sinh warning, không ra NaN với z = ±1000.
#   - sigmoid(-720) phải LỚN HƠN 0 (giá trị đúng cỡ 2e-313: rất nhỏ nhưng khác 0) và gần
#     exp(-720) với sai số tương đối 1e-6. Vì vậy đừng kẹp z vào khoảng hẹp như [-500, 500].
#   - Phải tự cài cho ổn định số: không dùng thẳng công thức 1 / (1 + exp(-z)) cho mọi z,
#     và không dùng hàm có sẵn plogis().
#
# Gợi ý: chọn MỘT trong hai cách.
#   (a) Hai nhánh theo dấu, dùng mặt nạ logic (theory_r.md của module 00, mục 6.3):
#         z >= 0:  σ(z) = 1 / (1 + e^{−z})
#         z <  0:  σ(z) = e^{z} / (1 + e^{z})
#       pos <- z >= 0, tạo sẵn vector kết quả numeric(length(z)), rồi tính mỗi công thức
#       chỉ trên phần tử của nhánh đó: z[pos] và z[!pos].
#   (b) Một công thức cho mọi z: σ(z) = e^{−L}, với L = log(1 + e^{−z}). Tính L theo đẳng thức
#         log(1 + e^{−z}) = max(0, −z) + log1p(e^{−|z|}),      trong đó log1p(a) = log(1 + a).
#       Vế phải không tràn vì số mũ −|z| không bao giờ dương. Tự viết thành code R; max ở đây
#       lấy trên từng phần tử của z (công cụ R cần dùng: theory_r.md của module này, mục 2.4).
#       Đừng rút thành exp(-log1p(exp(-z))): exp(720) vẫn tràn thành Inf nên kết quả ra đúng 0.
sigmoid <- function(z) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 2. Binary cross-entropy (BCE) trung bình.
#
# Đầu vào:
#   y: vector nhãn 0/1 độ dài n.
#   p: vector xác suất dự đoán P(y = 1) độ dài n.
#   eps: số dương rất nhỏ (mặc định 1e-12).
# Việc cần làm:
#   - Kẹp p vào đoạn [eps, 1 − eps] TRƯỚC khi lấy log.
#   - Trả trung bình của −[y log p + (1 − y) log(1 − p)] trên n mẫu.
# Trả về: một số.
#
# Gợi ý: pmin(pmax(p, eps), 1 - eps) kẹp từng phần tử. Đặt p làm đối số đầu: pmax(eps, p)
#   làm mất dim khi p là ma trận. log() của R là logarit tự nhiên.
binary_cross_entropy <- function(y, p, eps = 1e-12) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 3. Logistic regression nhị phân bằng batch gradient descent (lớp S3).
#
# Hàm mục tiêu: J = BCE trung bình + (l2 / 2) · sum(w^2). KHÔNG phạt bias b.
#
# Hàm dựng (cho sẵn): trả mô hình chưa fit, w = NULL, b = 0.
LogisticRegressionGD <- function(lr = 0.1, n_iters = 2000, l2 = 0.0) {
  structure(list(lr = lr, n_iters = n_iters, l2 = l2, w = NULL, b = 0), class = "LogisticRegressionGD")
}

# fit.LogisticRegressionGD(object, X, y):
#   Đầu vào: object là mô hình (đọc object$lr, object$n_iters, object$l2), X ma trận n x d,
#     y vector 0/1 độ dài n.
#   Việc cần làm:
#     - Khởi tạo w là vector d số 0 và b = 0.
#     - Lặp đúng n_iters bước batch GD (theory.md mục 5.1):
#         p = sigmoid(X w + b)
#         gradient theo w:  (1/n) t(X) (p − y) + l2 · w
#         gradient theo b:  mean(p − y)                      (không có số hạng l2)
#       Tính CẢ HAI gradient tại (w, b) hiện tại rồi mới cập nhật cả hai: w trừ lr · gradient của nó,
#       b cũng vậy.
#     - Gán object$w (vector thường độ dài d) và object$b (một số).
#   Trả về: object. Dòng cuối của hàm phải là object: R không sửa model của người gọi,
#     người gọi nhận bản đã fit qua model <- fit(model, X, y).
#
# Gợi ý: numeric(d) tạo vector d số 0. for (k in seq_len(object$n_iters)) { ... }.
#   crossprod(X, v) là t(X) %*% v. Cả X %*% w lẫn crossprod đều ra ma trận một cột: bọc drop().
#   Dùng lại sigmoid của bài 1.
fit.LogisticRegressionGD <- function(object, X, y, ...) {
  stop(errorCondition("TODO", class = "not_implemented"))
}

# predict_proba.LogisticRegressionGD(object, X):
#   Trả về: vector thường P(y = 1 | x) = sigmoid(X w + b), độ dài nrow(X).
#   X có thể khác số hàng với tập train, kể cả một hàng.
predict_proba.LogisticRegressionGD <- function(object, X, ...) {
  stop(errorCondition("TODO", class = "not_implemented"))
}

# predict.LogisticRegressionGD(object, X, threshold = 0.5):
#   Trả về: vector SỐ gồm 0 và 1, độ dài nrow(X). Nhãn là 1 khi xác suất ≥ threshold
#   (lớn hơn HOẶC BẰNG).
#
# Gợi ý: predict_proba(object, X) >= threshold cho TRUE/FALSE; as.integer() đổi thành 1/0.
predict.LogisticRegressionGD <- function(object, X, threshold = 0.5, ...) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 4. Confusion matrix nhị phân.
#
# Đầu vào: y_true, y_pred là hai vector 0/1 cùng độ dài.
# Trả về: ma trận số nguyên 2 x 2, hàng theo nhãn thật (0 rồi 1), cột theo dự đoán (0 rồi 1):
#       hàng 1:  TN  FP
#       hàng 2:  FN  TP
#   Luôn đủ 2 x 2, kể cả khi một lớp không xuất hiện (ô đó là 0).
#
# Gợi ý: sum(a == 0 & b == 1) đếm số vị trí thoả cả hai điều kiện.
#   matrix() mặc định điền theo CỘT; muốn điền theo hàng thì thêm byrow = TRUE.
#   Nếu dùng table(), hãy xem điều gì xảy ra khi y_pred toàn số 0.
confusion_matrix <- function(y_true, y_pred) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 5. Precision, recall, F1 của lớp 1.
#
# Đầu vào: y_true, y_pred là hai vector 0/1 cùng độ dài.
#   precision = TP / (TP + FP);  recall = TP / (TP + FN);  F1 = 2 P R / (P + R).
#   Giá trị nào có mẫu số bằng 0 thì bằng 0.
# Trả về: list(precision = <số>, recall = <số>, f1 = <số>).
#
# Gợi ý: có thể dùng confusion_matrix của bài 4, lấy ô bằng cm[hàng, cột].
#   R không báo lỗi khi tính 0 / 0 mà ra NaN: kiểm mẫu số trước (if ... else ...).
precision_recall_f1 <- function(y_true, y_pred) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 6. ROC-AUC theo công thức cặp (Mann–Whitney), xử lý điểm bằng nhau.
#
# Đầu vào: y_true vector 0/1 (có cả hai lớp); scores vector điểm số cùng độ dài (điểm cao
#   nghĩa là mô hình nghiêng về lớp 1).
# Trả về: một số. Xét mọi cặp (mẫu positive, mẫu negative); AUC là trung bình trên các cặp của
#       1 nếu điểm positive cao hơn, 0.5 nếu bằng nhau, 0 nếu thấp hơn.
#
# Gợi ý: scores[y_true == 1] lấy điểm nhóm positive. Có thể dùng hai vòng lặp, hoặc
#   outer(u, v, ">") cho ma trận TRUE/FALSE mà ô [i, j] là u[i] > v[j]; mean/sum đếm TRUE là 1.
roc_auc <- function(y_true, scores) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 7. PR-AUC dạng average precision (AP) bậc thang, khớp sklearn average_precision_score.
#
# Đầu vào: y_true vector 0/1 (có ít nhất một positive); scores vector điểm số cùng độ dài.
# Việc cần làm:
#   - Ngưỡng là các giá trị điểm PHÂN BIỆT, duyệt từ cao xuống thấp; dự đoán dương khi
#     score >= ngưỡng. Các mẫu điểm bằng nhau đi chung một ngưỡng.
#   - Tại ngưỡng thứ n tính precision P_n và recall R_n.
#   - AP = tổng trên n của (R_n − R_{n−1}) · P_n, với R_0 = 0. Không nội suy hình thang.
# Trả về: một số.
#
# Gợi ý: sort(unique(scores), decreasing = TRUE) cho các ngưỡng; diff(c(0, v)) cho các hiệu
#   liên tiếp của v, bắt đầu từ v[1] − 0.
pr_auc <- function(y_true, scores) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 8. Chọn ngưỡng làm tổng chi phí cost_fn · FN + cost_fp · FP nhỏ nhất.
#
# Đầu vào: y_true vector 0/1; scores vector điểm số cùng độ dài; cost_fn, cost_fp là chi phí
#   của một FN và một FP. Dự đoán dương khi scores >= threshold.
# Ứng viên: các giá trị phân biệt của scores, CỘNG một ngưỡng lớn hơn max(scores)
#   (dự đoán toàn âm; Inf hay max(scores) + 1 đều được).
# Trả về: list(threshold = <số>, total_cost = <số>). Nhiều ngưỡng cùng chi phí nhỏ nhất thì
#   trả ngưỡng nào trong số đó cũng được.
#
# Gợi ý: một vòng lặp qua các ứng viên là đủ. which.min(v) cho vị trí đầu tiên của số nhỏ nhất.
best_threshold_by_cost <- function(y_true, scores, cost_fn, cost_fp) {
  stop(errorCondition("TODO", class = "not_implemented"))
}
