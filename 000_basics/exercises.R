# Module 000 — Nhập môn R (bản R). Thay mỗi dòng
#     stop(errorCondition("TODO", class = "not_implemented"))
# bằng code của bạn.
#
# Chấm bài (gõ trong Terminal, đứng ở thư mục gốc của repo):
#     Rscript run.R 000              # chấm bài làm trong file này
#     Rscript run.R 000 -v           # in thêm traceback khi FAIL
#     Rscript run.R 000 --solution   # chạy test trên bài giải mẫu solutions.R
#
# Thử tay trong console R (gõ R trong Terminal):
#     source("000_basics/exercises.R")
#     to_fahrenheit(100)
#
# Bản Python của cùng các bài nằm ở exercises.py (cùng tên hàm, cùng số thứ tự).
# Mọi kiến thức cần dùng đều có trong theory.md; cột "Đọc mục" ở cuối theory.md chỉ mục cần đọc.
# Chỉ dùng base R (không cần cài gói nào).
#
# Nhắc lại vài quy ước của R:
# - Chỉ số bắt đầu từ 1: x[1] là phần tử đầu, x[length(x)] là phần tử cuối.
# - a:b gồm cả a lẫn b. Bẫy: 1:0 là c(1, 0), KHÔNG phải dãy rỗng; seq_len(0) mới là dãy rỗng.
# - Hàm trả về giá trị của biểu thức cuối cùng trong thân hàm; return(x) trả ngay và thoát hàm.


# Bài 1. Đổi nhiệt độ từ độ C sang độ F.
#
# Đầu vào: celsius là một số, nhiệt độ theo độ C; có thể âm.
# Công thức: F = C * 9 / 5 + 32.
# Trả về: một số, nhiệt độ theo độ F.
# Ví dụ: to_fahrenheit(100) cho 212.
to_fahrenheit <- function(celsius) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 2. Xếp loại điểm thang 10.
#
# Đầu vào: score là một số.
# Trả về: một chuỗi (character độ dài 1), theo đúng thứ tự kiểm sau:
#     score < 0 hoặc score > 10  -> "invalid"
#     8.5 <= score <= 10         -> "A"
#     7 <= score < 8.5           -> "B"
#     5.5 <= score < 7           -> "C"
#     4 <= score < 5.5           -> "D"
#     0 <= score < 4             -> "F"
# Hai đầu mút 0 và 10 là điểm hợp lệ. Các mốc 8.5, 7, 5.5, 4 thuộc loại cao hơn
# (ví dụ: grade(7) là "B", grade(6.99) là "C").
grade <- function(score) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 3. Tổng các số chẵn trong một vector.
#
# Đầu vào: xs là vector số nguyên (có thể có số âm, số 0, hoặc là vector rỗng numeric(0)).
#   Một số x là chẵn khi x %% 2 == 0 (số 0 và các số như -4 cũng là số chẵn).
# Trả về: một số, tổng các phần tử chẵn của xs. Không có số chẵn nào (kể cả xs rỗng) thì trả 0.
# Ví dụ: sum_of_evens(c(1, 2, 3, 4)) cho 6.
sum_of_evens <- function(xs) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 4. Vị trí xuất hiện ĐẦU TIÊN của target trong xs.
#
# Đầu vào: xs là vector số (có thể rỗng); target là một số.
# Trả về: một số, chỉ số theo quy ước của R (phần tử đầu ở vị trí 1)
#   của phần tử đầu tiên bằng target.
#   Không có phần tử nào bằng target (kể cả xs rỗng) thì trả NA.
# Ví dụ: first_index(c(5, 3, 7, 3), 3) cho 2; first_index(c(5, 3), 9) cho NA.
# Bản Python của bài này trả chỉ số đếm từ 0 và trả -1 khi không thấy.
first_index <- function(xs, target) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 5. Bỏ k phần tử ở đầu và k phần tử ở cuối.
#
# Đầu vào: xs là vector (có thể rỗng); k là số nguyên >= 0, mặc định 1 (gọi trim(xs) nghĩa là k = 1).
# Trả về: vector gồm các phần tử còn lại, giữ nguyên thứ tự.
#   k = 0 thì trả vector có đủ mọi phần tử của xs.
#   2 * k >= length(xs) thì không còn gì: trả vector rỗng (độ dài 0).
#   NULL không được tính là vector rỗng, và c() không có đối số chính là NULL (mục 2.3):
#   trả vector rỗng có kiểu, ví dụ numeric(0).
# Ví dụ: trim(c(1, 2, 3, 4, 5)) cho c(2, 3, 4); trim(c(1, 2, 3, 4, 5), 2) cho 3.
# Chú ý: xem mục 4.4 và 6.2 của theory.md về x[-integer(0)] và 1:0.
trim <- function(xs, k = 1) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 6. Đếm số lần xuất hiện của mỗi từ.
#
# Đầu vào: words là vector chuỗi (character), có thể rỗng (character(0)).
# Trả về: một named list; mỗi từ khác nhau trong words là một tên, giá trị là số lần từ đó xuất hiện.
#   Thứ tự các phần tử không quan trọng. words rỗng thì trả list rỗng list().
# Phân biệt chữ hoa, chữ thường: "a" và "A" là hai từ khác nhau.
# Ví dụ: count_words(c("a", "b", "a")) cho list(a = 2, b = 1).
count_words <- function(words) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 7. Tính tiền một giỏ hàng.
#
# Đầu vào:
#   cart: named list, tên là tên món, giá trị là số lượng mua (số >= 0).
#   prices: named list, tên là tên món, giá trị là đơn giá (số).
# Trả về: một số, tổng của (số lượng * đơn giá) trên mọi món có trong cart.
#   Món nào có trong cart nhưng KHÔNG có trong prices (cửa hàng không bán) thì bỏ qua.
#   Món có trong prices mà không có trong cart thì không tính.
#   cart rỗng (list()) thì trả 0.
# Ví dụ: total_cost(list(tao = 3, cam = 2), list(tao = 5, cam = 4, le = 10)) cho 23.
total_cost <- function(cart, prices) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 8. Trung bình trượt cửa sổ k.
#
# Đầu vào: xs là vector số (có thể rỗng); k là số nguyên >= 1.
#   Một "cửa sổ" là k phần tử liền nhau của xs. Cửa sổ thứ nhất bắt đầu ở phần tử đầu,
#   cửa sổ sau dịch sang phải một vị trí, cho tới khi cửa sổ chạm phần tử cuối.
# Trả về: vector số, phần tử thứ i là trung bình cộng của cửa sổ thứ i.
#   Độ dài kết quả là length(xs) - k + 1.
#   k > length(xs) thì không có cửa sổ nào: trả vector số rỗng numeric(0).
#   NULL không được tính là vector rỗng, và c() không có đối số chính là NULL (mục 2.3).
# Ví dụ: moving_average(c(1, 2, 3, 4), 2) cho c(1.5, 2.5, 3.5).
moving_average <- function(xs, k) {
  stop(errorCondition("TODO", class = "not_implemented"))
}


# Bài 9. Tìm hai vị trí khác nhau có tổng bằng target.
#
# Đầu vào: xs là vector số (có thể rỗng); target là một số.
# Tìm hai chỉ số i < j (chỉ số R, đếm từ 1) sao cho xs[i] + xs[j] == target.
#   Mỗi phần tử chỉ được dùng một lần: i và j phải khác nhau.
#   Có nhiều cặp thỏa mãn thì chọn cặp có i nhỏ nhất; cùng i thì chọn j nhỏ nhất.
# Trả về: vector hai số c(i, j). Không có cặp nào thì trả vector rỗng (độ dài 0), ví dụ integer(0).
#   NULL không được tính là vector rỗng, và c() không có đối số chính là NULL (mục 2.3).
#   Hàm kết thúc bằng một vòng for cũng trả NULL: nhớ viết giá trị trả về SAU vòng lặp.
# Ví dụ: pair_with_sum(c(2, 4, 1, 3), 5) cho c(1, 4) (2 + 3), không phải c(2, 3) (4 + 1, i lớn hơn).
# Bản Python của bài này trả chỉ số đếm từ 0.
pair_with_sum <- function(xs, target) {
  stop(errorCondition("TODO", class = "not_implemented"))
}
