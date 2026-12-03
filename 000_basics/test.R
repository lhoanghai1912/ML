# Test cho module 000 (bản R). Bộ chấm run.R gọi từng hàm test_*(m) theo thứ tự trong file;
# m là environment chứa các hàm của bài làm, gọi bằng m$ten_ham(...).
#
# test.py kiểm đúng các ca này cho bản Python; chỗ nào là chỉ số thì bản R cộng thêm 1.


# ---- Hàm phụ cho test ----

# Dừng test với thông báo msg nếu ok không phải đúng một giá trị TRUE.
assert_true <- function(ok, msg = "điều kiện kiểm tra sai") {
  if (!isTRUE(ok)) stop(errorCondition(msg, class = "assertion_error", call = sys.call(-1)))
}

# a là đúng một số (không NA) và gần bằng b (số thực có sai số làm tròn, xem theory.md mục 3.1).
close_to <- function(a, b, tol = 1e-9) {
  is.numeric(a) && length(a) == 1 && !is.na(a) && abs(a - b) <= tol
}

# a là vector số (không phải list) cùng độ dài với b, từng phần tử gần bằng nhau.
all_close <- function(a, b, tol = 1e-9) {
  is.numeric(a) && !is.list(a) && length(a) == length(b) && isTRUE(all(abs(a - b) <= tol))
}

# a là vector (không phải list) cùng độ dài với b, từng phần tử bằng nhau.
same_values <- function(a, b) {
  is.atomic(a) && length(a) == length(b) && isTRUE(all(a == b))
}

# a là vector rỗng: độ dài 0, không phải list, không phải NULL.
is_empty_vector <- function(a) {
  !is.null(a) && !is.list(a) && length(a) == 0
}

# Dừng test nếu a không phải vector rỗng; NULL có thêm lời giải thích riêng.
assert_empty <- function(a, msg) {
  if (is.null(a)) {
    msg <- paste0(msg, "; nhận NULL, mà NULL (kể cả c()) không được tính là vector rỗng: ",
                  "trả numeric(0) hoặc integer(0)")
  }
  assert_true(is_empty_vector(a), msg)
}

# out là named list chứa đúng các tên của expected (thứ tự tên không quan trọng), giá trị bằng nhau.
same_named_list <- function(out, expected) {
  if (!is.list(out) || length(out) != length(expected)) return(FALSE)
  if (length(expected) == 0) return(TRUE)
  if (is.null(names(out)) || !setequal(names(out), names(expected))) return(FALSE)
  for (nm in names(expected)) {
    v <- out[[nm]]
    if (!(is.numeric(v) && length(v) == 1 && !is.na(v) && v == expected[[nm]])) return(FALSE)
  }
  TRUE
}


# ---- Test ----

test_to_fahrenheit <- function(m) {
  assert_true(close_to(m$to_fahrenheit(0), 32), "0 độ C phải là 32 độ F")
  assert_true(close_to(m$to_fahrenheit(100), 212), "100 độ C phải là 212 độ F")
  assert_true(close_to(m$to_fahrenheit(-40), -40), "-40 độ C phải là -40 độ F (số âm)")
  assert_true(close_to(m$to_fahrenheit(36.6), 97.88), "36.6 độ C phải là 97.88 độ F (số thực)")
}


test_grade <- function(m) {
  cases <- list(
    list(9, "A"), list(10, "A"), list(8.5, "A"),
    list(8.49, "B"), list(7, "B"),
    list(6.99, "C"), list(5.5, "C"),
    list(5, "D"), list(4, "D"),
    list(3.99, "F"), list(0, "F"),
    list(-0.5, "invalid"), list(10.5, "invalid")
  )
  for (cs in cases) {
    got <- m$grade(cs[[1]])
    assert_true(is.character(got) && length(got) == 1 && identical(unname(got), cs[[2]]),
                sprintf("grade(%s) phải là \"%s\", nhận %s", cs[[1]], cs[[2]],
                        paste(deparse(got), collapse = "")))
  }
}


test_sum_of_evens <- function(m) {
  assert_true(close_to(m$sum_of_evens(c(1, 2, 3, 4, 5, 6)), 12), "2 + 4 + 6 = 12")
  assert_true(close_to(m$sum_of_evens(c(7, 10, 13)), 10), "chỉ có 10 là số chẵn")
  assert_true(close_to(m$sum_of_evens(c(-4, -3, 0, 7)), -4), "-4 và 0 là số chẵn: tổng -4")
  assert_true(close_to(m$sum_of_evens(c(1, 3, 5)), 0), "không có số chẵn thì trả 0")
  assert_true(close_to(m$sum_of_evens(numeric(0)), 0), "vector rỗng thì trả 0")
}


test_first_index <- function(m) {
  xs <- c(5, 3, 7, 3)
  assert_true(close_to(m$first_index(xs, 3), 2), "3 xuất hiện đầu tiên ở vị trí 2 (chỉ số R đếm từ 1)")
  assert_true(close_to(m$first_index(xs, 5), 1), "phần tử đầu ở vị trí 1")
  assert_true(close_to(m$first_index(xs, 7), 3), "7 ở vị trí 3")
  miss <- m$first_index(xs, 9)
  assert_true(length(miss) == 1 && is.na(miss), "không thấy thì trả NA")
  empty <- m$first_index(numeric(0), 1)
  assert_true(length(empty) == 1 && is.na(empty), "vector rỗng thì trả NA")
}


test_trim <- function(m) {
  xs <- c(1, 2, 3, 4, 5)
  out <- m$trim(xs)
  assert_true(same_values(out, c(2, 3, 4)), "mặc định k = 1: bỏ một phần tử mỗi đầu")
  assert_true(same_values(m$trim(xs, 2), 3), "k = 2")
  assert_true(same_values(m$trim(c(7, 8, 9, 10), 1), c(8, 9)), "vector độ dài chẵn")
  assert_true(same_values(m$trim(xs, 0), c(1, 2, 3, 4, 5)),
              "k = 0 phải giữ đủ mọi phần tử (bẫy x[-integer(0)] và 1:0)")
  assert_empty(m$trim(xs, 3), "2k > độ dài: trả vector rỗng")
  assert_empty(m$trim(c(10, 20), 1), "2k = độ dài: trả vector rỗng")
  assert_empty(m$trim(numeric(0), 0), "xs là vector rỗng: trả vector rỗng")
  assert_true(identical(xs, c(1, 2, 3, 4, 5)), "không được sửa vector truyền vào")
}


test_count_words <- function(m) {
  out <- m$count_words(c("a", "b", "a", "c", "a"))
  assert_true(is.list(out), "count_words phải trả list (named list)")
  assert_true(same_named_list(out, list(a = 3, b = 1, c = 1)), "đếm sai")
  assert_true(same_named_list(m$count_words(c("meo", "cho", "cho")), list(meo = 1, cho = 2)), "đếm sai")
  assert_true(same_named_list(m$count_words(c("x", "X")), list(x = 1, X = 1)),
              "chữ hoa và chữ thường là hai từ khác nhau")
  assert_true(same_named_list(m$count_words(character(0)), list()), "vector rỗng thì trả list rỗng")
}


test_total_cost <- function(m) {
  prices <- list(tao = 5, cam = 4, le = 10)
  assert_true(close_to(m$total_cost(list(tao = 3, cam = 2), prices), 23), "3*5 + 2*4 = 23 (le không mua)")
  assert_true(close_to(m$total_cost(list(le = 1), prices), 10), "1*10 = 10")
  assert_true(close_to(m$total_cost(list(tao = 1, xoai = 2), prices), 5), "món không có giá phải bỏ qua")
  assert_true(close_to(m$total_cost(list(ca = 2), list(cam = 4)), 0), "'ca' và 'cam' là hai món khác nhau")
  assert_true(close_to(m$total_cost(list(), prices), 0), "giỏ rỗng thì trả 0")
}


test_moving_average <- function(m) {
  xs <- c(1, 2, 3, 4, 5)
  out <- m$moving_average(xs, 2)
  assert_true(all_close(out, c(1.5, 2.5, 3.5, 4.5)), "k = 2 sai")
  assert_true(all_close(m$moving_average(xs, 3), c(2, 3, 4)), "k = 3 sai")
  assert_true(all_close(m$moving_average(c(10, 0, 5), 1), c(10, 0, 5)), "k = 1: mỗi cửa sổ là một phần tử")
  assert_true(all_close(m$moving_average(xs, 5), 3), "k = độ dài: đúng một cửa sổ")
  assert_empty(m$moving_average(xs, 6), "k > độ dài: trả vector rỗng")
  assert_empty(m$moving_average(c(1, 2), 5), "k lớn hơn hẳn độ dài: trả vector rỗng")
  assert_empty(m$moving_average(numeric(0), 1), "xs là vector rỗng: trả vector rỗng")
}


test_pair_with_sum <- function(m) {
  out <- m$pair_with_sum(c(2, 4, 1, 3), 5)
  assert_true(same_values(out, c(1, 4)), "chọn cặp có i nhỏ nhất: c(1, 4) (2 + 3)")
  assert_true(same_values(m$pair_with_sum(c(1, 5, 3, 3, 2), 6), c(1, 2)), "1 + 5 = 6 ở vị trí 1 và 2")
  assert_true(same_values(m$pair_with_sum(c(1, 5, 3, 3, 2), 5), c(3, 5)),
              "3 + 2 = 5: cặp (3, 5) trước (4, 5)")
  assert_true(same_values(m$pair_with_sum(c(1, 4, 4), 5), c(1, 2)),
              "cùng i thì chọn j nhỏ nhất: c(1, 2), không phải c(1, 3)")
  assert_empty(m$pair_with_sum(c(3, 4, 5), 6), "3 + 3 dùng một phần tử hai lần: không tính")
  assert_empty(m$pair_with_sum(c(1, 2), 10), "không có cặp nào: trả vector rỗng")
  assert_empty(m$pair_with_sum(numeric(0), 0), "xs là vector rỗng: trả vector rỗng")
}
