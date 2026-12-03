# Module 000 — Bài giải mẫu (bản R).
#
# Chấm: Rscript run.R 000 --solution


to_fahrenheit <- function(celsius) {
  celsius * 9 / 5 + 32
}


grade <- function(score) {
  if (score < 0 || score > 10) {          # kiểm điểm không hợp lệ trước
    return("invalid")
  }
  if (score >= 8.5) {                     # các mốc xét từ cao xuống thấp
    "A"
  } else if (score >= 7) {                # tới đây chắc chắn score < 8.5
    "B"
  } else if (score >= 5.5) {
    "C"
  } else if (score >= 4) {
    "D"
  } else {
    "F"
  }                                       # giá trị của if/else là giá trị trả về của hàm
}


sum_of_evens <- function(xs) {
  total <- 0
  for (x in xs) {                         # xs rỗng: vòng lặp không chạy lần nào, total giữ 0
    if (x %% 2 == 0) {
      total <- total + x
    }
  }
  total
}


first_index <- function(xs, target) {
  for (i in seq_along(xs)) {              # không viết 1:length(xs): xs rỗng thì thành 1:0
    if (xs[i] == target) {
      return(i)                           # return() thoát hàm ngay: lần gặp ĐẦU TIÊN
    }
  }
  NA
}


trim <- function(xs, k = 1) {
  n <- length(xs)
  if (2 * k >= n) {
    return(xs[0])                         # xs[0] là vector rỗng cùng kiểu với xs
  }
  xs[(k + 1):(n - k)]                     # tới đây k + 1 <= n - k, nên a:b đi lên, không có bẫy 1:0
}


count_words <- function(words) {
  counts <- list()
  for (w in words) {
    if (w %in% names(counts)) {
      counts[[w]] <- counts[[w]] + 1
    } else {
      counts[[w]] <- 1                    # lần đầu gặp: counts[[w]] đang là NULL, không cộng được
    }
  }
  counts
}


total_cost <- function(cart, prices) {
  total <- 0
  for (item in names(cart)) {             # duyệt giỏ hàng; cart rỗng thì names() là NULL, không lặp
    if (item %in% names(prices)) {        # so khớp nguyên tên, không như $ (khớp một phần tên)
      total <- total + cart[[item]] * prices[[item]]
    }
  }
  total
}


moving_average <- function(xs, k) {
  n_windows <- length(xs) - k + 1
  if (n_windows <= 0) {
    return(numeric(0))                    # seq_len() của số âm báo lỗi, nên phải chặn trước
  }
  out <- numeric(n_windows)
  for (start in seq_len(n_windows)) {
    window <- xs[start:(start + k - 1)]   # k phần tử, tính cả hai đầu
    out[start] <- sum(window) / k
  }
  out
}


pair_with_sum <- function(xs, target) {
  n <- length(xs)
  for (i in seq_len(n)) {
    for (j in seq_len(n - i) + i) {       # j = i+1, ..., n; rỗng khi i = n (không dùng (i+1):n)
      if (xs[i] + xs[j] == target) {
        return(c(i, j))
      }
    }
  }
  integer(0)
}
