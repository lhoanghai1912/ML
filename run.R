# Bộ chấm bài tự động cho bản R (cách dùng giống run.py).
#
# Cách dùng (gõ trong Terminal):
#     Rscript run.R                 # chấm mọi module có bản R, dùng exercises.R
#     Rscript run.R 01 03           # chỉ chấm module 01 và 03 (khớp mã module: "00" chỉ là 00_foundations)
#     Rscript run.R 00b             # chỉ chấm 00b_data_handling
#     Rscript run.R 05 --solution   # chạy test trên solutions.R
#     Rscript run.R 05 -v           # in traceback khi FAIL
#
# Chạy được từ thư mục nào cũng được, ví dụ: Rscript ~/Documents/Study/ML/run.R 00
#
# Mỗi module cần hai file: bài làm (exercises.R hoặc solutions.R) và test.R.
# test.R khai các hàm test_ten(m); m là environment chứa hàm của bài làm, test gọi m$ten_ham(...).
# Trong test.R có sẵn biến data_dir: đường dẫn tuyệt đối tới thư mục data/ ở gốc repo
# (đọc CSV bằng file.path(data_dir, "iris.csv"), đúng dù chạy run.R từ thư mục nào).
# Bài chưa làm báo lỗi bằng stop(errorCondition("TODO", class = "not_implemented")) và được tính TODO.
#
# Toàn bộ code nằm trong local({ ... }) để không để lại biến nào trong global environment:
# bài làm được nạp vào environment con của global, nên sẽ không vô tình thấy biến của bộ chấm.

local({

  # Thư mục gốc repo = thư mục chứa file run.R (lấy từ đối số --file= mà Rscript tự thêm).
  find_root <- function() {
    file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
    if (length(file_arg) == 0) stop("Hãy chạy bằng: Rscript run.R [mã...] [--solution] [-v]")
    dirname(normalizePath(sub("^--file=", "", file_arg[1])))
  }

  # Khớp theo mã module, không theo tiền tố chuỗi thô: "00" chỉ khớp 00_foundations (không khớp 00b_...).
  matches <- function(folder_name, p) {
    folder_name == p || startsWith(folder_name, paste0(p, "_")) ||
      (endsWith(p, "_") && startsWith(folder_name, p))
  }

  # In ngăn xếp lời gọi đã lưu lúc lỗi xảy ra (chỉ khi có -v).
  print_traceback <- function(calls) {
    if (length(calls) == 0) {
      cat("    (không có lời gọi hàm nào; xem vị trí dòng:cột trong thông báo lỗi)\n")
      return(invisible())
    }
    cat("    Traceback (lời gọi ngoài cùng trước):\n")
    for (cl in calls) {
      sr <- attr(cl, "srcref")
      loc <- ""
      if (!is.null(sr)) {
        # srcref có thể không kèm srcfile, hoặc tên file rỗng: khi đó bỏ qua phần vị trí.
        file <- attr(sr, "srcfile")$filename
        if (is.character(file) && length(file) == 1 && !is.na(file) && nzchar(file)) {
          loc <- sprintf("  [%s:%d]", basename(file), sr[1])
        }
      }
      cat(sprintf("      %s%s\n", deparse(cl, nlines = 1)[1], loc))
    }
  }

  # Lấy ngăn xếp lời gọi bên trong handler: bỏ phần của bộ chấm (tới lời gọi `anchor`),
  # bỏ các khung nội bộ đứng ngay sau anchor (`skip`) và các khung của chính handler.
  capture_calls <- function(anchor, skip = character(0)) {
    calls <- sys.calls()
    calls <- calls[-c(length(calls) - 1, length(calls))]  # bỏ capture_calls() và handler gọi nó
    if (length(calls) > 0) {
      last <- deparse(calls[[length(calls)]][[1]], nlines = 1)[1]
      if (last %in% c(".handleSimpleError", "h")) calls <- calls[-length(calls)]
    }
    # So khớp sau khi bỏ thuộc tính: khi keep.source = TRUE, lời gọi trong sys.calls() mang thêm srcref.
    # Lấy lần khớp ĐẦU TIÊN (của bộ chấm): bài làm cũng có thể có lời gọi viết giống hệt anchor.
    hits <- which(vapply(calls, function(cl) identical(as.call(as.list(cl)), anchor), logical(1)))
    if (length(hits) > 0) calls <- calls[-seq_len(hits[1])]
    while (length(calls) > 0 && deparse(calls[[1]][[1]], nlines = 1)[1] %in% skip) calls <- calls[-1]
    calls
  }

  # Nạp một file .R vào environment env. Tạm đứng trong thư mục module để thông báo lỗi cú pháp
  # ghi gọn "solutions.R:dòng:cột" thay vì đường dẫn dài.
  source_into <- function(dir, file, env) {
    old <- setwd(dir)
    on.exit(setwd(old))
    source(file, local = env, encoding = "UTF-8", keep.source = TRUE)
    invisible(env)
  }

  # Tên các hàm test_* theo đúng thứ tự khai trong file (đọc từ cây cú pháp, không dùng ls()).
  test_names <- function(test_file) {
    exprs <- parse(test_file, encoding = "UTF-8", keep.source = FALSE)
    out <- character(0)
    for (e in exprs) {
      if (is.call(e) && length(e) == 3 &&
          (identical(e[[1]], as.name("<-")) || identical(e[[1]], as.name("="))) &&
          is.name(e[[2]]) && startsWith(as.character(e[[2]]), "test_")) {
        out <- c(out, as.character(e[[2]]))
      }
    }
    unique(out)
  }

  run_module <- function(root, folder, use_solution, verbose, named) {
    dir <- file.path(root, folder)
    target_name <- if (use_solution) "solutions.R" else "exercises.R"
    target <- file.path(dir, target_name)
    test_file <- file.path(dir, "test.R")
    missing <- c(target_name, "test.R")[!file.exists(c(target, test_file))]
    if (length(missing) > 0) {
      # Module chưa có bản R: bỏ qua; chỉ báo khi người dùng gọi đích danh mã module.
      if (named) cat(sprintf("\n== %s: chưa có bản R (thiếu %s) ==\n", folder, paste(missing, collapse = ", ")))
      return(c(0, 0, 0))
    }

    cat(sprintf("\n== %s (%s) ==\n", folder, target_name))

    # Nạp bài làm vào m, test vào t (t là con của m: S3 method khai trong bài làm vẫn tìm thấy).
    current <- target_name
    load_calls <- NULL
    loaded <- tryCatch(
      withCallingHandlers({
        m <- new.env(parent = globalenv())
        source_into(dir, target_name, m)
        current <- "test.R"
        t <- new.env(parent = m)
        t$data_dir <- file.path(root, "data")  # root đã là đường dẫn tuyệt đối (normalizePath)
        source_into(dir, "test.R", t)
        nms <- test_names(test_file)
        list(m = m, t = t, names = nms)
      }, error = function(e) {
        if (verbose) {
          load_calls <<- capture_calls(quote(source(file, local = env, encoding = "UTF-8", keep.source = TRUE)),
                                       skip = c("withVisible", "eval"))
        }
      }),
      error = function(e) e
    )
    if (inherits(loaded, "error")) {
      # Lỗi cú pháp/nạp của một module tính 1 FAIL, không dừng cả bộ chấm.
      cat(sprintf("  ERROR %s: %s: %s\n", current, class(loaded)[1], conditionMessage(loaded)))
      if (verbose) print_traceback(load_calls)
      return(c(0, 1, 0))
    }

    m <- loaded$m
    t <- loaded$t
    passed <- failed <- todo <- 0
    for (name in loaded$names) {
      if (!exists(name, envir = t, inherits = FALSE)) next
      fn <- get(name, envir = t, inherits = FALSE)
      if (!is.function(fn)) next
      start <- proc.time()[["elapsed"]]
      calls <- NULL
      res <- tryCatch(
        withCallingHandlers({
          fn(m)
          NULL
        }, error = function(e) if (verbose) calls <<- capture_calls(quote(fn(m)))),
        not_implemented = function(e) "todo",  # phải đứng trước error: not_implemented cũng là error
        error = function(e) e
      )
      if (is.null(res)) {
        passed <- passed + 1
        cat(sprintf("  PASS  %s  (%.2fs)\n", name, proc.time()[["elapsed"]] - start))
      } else if (identical(res, "todo")) {
        todo <- todo + 1
        cat(sprintf("  TODO  %s\n", name))
      } else {
        failed <- failed + 1
        cat(sprintf("  FAIL  %s: %s: %s\n", name, class(res)[1], conditionMessage(res)))
        if (verbose) print_traceback(calls)
      }
    }
    c(passed, failed, todo)
  }

  main <- function() {
    root <- find_root()
    args <- commandArgs(trailingOnly = TRUE)
    use_solution <- "--solution" %in% args
    verbose <- "-v" %in% args
    prefixes <- args[!startsWith(args, "-")]

    folders <- list.dirs(root, full.names = FALSE, recursive = FALSE)
    folders <- sort(folders[grepl("^[0-9]{2}", folders)], method = "radix")  # thứ tự như Python
    if (length(prefixes) > 0) {
      keep <- vapply(folders, function(f) any(vapply(prefixes, function(p) matches(f, p), logical(1))),
                     logical(1))
      folders <- folders[keep]
    }

    total <- c(0, 0, 0)
    for (folder in folders) {
      total <- total + run_module(root, folder, use_solution, verbose, named = length(prefixes) > 0)
    }

    cat(sprintf("\nTổng: %d PASS, %d FAIL, %d TODO\n", total[1], total[2], total[3]))
    quit(save = "no", status = if (total[2] > 0) 1 else 0)
  }

  main()
})
