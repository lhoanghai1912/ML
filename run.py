"""Bộ chấm bài tự động.

Cách dùng:
    python run.py                 # chấm mọi module, dùng exercises.py
    python run.py 01 03           # chỉ chấm module 01 và 03 (khớp mã module: "00" chỉ là 00_foundations)
    python run.py 00b             # chỉ chấm 00b_data_handling
    python run.py 05 --solution   # chạy test trên solutions.py
    python run.py 05 -v           # in traceback đầy đủ khi FAIL
"""
import importlib.util
import pathlib
import sys
import time
import traceback
import warnings

# NumPy 2.0.x trên macOS (Accelerate) báo RuntimeWarning giả cho phép `@` dù dữ liệu hữu hạn.
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)

ROOT = pathlib.Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_module(folder, use_solution, verbose):
    target = folder / ("solutions.py" if use_solution else "exercises.py")
    test_file = folder / "test.py"
    if not target.exists() or not test_file.exists():
        return 0, 0, 0

    print(f"\n== {folder.name} ({target.name}) ==")
    sys.path.insert(0, str(folder))
    current = target
    try:
        m = load(target, f"{folder.name}_{target.stem}")
        current = test_file
        t = load(test_file, f"{folder.name}_test")
    except Exception as exc:  # noqa: BLE001 - lỗi import/cú pháp của một module không được dừng cả bộ chấm
        print(f"  ERROR {current.name}: {type(exc).__name__}: {exc}")
        if verbose:
            traceback.print_exc()
        return 0, 1, 0
    finally:
        sys.path.pop(0)

    tests = [(n, f) for n, f in vars(t).items() if n.startswith("test_") and callable(f)]
    passed = failed = todo = 0
    for name, fn in tests:
        start = time.time()
        try:
            fn(m)
            passed += 1
            print(f"  PASS  {name}  ({time.time() - start:.2f}s)")
        except NotImplementedError:
            todo += 1
            print(f"  TODO  {name}")
        except Exception as exc:  # noqa: BLE001 - muốn bắt mọi lỗi của bài làm
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
            if verbose:
                traceback.print_exc()
    return passed, failed, todo


def matches(folder_name, p):
    """Khớp theo mã module, không theo tiền tố chuỗi thô: "00" chỉ khớp 00_foundations (không khớp 00b_...)."""
    return folder_name == p or folder_name.startswith(p + "_") or (p.endswith("_") and folder_name.startswith(p))


def main():
    args = sys.argv[1:]
    use_solution = "--solution" in args
    verbose = "-v" in args
    prefixes = [a for a in args if not a.startswith("-")]

    folders = sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name[:2].isdigit())
    if prefixes:
        folders = [f for f in folders if any(matches(f.name, p) for p in prefixes)]

    total = [0, 0, 0]
    for folder in folders:
        for i, v in enumerate(run_module(folder, use_solution, verbose)):
            total[i] += v

    print(f"\nTổng: {total[0]} PASS, {total[1]} FAIL, {total[2]} TODO")
    sys.exit(1 if total[1] else 0)


if __name__ == "__main__":
    main()
