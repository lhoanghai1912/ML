"""Test cho module 000 (bản Python). Bộ chấm run.py gọi từng hàm test_*(m);
m là module chứa các hàm của bài làm, gọi bằng m.ten_ham(...).

test.R kiểm đúng các ca này cho bản R; chỗ nào là chỉ số thì bản R cộng thêm 1.
"""


def close(a, b, tol=1e-9):
    """Hai số gần bằng nhau (số thực có sai số làm tròn, xem theory.md mục 3.1)."""
    return abs(a - b) <= tol


def all_close(xs, ys, tol=1e-9):
    return len(xs) == len(ys) and all(close(a, b, tol) for a, b in zip(xs, ys))


def test_to_fahrenheit(m):
    assert close(m.to_fahrenheit(0), 32), "0 độ C phải là 32 độ F"
    assert close(m.to_fahrenheit(100), 212), "100 độ C phải là 212 độ F"
    assert close(m.to_fahrenheit(-40), -40), "-40 độ C phải là -40 độ F (số âm)"
    assert close(m.to_fahrenheit(36.6), 97.88), "36.6 độ C phải là 97.88 độ F (số thực)"


def test_grade(m):
    cases = [
        (9, "A"), (10, "A"), (8.5, "A"),
        (8.49, "B"), (7, "B"),
        (6.99, "C"), (5.5, "C"),
        (5, "D"), (4, "D"),
        (3.99, "F"), (0, "F"),
        (-0.5, "invalid"), (10.5, "invalid"),
    ]
    for score, expected in cases:
        got = m.grade(score)
        assert got == expected, f"grade({score}) phải là {expected!r}, nhận {got!r}"


def test_sum_of_evens(m):
    assert m.sum_of_evens([1, 2, 3, 4, 5, 6]) == 12, "2 + 4 + 6 = 12"
    assert m.sum_of_evens([7, 10, 13]) == 10, "chỉ có 10 là số chẵn"
    assert m.sum_of_evens([-4, -3, 0, 7]) == -4, "-4 và 0 là số chẵn: tổng -4"
    assert m.sum_of_evens([1, 3, 5]) == 0, "không có số chẵn thì trả 0"
    assert m.sum_of_evens([]) == 0, "list rỗng thì trả 0"


def test_first_index(m):
    xs = [5, 3, 7, 3]
    assert m.first_index(xs, 3) == 1, "3 xuất hiện đầu tiên ở vị trí 1 (chỉ số Python đếm từ 0)"
    assert m.first_index(xs, 5) == 0, "phần tử đầu ở vị trí 0"
    assert m.first_index(xs, 7) == 2, "7 ở vị trí 2"
    assert m.first_index(xs, 9) == -1, "không thấy thì trả -1"
    assert m.first_index([], 1) == -1, "list rỗng thì trả -1"


def test_trim(m):
    xs = [1, 2, 3, 4, 5]
    out = m.trim(xs)
    assert isinstance(out, list), "trim phải trả list"
    assert out == [2, 3, 4], "mặc định k = 1: bỏ một phần tử mỗi đầu"
    assert m.trim(xs, 2) == [3], "k = 2"
    assert m.trim([7, 8, 9, 10], 1) == [8, 9], "list độ dài chẵn"
    assert m.trim(xs, 0) == [1, 2, 3, 4, 5], "k = 0 phải giữ đủ mọi phần tử (bẫy xs[:-0])"
    assert m.trim(xs, 3) == [], "2k > độ dài: trả list rỗng"
    assert m.trim([10, 20], 1) == [], "2k = độ dài: trả list rỗng"
    assert m.trim([], 0) == [], "list rỗng"
    assert xs == [1, 2, 3, 4, 5], "không được sửa list truyền vào"


def test_count_words(m):
    out = m.count_words(["a", "b", "a", "c", "a"])
    assert isinstance(out, dict), "count_words phải trả dict"
    assert out == {"a": 3, "b": 1, "c": 1}, f"đếm sai: {out}"
    assert m.count_words(["meo", "cho", "cho"]) == {"meo": 1, "cho": 2}, "đếm sai"
    assert m.count_words(["x", "X"]) == {"x": 1, "X": 1}, "chữ hoa và chữ thường là hai từ khác nhau"
    assert m.count_words([]) == {}, "list rỗng thì trả dict rỗng"


def test_total_cost(m):
    prices = {"tao": 5, "cam": 4, "le": 10}
    assert close(m.total_cost({"tao": 3, "cam": 2}, prices), 23), "3*5 + 2*4 = 23 (le không mua)"
    assert close(m.total_cost({"le": 1}, prices), 10), "1*10 = 10"
    assert close(m.total_cost({"tao": 1, "xoai": 2}, prices), 5), "món không có giá phải bỏ qua"
    assert close(m.total_cost({"ca": 2}, {"cam": 4}), 0), "'ca' và 'cam' là hai món khác nhau"
    assert close(m.total_cost({}, prices), 0), "giỏ rỗng thì trả 0"


def test_moving_average(m):
    xs = [1, 2, 3, 4, 5]
    out = m.moving_average(xs, 2)
    assert isinstance(out, list), "moving_average phải trả list"
    assert all_close(out, [1.5, 2.5, 3.5, 4.5]), f"k = 2 sai: {out}"
    assert all_close(m.moving_average(xs, 3), [2, 3, 4]), "k = 3 sai"
    assert all_close(m.moving_average([10, 0, 5], 1), [10, 0, 5]), "k = 1: mỗi cửa sổ là một phần tử"
    assert all_close(m.moving_average(xs, 5), [3]), "k = độ dài: đúng một cửa sổ"
    assert m.moving_average(xs, 6) == [], "k > độ dài: trả list rỗng"
    assert m.moving_average([1, 2], 5) == [], "k lớn hơn hẳn độ dài: trả list rỗng"
    assert m.moving_average([], 1) == [], "list rỗng"


def test_pair_with_sum(m):
    out = m.pair_with_sum([2, 4, 1, 3], 5)
    assert isinstance(out, list), "pair_with_sum phải trả list"
    assert out == [0, 3], f"chọn cặp có i nhỏ nhất: [0, 3] (2 + 3), nhận {out}"
    assert m.pair_with_sum([1, 5, 3, 3, 2], 6) == [0, 1], "1 + 5 = 6 ở vị trí 0 và 1"
    assert m.pair_with_sum([1, 5, 3, 3, 2], 5) == [2, 4], "3 + 2 = 5: cặp (2, 4) trước (3, 4)"
    assert m.pair_with_sum([1, 4, 4], 5) == [0, 1], "cùng i thì chọn j nhỏ nhất: [0, 1], không phải [0, 2]"
    assert m.pair_with_sum([3, 4, 5], 6) == [], "3 + 3 dùng một phần tử hai lần: không tính"
    assert m.pair_with_sum([1, 2], 10) == [], "không có cặp nào"
    assert m.pair_with_sum([], 0) == [], "list rỗng"
