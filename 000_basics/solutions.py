"""Module 000 — Bài giải mẫu (bản Python).

Chấm: python run.py 000 --solution
"""


def to_fahrenheit(celsius):
    return celsius * 9 / 5 + 32  # "/" của Python 3 luôn cho float


def grade(score):
    if score < 0 or score > 10:  # kiểm điểm không hợp lệ trước
        return "invalid"
    if score >= 8.5:  # các mốc xét từ cao xuống thấp: tới đây chắc chắn score <= 10
        return "A"
    elif score >= 7:  # tới đây chắc chắn score < 8.5
        return "B"
    elif score >= 5.5:
        return "C"
    elif score >= 4:
        return "D"
    else:
        return "F"


def sum_of_evens(xs):
    total = 0
    for x in xs:  # xs rỗng: vòng lặp không chạy lần nào, total giữ 0
        if x % 2 == 0:
            total += x
    return total


def first_index(xs, target):
    for i, x in enumerate(xs):  # i = 0, 1, 2, ...
        if x == target:
            return i  # return thoát hàm ngay, nên đây là lần gặp ĐẦU TIÊN
    return -1


def trim(xs, k=1):
    if 2 * k >= len(xs):
        return []
    return xs[k:len(xs) - k]  # không viết xs[k:-k]: khi k = 0 thành xs[0:0], ra list rỗng


def count_words(words):
    counts = {}
    for w in words:
        if w in counts:
            counts[w] += 1
        else:
            counts[w] = 1  # lần đầu gặp từ w: chưa có khoá, không được cộng vào
    return counts


def total_cost(cart, prices):
    total = 0
    for item, qty in cart.items():  # duyệt giỏ hàng, không duyệt bảng giá
        if item in prices:
            total += qty * prices[item]
    return total


def moving_average(xs, k):
    out = []
    for start in range(len(xs) - k + 1):  # k > len(xs): range của số âm là rỗng
        window = xs[start:start + k]
        out.append(sum(window) / k)
    return out


def pair_with_sum(xs, target):
    n = len(xs)
    for i in range(n):  # i nhỏ trước, nên cặp tìm thấy đầu tiên có i nhỏ nhất
        for j in range(i + 1, n):  # j bắt đầu từ i + 1: không dùng một phần tử hai lần
            if xs[i] + xs[j] == target:
                return [i, j]
    return []
