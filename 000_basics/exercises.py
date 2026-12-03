"""Module 000 — Nhập môn Python (bản Python). Thay mỗi dòng `raise NotImplementedError` bằng code của bạn.

Chấm bài (gõ trong Terminal, đứng ở thư mục gốc của repo):
    python run.py 000              # chấm bài làm trong file này
    python run.py 000 -v           # in thêm traceback khi FAIL
    python run.py 000 --solution   # chạy test trên bài giải mẫu solutions.py

Bản R của cùng các bài nằm ở exercises.R (cùng tên hàm, cùng số thứ tự).
Mọi kiến thức cần dùng đều có trong theory.md; cột "Đọc mục" ở cuối theory.md chỉ mục cần đọc cho từng bài.
Không cần import thư viện nào: mọi bài làm được với list, dict, vòng lặp và điều kiện.

Nhắc lại vài quy ước của Python:
- Chỉ số bắt đầu từ 0: xs[0] là phần tử đầu, xs[len(xs) - 1] là phần tử cuối.
- Cắt lát xs[a:b] lấy các vị trí a, a+1, ..., b-1 (không lấy b) và tạo ra list MỚI.
- Hàm trả kết quả bằng return; hàm chạy hết thân mà không gặp return thì trả None.
"""


def to_fahrenheit(celsius):
    """Bài 1. Đổi nhiệt độ từ độ C sang độ F.

    Đầu vào: celsius là một số (int hoặc float), nhiệt độ theo độ C; có thể âm.
    Công thức: F = C * 9 / 5 + 32.
    Trả về: một số (float hoặc int đều được), nhiệt độ theo độ F.
    Ví dụ: to_fahrenheit(100) cho 212.0.
    """
    raise NotImplementedError


def grade(score):
    """Bài 2. Xếp loại điểm thang 10.

    Đầu vào: score là một số (int hoặc float).
    Trả về: một chuỗi (str), theo đúng thứ tự kiểm sau:
        score < 0 hoặc score > 10  -> "invalid"
        8.5 <= score <= 10         -> "A"
        7 <= score < 8.5           -> "B"
        5.5 <= score < 7           -> "C"
        4 <= score < 5.5           -> "D"
        0 <= score < 4             -> "F"
    Hai đầu mút 0 và 10 là điểm hợp lệ. Các mốc 8.5, 7, 5.5, 4 thuộc loại cao hơn
    (ví dụ: grade(7) là "B", grade(6.99) là "C").
    """
    raise NotImplementedError


def sum_of_evens(xs):
    """Bài 3. Tổng các số chẵn trong một list.

    Đầu vào: xs là list các số nguyên (int), có thể có số âm, số 0, hoặc list rỗng [].
    Một số x là chẵn khi x % 2 == 0 (số 0 và các số như -4 cũng là số chẵn).
    Trả về: một số nguyên, tổng các phần tử chẵn của xs. Không có số chẵn nào (kể cả xs rỗng) thì trả 0.
    Ví dụ: sum_of_evens([1, 2, 3, 4]) cho 6.
    """
    raise NotImplementedError


def first_index(xs, target):
    """Bài 4. Vị trí xuất hiện ĐẦU TIÊN của target trong xs.

    Đầu vào: xs là list các số (có thể rỗng); target là một số.
    Trả về: một số nguyên, chỉ số theo quy ước của Python (phần tử đầu ở vị trí 0)
        của phần tử đầu tiên bằng target.
        Không có phần tử nào bằng target (kể cả xs rỗng) thì trả -1.
    Ví dụ: first_index([5, 3, 7, 3], 3) cho 1; first_index([5, 3], 9) cho -1.
    Bản R của bài này trả chỉ số đếm từ 1 và trả NA khi không thấy.
    """
    raise NotImplementedError


def trim(xs, k=1):
    """Bài 5. Bỏ k phần tử ở đầu và k phần tử ở cuối.

    Đầu vào: xs là list (có thể rỗng); k là số nguyên >= 0, mặc định 1 (gọi trim(xs) nghĩa là k = 1).
    Trả về: một list MỚI gồm các phần tử còn lại, giữ nguyên thứ tự.
        k = 0 thì trả list có đủ mọi phần tử của xs.
        2 * k >= len(xs) thì không còn gì: trả list rỗng [].
    Không được sửa list xs truyền vào (sau khi gọi hàm, xs vẫn y như cũ).
    Ví dụ: trim([1, 2, 3, 4, 5]) cho [2, 3, 4]; trim([1, 2, 3, 4, 5], 2) cho [3].
    Chú ý: xem mục 4.4 của theory.md về xs[:-0].
    """
    raise NotImplementedError


def count_words(words):
    """Bài 6. Đếm số lần xuất hiện của mỗi từ.

    Đầu vào: words là list các chuỗi (str), có thể rỗng.
    Trả về: một dict; mỗi từ khác nhau trong words là một khoá, giá trị là số lần (int) từ đó xuất hiện.
        Thứ tự các khoá không quan trọng. words rỗng thì trả dict rỗng {}.
    Phân biệt chữ hoa, chữ thường: "a" và "A" là hai từ khác nhau.
    Ví dụ: count_words(["a", "b", "a"]) cho {"a": 2, "b": 1}.
    """
    raise NotImplementedError


def total_cost(cart, prices):
    """Bài 7. Tính tiền một giỏ hàng.

    Đầu vào:
        cart: dict, khoá là tên món (str), giá trị là số lượng mua (số >= 0).
        prices: dict, khoá là tên món (str), giá trị là đơn giá (số).
    Trả về: một số, tổng của (số lượng * đơn giá) trên mọi món có trong cart.
        Món nào có trong cart nhưng KHÔNG có trong prices (cửa hàng không bán) thì bỏ qua.
        Món có trong prices mà không có trong cart thì không tính.
        cart rỗng thì trả 0.
    Ví dụ: total_cost({"tao": 3, "cam": 2}, {"tao": 5, "cam": 4, "le": 10}) cho 23.
    """
    raise NotImplementedError


def moving_average(xs, k):
    """Bài 8. Trung bình trượt cửa sổ k.

    Đầu vào: xs là list các số (có thể rỗng); k là số nguyên >= 1.
    Một "cửa sổ" là k phần tử liền nhau của xs. Cửa sổ thứ nhất bắt đầu ở phần tử đầu,
    cửa sổ sau dịch sang phải một vị trí, cho tới khi cửa sổ chạm phần tử cuối.
    Trả về: một list các số (float), phần tử thứ i là trung bình cộng của cửa sổ thứ i.
        Độ dài kết quả là len(xs) - k + 1.
        k > len(xs) thì không có cửa sổ nào: trả list rỗng [].
    Ví dụ: moving_average([1, 2, 3, 4], 2) cho [1.5, 2.5, 3.5].
    """
    raise NotImplementedError


def pair_with_sum(xs, target):
    """Bài 9. Tìm hai vị trí khác nhau có tổng bằng target.

    Đầu vào: xs là list các số (có thể rỗng); target là một số.
    Tìm hai chỉ số i < j (chỉ số Python, đếm từ 0) sao cho xs[i] + xs[j] == target.
    Mỗi phần tử chỉ được dùng một lần: i và j phải khác nhau.
    Có nhiều cặp thỏa mãn thì chọn cặp có i nhỏ nhất; cùng i thì chọn j nhỏ nhất.
    Trả về: list hai số nguyên [i, j]. Không có cặp nào thì trả list rỗng [].
    Ví dụ: pair_with_sum([2, 4, 1, 3], 5) cho [0, 3] (2 + 3), không phải [1, 2] (4 + 1, i lớn hơn).
    Bản R của bài này trả chỉ số đếm từ 1.
    """
    raise NotImplementedError
