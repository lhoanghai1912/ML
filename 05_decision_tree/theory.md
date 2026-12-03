# 05 — Decision Tree (CART)

## Học xong module này bạn làm được gì

- Đo độ "lẫn lộn" của một tập nhãn bằng Gini và entropy, tính tay được và biết vì sao hai độ đo này dùng được.
- Tính information gain của một phép chia, rồi tìm phép chia tốt nhất trên một bảng dữ liệu.
- Dựng trọn một cây phân loại bằng đệ quy, nói rõ khi nào dừng, lá đoán gì, cây sâu bao nhiêu, và dùng cây để dự đoán.
- Nhận ra overfit, chọn cách cắt tỉa, đọc feature importance một cách thận trọng.
- Làm hết 4 bài trong `exercises.py`, và có đủ nền cho module 06 (nhiều cây ghép lại).

## Cần biết trước

- Python cơ bản: hàm, lớp, `dict`, `while`, gọi hàm lồng nhau.
- NumPy cơ bản: `shape`, `X[:, j]` (lấy cột j), so sánh theo phần tử, `np.sum`, `np.mean`.
- Toán phổ thông: tỉ lệ phần trăm, luỹ thừa, logarit, đạo hàm của đa thức.
- Phần nền đầy đủ ở `00_foundations/theory.md`; các ô **Nhắc lại** trong bài tóm tắt đúng phần cần dùng.

## Bảng ký hiệu

| Ký hiệu | Nghĩa | Shape | Trong code |
|---|---|---|---|
| `X`, `y` | ma trận đặc trưng (mỗi hàng một mẫu); nhãn thật | `(n, d)`; `(n,)` | `X`, `y` |
| `ŷ` | dự đoán | `(n,)` | kết quả `predict` |
| `n` | số mẫu của tập đang xét (cả tập train ở gốc, hoặc số mẫu rơi vào một node) | số | `len(y)` |
| `n_train` | số mẫu cả tập train, khi cần phân biệt với `n` của node | số | |
| `d` | số đặc trưng (số cột) | số | `X.shape[1]` |
| `i`, `j` | chỉ số mẫu (hàng); chỉ số đặc trưng (cột), `j` đếm từ 0 như trong code | số | `j` |
| `x`, `x_j` | một mẫu; giá trị đặc trưng j của mẫu đó | `(d,)`; số | `X[i]`; `X[i, j]` |
| `K`, `k` | số lớp; chỉ số một lớp | số | |
| `p_k` | tỉ lệ mẫu thuộc lớp k | số | |
| `I(y)` | độ không thuần của tập nhãn y (ở đây `I` không phải ma trận đơn vị) | số | `gini(y)`, `entropy(y)` |
| `G`, `H` | Gini, entropy | số | |
| `t` | ngưỡng của một phép chia | số | `threshold` |
| `L`, `R` | "con trái", "con phải": `y_L`, `n_L`, `y_R`, `n_R` | | `y_left`, `y_right` |
| `IG` | information gain | số | `gain` |
| `v` | một node của cây | | `node` |

## Mục lục

1. Trực giác: chuỗi câu hỏi có/không
2. Độ không thuần: Gini và entropy
3. Information gain
4. Tìm phép chia tốt nhất
5. Xây cây bằng đệ quy và điều kiện dừng
6. Dự đoán
7. Overfit và cắt tỉa
8. Cây hồi quy và trọng số mẫu
9. Feature importance
10. Ưu, nhược, khi nào dùng
11. Lỗi hay gặp
12. scikit-learn

Cuối file: câu hỏi ôn tập, bài tính tay, bảng bài tập lập trình.

---

## 1. Trực giác: chuỗi câu hỏi có/không

**Phân loại** (classification) là đoán một **lớp** (nhãn rời rạc, như "mua" hay "không mua") từ các **đặc trưng** (feature, các cột dữ liệu như tuổi, thu nhập). **Cây quyết định** (decision tree) làm việc đó bằng một chuỗi câu hỏi có/không: "Tuổi ≤ 30?" → "Thu nhập ≤ 15 triệu?" → … → cuối đường là dự đoán. Cái khó là **tự tìm ra câu hỏi** từ dữ liệu: hỏi đặc trưng nào, so với con số nào, tới đâu thì dừng. Thuật toán trong bài tên là **CART** (Classification And Regression Trees).

### 1.1. Cây là gì: node, nhánh, lá, độ sâu

- **Node** (nút): một điểm của cây. Mỗi node giữ một nhóm mẫu train.
- **Gốc** (root): node đầu tiên, giữ toàn bộ tập train.
- **Node trong**: node có đặt một câu hỏi dạng `x_j ≤ t` ("đặc trưng j của mẫu có nhỏ hơn hoặc bằng ngưỡng t không?"). Nó có đúng hai **node con**: con trái nhận các mẫu trả lời "có", con phải nhận các mẫu trả lời "không". Cặp `(j, t)` gọi là một **phép chia** (split).
- **Lá** (leaf): node không hỏi gì thêm, chỉ giữ một **giá trị dự đoán**.
- **Độ sâu của một node**: số cạnh phải đi từ gốc tới nó. Gốc có độ sâu 0.
- **Độ sâu của cây** (depth): độ sâu của lá xa gốc nhất. Cây chỉ gồm đúng một lá (không hỏi câu nào) có depth = 0. Cây hỏi đúng một câu có depth = 1, gọi là **stump** (gốc cây cụt).

Chú ý: depth đếm số **câu hỏi** trên đường dài nhất, không đếm số node. Đường đi gốc → node → lá có 3 node nhưng depth là 2.

### 1.2. Ví dụ chạy suốt bài

Tám khách hàng, hai đặc trưng: `x_0` là tuổi, `x_1` là thu nhập (triệu đồng/tháng). Nhãn y: 0 = không mua, 1 = mua.

| Khách | Tuổi (x_0) | Thu nhập (x_1) | y |
|---|---|---|---|
| 1 | 22 | 10 | 0 |
| 2 | 25 | 22 | 1 |
| 3 | 28 | 14 | 0 |
| 4 | 35 | 12 | 1 |
| 5 | 40 | 9 | 1 |
| 6 | 45 | 18 | 1 |
| 7 | 50 | 30 | 1 |
| 8 | 55 | 25 | 1 |

Đến mục 5 ta sẽ dựng được cây sau. Trong bài, `[2, 6]` nghĩa là "2 mẫu lớp 0, 6 mẫu lớp 1".

```
                    tuổi ≤ 31.5 ?                      gốc, độ sâu 0: 8 khách [2, 6]
                   /             \
              có  /               \  không
                 /                 \
      thu nhập ≤ 18 ?             LÁ: mua (1)          độ sâu 1: [2, 1] và [0, 5]
        /          \
   có  /            \  không
      /              \
 LÁ: không (0)     LÁ: mua (1)                         độ sâu 2: [2, 0] và [0, 1]
```

Cây này có depth = 2, ba lá, hai node trong.

### 1.3. Cây chia không gian đặc trưng thành các hình chữ nhật

Mỗi câu hỏi `x_j ≤ t` là một đường cắt **song song với một trục**. Vẽ 8 khách lên mặt phẳng (tuổi, thu nhập), `o` là không mua, `M` là mua:

```
thu nhập
 32 +                 |
    |                 |                           M
 28 +                 |
    |                 |
 24 +                 |                                  M
    |        M        |
 20 +                 |
 18 +-----------------+                    M
 16 +                 |
    |            o    |
 12 +                 |    M
    |   o             |
  8 +                 |            M
    ++----------------+------------+--------------+--------------> tuổi
    20              31.5          40             50
```

(Vị trí các điểm được làm tròn theo ô chữ.) Đường đứng là câu hỏi ở gốc (tuổi ≤ 31.5). Đường ngang (thu nhập ≤ 18) chỉ có ở nửa trái, vì chỉ người trả lời "có" ở gốc mới bị hỏi tiếp. Tổng quát, cây chia không gian đặc trưng thành các **hình hộp chữ nhật song song với trục**, mỗi hộp là một lá và nhận cùng một dự đoán.

## 2. Độ không thuần: Gini và entropy (bài 1)

Muốn so các câu hỏi, ta cần một con số nói "nhóm này còn lẫn lộn tới mức nào". Nhóm chỉ toàn một lớp là **thuần** (pure), đoán rất dễ. Nhóm chia đều giữa các lớp là lẫn nhất. Con số đo mức lẫn gọi là **độ không thuần** (impurity).

### 2.1. Tỉ lệ lớp trong một node

> **Nhắc lại — tỉ lệ lớp** (nền tảng xác suất: module 00, mục 5).
> Trong một node có n mẫu, trong đó n_k mẫu thuộc lớp k, tỉ lệ `p_k = n_k / n`. Đó là xác suất bốc ngẫu nhiên một mẫu trong node thì trúng lớp k. Luôn có `0 ≤ p_k ≤ 1` và tổng `Σ p_k = 1`. Ký hiệu `Σ` nghĩa là cộng lại theo mọi lớp k.

Gốc của ví dụ có `[2, 6]`: n = 8, p_0 = 2/8 = 0.25, p_1 = 6/8 = 0.75. Impurity **chỉ phụ thuộc các tỉ lệ này**, không phụ thuộc tên lớp, thứ tự mẫu hay giá trị đặc trưng.

### 2.2. Gini

**Trực giác.** Bốc ngẫu nhiên một mẫu trong node, rồi đoán lớp của nó bằng cách bốc thêm một lần nữa (có hoàn lại, nên có thể trúng lại chính mẫu đó) và lấy lớp của lần bốc thứ hai. Xác suất đoán **sai** là Gini. Mẫu thứ nhất thuộc lớp k với xác suất p_k, khi đó đoán sai với xác suất `1 − p_k`:

```
G = Σ p_k (1 − p_k)
  = Σ p_k − Σ p_k²
  = 1 − Σ p_k²            (vì Σ p_k = 1)
```

**Các mốc.** Node thuần có một `p_k = 1`, các tỉ lệ khác bằng 0, nên `G = 0`. Khi K lớp chia đều (`p_k = 1/K`), `G = 1 − K·(1/K²) = 1 − 1/K` và đây là giá trị lớn nhất (chấp nhận, không chứng minh). Với hai lớp, đặt `p = p_1`:

```
G = 1 − p² − (1 − p)²  =  2p − 2p²  =  2p(1 − p)          lớn nhất 0.5 tại p = 0.5
```

**Ví dụ.** Gốc `[2, 6]`: `G = 1 − 0.25² − 0.75² = 1 − 0.0625 − 0.5625 = 0.375`. Con trái của gốc `[2, 1]`: `G = 1 − (2/3)² − (1/3)² = 4/9 ≈ 0.4444`. Con phải `[0, 5]`: `G = 0`.

### 2.3. Entropy

> **Nhắc lại — log₂.**
> `log₂ z = r` nghĩa là `2^r = z`: `log₂ 8 = 3`, `log₂ 1 = 0`, `log₂ 0.5 = −1`, `log₂ 0.25 = −2`. NumPy có sẵn `np.log2`. Với `0 < p < 1` thì `log₂ p < 0`, nên `−p·log₂ p` là số **dương**.

**Trực giác.** Một sự kiện có xác suất p gây "bất ngờ" `−log₂ p` (đơn vị **bit**): chắc chắn xảy ra (p = 1) thì 0 bit, đồng xu cân đối (p = 0.5) thì 1 bit, một trong 4 khả năng đều nhau (p = 0.25) thì 2 bit. **Entropy** là độ bất ngờ trung bình khi bốc một mẫu rồi xem lớp của nó:

```
H = −Σ p_k log₂ p_k          (chỉ lấy các lớp có p_k > 0)
```

**Quy ước `0 log 0 = 0`.** Lớp vắng mặt có `p_k = 0`, mà `log₂ 0` không xác định (tiến về −∞). Nhưng tích `p·log₂ p` tiến về 0 khi p tiến về 0 (với p = 0.001, `−p·log₂ p` chỉ còn 0.01), nên số hạng đó được quy ước bằng 0, tức bỏ qua lớp vắng mặt.

**Các mốc.** Node thuần: `H = 0`. K lớp chia đều: `H = log₂ K`, giá trị lớn nhất (chấp nhận), nên khác Gini, entropy có thể lớn hơn 1 khi có nhiều hơn hai lớp.

**Ví dụ.** Gốc `[2, 6]`: `H = −0.25·log₂ 0.25 − 0.75·log₂ 0.75 = 0.25·2 + 0.75·0.4150 = 0.8113`. Con trái `[2, 1]`: `H = 0.9183`. Con phải `[0, 5]`: `H = 0`.

### 2.4. So sánh các độ đo

Gini là mặc định của sklearn và tính nhanh hơn (không log). Entropy là độ đo của ID3/C4.5 (hai thuật toán cây ra đời trước), kết quả gần giống Gini. Cây hồi quy dùng MSE `mean((y − ȳ)²)` (mục 8.1). Node thuần (một lớp): Gini = 0, Entropy = 0. Nhị phân 50/50: Gini = 0.5, Entropy = 1.

Hai lớp, vẽ theo tỉ lệ `p` của lớp 1 (`g` là Gini, `h` là entropy, `*` là chỗ trùng nhau):

```
1.0 +               hhhhhhhhhhh
    |            hhh           hhh
    |         hhh                 hhh
    |       hh                       hh
    |      h                           h
0.5 +    hh        ggggggggggggg        hh
    |   h      gggg             gggg      h
    |  h   gggg                     gggg   h
    | h  gg                             gg  h
    |  gg                                 gg
0.0 +*g                                     g*
    ++---------+---------+---------+---------+--> p (tỉ lệ lớp 1)
     0        0.25      0.5       0.75       1
```

Cả hai bằng 0 ở hai đầu, lớn nhất ở giữa, và **cong lõm** (hình vòm: đoạn thẳng nối hai điểm trên đường nằm dưới đường). Tính cong này quan trọng ở mục 3.3.

### 2.5. Tính trong code: y rỗng, nhãn bất kỳ, số thực

Yêu cầu của bài 1: `gini(y)` và `entropy(y)` nhận mảng nhãn một chiều và trả về một số. **Mảng y rỗng trả về 0** cho cả hai.

- Công cụ để đếm: `np.unique(a, return_counts=True)`; với `a = ["b", "a", "b"]` được các giá trị `["a", "b"]` và số lần `[1, 2]`.
- Đừng viết riêng cho nhãn 0/1: test dùng mảng toàn số 2 và dữ liệu ba lớp.
- Mảng rỗng phải xử lý riêng: tổng của mảng rỗng là 0 nên `1 − Σ p_k²` ra 1 thay vì 0. `np.array([])` lại có kiểu số thực, hàm đếm số nguyên như `np.bincount` có thể báo `TypeError`.
- Trên máy, `0 * np.log2(0)` ra `nan` chứ không ra 0. Đừng chữa bằng cách cộng một số nhỏ vào trong log: node thuần khi đó có entropy khoảng `−1.44e-12`, mà test so với 0 bằng `==`. Chỉ lấy log của những p_k dương.

## 3. Information gain (bài 2)

### 3.1. Công thức và vì sao phải có trọng số

Một phép chia đưa n mẫu của node cha thành `n_L` mẫu sang trái và `n_R` mẫu sang phải (`n_L + n_R = n`). **Information gain** là độ không thuần giảm đi được:

```
IG = I(cha) − (n_L/n)·I(trái) − (n_R/n)·I(phải)
```

`I` là Gini hoặc entropy, chọn qua tham số `criterion` (`"gini"` hoặc `"entropy"`). Chặt chẽ ra, "information gain" là tên gốc khi dùng entropy; bộ bài này dùng tên đó cho cả hai (scikit-learn gọi là *impurity decrease*).

Trọng số `n_L/n`, `n_R/n` là tỉ lệ mẫu đi về mỗi bên: con chứa nhiều mẫu thì độ lẫn của nó đáng kể hơn. Ví dụ cha có 10 mẫu `[5, 5]`, Gini 0.5. Phép A cho `[1, 0]` và `[4, 5]` (Gini 0 và 0.4938), phép B cho `[4, 1]` và `[1, 4]` (đều 0.32). A chỉ tách được đúng một mẫu, vậy mà trung bình **không** trọng số lại khen A (0.2469 so với 0.32). Có trọng số thì IG của A chỉ là 0.0556, còn B là 0.1800.

### 3.2. Ví dụ số

Câu hỏi "tuổi ≤ 31.5" ở gốc của ví dụ: trái `[2, 1]` (3 khách), phải `[0, 5]` (5 khách).

```
Gini:     IG = 0.375  − (3/8)·0.4444 − (5/8)·0  = 0.375  − 0.1667 = 0.2083      (= 5/24)
Entropy:  IG = 0.8113 − (3/8)·0.9183 − (5/8)·0  = 0.8113 − 0.3444 = 0.4669
```

Hai thang đo khác nhau nên **chỉ so IG của các phép chia tính cùng một criterion**, đừng so 0.2083 với 0.4669.

Yêu cầu bài 2: `information_gain(y, y_left, y_right, criterion)` nhận ba mảng nhãn (không nhận X), với n là độ dài của `y` cha. Một bên rỗng thì số hạng của bên đó bằng 0 (impurity rỗng là 0, trọng số cũng 0), và IG ra 0.

### 3.3. Gain không bao giờ âm, và khi nào bằng 0

Với Gini và entropy, `IG ≥ 0` với mọi phép chia. Khi cả hai con đều không rỗng, `IG = 0` **đúng khi hai con có cùng tỉ lệ lớp với nhau** (và do đó giống cha). Chấp nhận, không chứng minh. Trực giác: tỉ lệ của cha là trung bình có trọng số của tỉ lệ hai con, và trên đường cong lõm, giá trị tại điểm trung bình cao hơn trung bình của hai giá trị (bằng nhau chỉ khi hai điểm trùng nhau).

Hệ quả: trong code, một IG âm rõ rệt (không phải cỡ 10⁻¹⁶) là dấu hiệu sai trọng số hoặc sai n. Và có những phép chia tách mẫu ra hai bên mà không đem lại gì (IG = 0).

## 4. Tìm phép chia tốt nhất (bài 3)

Ý tưởng thẳng nhất: **thử hết**. Với mỗi đặc trưng, thử mọi ngưỡng đáng thử, tính IG, giữ phép chia có IG lớn nhất.

### 4.1. Ngưỡng ứng viên: trung điểm giữa các giá trị duy nhất

Ngưỡng là số thực nên có vô hạn khả năng, nhưng trên dữ liệu train chỉ có hữu hạn cách chia **khác nhau**. Gọi `u₁ < u₂ < … < u_m` là các giá trị **duy nhất** (mỗi giá trị chỉ giữ một lần) của một đặc trưng trong node. Mọi t thuộc `[u_s, u_{s+1})` đều đưa sang trái đúng cùng một nhóm: các mẫu có giá trị `≤ u_s`. Vậy mỗi khoảng chỉ cần một đại diện, và CART lấy **trung điểm**:

```
t_s = (u_s + u_{s+1}) / 2,     s = 1, …, m − 1
```

Chọn điểm giữa để mẫu mới nằm quanh ranh giới được chia công bằng. Trên cột tuổi của ví dụ, mọi giá trị đều khác nhau:

```
tuổi:        22    25    28    35    40    45    50    55
y:            0     1     0     1     1     1     1     1
ngưỡng:         23.5  26.5  31.5  37.5  42.5  47.5  52.5
```

**Vì sao phải là giá trị duy nhất.** Cột `[3, 5, 3, 8, 8]` có giá trị duy nhất `3, 5, 8`, cho hai ngưỡng `4` và `6.5`. Nếu chỉ sắp xếp mà không bỏ trùng (`3, 3, 5, 8, 8`) thì xuất hiện thêm hai "trung điểm" 3 và 8. Ngưỡng 3 chia giống hệt ngưỡng 4 (thử lại vô ích, ngưỡng còn nằm đè lên dữ liệu); ngưỡng 8 đưa **mọi** mẫu sang trái, bên phải rỗng, không phải phép chia hợp lệ.

Đặc trưng chỉ có một giá trị trong node (`m = 1`) không có ngưỡng nào. Ngưỡng tính từ **các mẫu đang ở trong node**, nên node con tính lại ngưỡng của riêng nó. Quy ước chiều: **trái là `x_j ≤ t`, phải là `x_j > t`**.

> **Nhắc lại — mặt nạ boolean** (chi tiết: module 00, mục 6).
> Với `a = np.array([5, 2, 9, 4])`, phép so `a <= 4` cho `[False, True, False, True]`. Dùng mảng đó làm chỉ số thì giữ các phần tử ứng với True: `[2, 4]`; toán tử `~` đảo True/False nên cho `[5, 9]`. Mặt nạ tạo từ một cột lọc được mảng khác cùng số hàng. `np.unique(a)` trả về các giá trị duy nhất đã sắp xếp tăng dần.

### 4.2. Ví dụ số: tìm phép chia ở gốc

Gốc `[2, 6]`, Gini 0.375. Hai đặc trưng, mỗi cái 7 ngưỡng, tổng cộng 14 ứng viên, mỗi ô tính như mục 3.2:

| Tuổi (j = 0), ngưỡng | 23.5 | 26.5 | **31.5** | 37.5 | 42.5 | 47.5 | 52.5 |
|---|---|---|---|---|---|---|---|
| IG (Gini) | 0.1607 | 0.0417 | **0.2083** | 0.1250 | 0.0750 | 0.0417 | 0.0179 |

| Thu nhập (j = 1), ngưỡng | 9.5 | 11 | 13 | 16 | 20 | 23.5 | 27.5 |
|---|---|---|---|---|---|---|---|
| IG (Gini) | 0.0179 | 0.0417 | 0.0083 | 0.1250 | 0.0750 | 0.0417 | 0.0179 |

IG lớn nhất là 0.2083, tại tuổi ≤ 31.5. Đó là câu hỏi ở gốc, và kết quả của bài 3 là bộ ba `(feature, threshold, gain) = (0, 31.5, 0.2083…)`: `feature` là **chỉ số cột** j, `threshold` là ngưỡng t, `gain` là IG. Ngưỡng tuổi 23.5 tạo ngay một con thuần `[1, 0]` nhưng vẫn thua, vì con đó chỉ có 1 mẫu nên trọng số nhỏ.

### 4.3. Hoà gain, không có phép chia, và giá trị trả về

**Hoà.** Khi hai ứng viên cho IG bằng nhau, quy ước nên dùng là giữ ứng viên **gặp trước** khi duyệt j tăng dần rồi t tăng dần, tức chỉ thay khi IG **lớn hơn hẳn**. Docstring không quy định và test không phụ thuộc vào nó.

**Không có phép chia hợp lệ** (mọi đặc trưng đều chỉ có một giá trị, hoặc node có một mẫu): trả về `(None, None, 0.0)`. Test kiểm điều này với một X toàn số 1.

**Có phép chia nhưng IG lớn nhất bằng 0**: docstring không nói `best_split` phải trả gì. Cả hai cách (trả `None`, hoặc trả phép chia với gain 0) đều được, miễn là cây (mục 5) dừng khi gặp **một trong hai**: `feature` là `None`, hoặc `gain <= 0`.

**Bẫy số thực.** IG bằng 0 trên giấy có thể ra số rất nhỏ khác 0 trên máy: node `[3, 3]` chia thành `[1, 1]` và `[2, 2]`, phép tính `0.5 − (2/6)·0.5 − (4/6)·0.5` cho khoảng `5.55e-17`. Bài tập và test không đòi xử lý, cứ so với 0 như docstring.

### 4.4. Độ phức tạp

Ký hiệu `O(·)` mô tả thời gian tăng thế nào khi dữ liệu lớn lên, bỏ qua hằng số: `O(n²)` nghĩa là n gấp đôi thì thời gian khoảng gấp bốn.

**Cách duyệt ngây thơ:** ở một node n mẫu, mỗi đặc trưng có tối đa `n − 1` ngưỡng, mỗi ngưỡng quét lại n mẫu để đếm, tổng `O(d·n²)` (giả sử đếm tốn `O(n)`; cách đếm có sắp xếp thêm thừa số `log n`). Các node cùng độ sâu không chung mẫu, nên cả cây tốn tối đa `O(d·n_train²·depth)`.

**Cách nhanh** (thư viện dùng): sắp xếp rồi đẩy ngưỡng dần, cập nhật số đếm thay vì đếm lại; huấn luyện còn `O(d · n_train log n_train · depth)`. Bài tập không yêu cầu.

## 5. Xây cây bằng đệ quy và điều kiện dừng (bài 4: fit, depth)

### 5.1. Nhắc lại đệ quy

Sau khi chia gốc, mỗi con lại là một bài toán y hệt, chỉ nhỏ hơn. Hàm **tự gọi chính nó** để giải bài nhỏ hơn là hàm **đệ quy** (recursive). Nó cần **trường hợp cơ sở** (trả kết quả ngay) và **trường hợp đệ quy** (chia bài toán rồi tự gọi); ví dụ giai thừa: `0! = 1` là cơ sở, `n! = n·(n−1)!` là đệ quy. Quên trường hợp cơ sở, hoặc bài toán con không nhỏ đi, thì Python báo `RecursionError`.

### 5.2. Thuật toán CART

```
build(node_data, depth):
    nếu dừng (thuần nhất / depth = max_depth / số mẫu < min_samples_split):
        trả về lá (lớp đa số, hoặc mean với hồi quy)
    với mọi đặc trưng j, mọi ngưỡng t (trung điểm giữa các giá trị DUY NHẤT liên tiếp đã sắp xếp):
        chia trái = {x_j ≤ t}, phải = {x_j > t}
        tính độ giảm impurity (information gain)
    nếu không có phép chia hợp lệ, hoặc gain tốt nhất <= 0:
        trả về lá
    chọn (j, t) tốt nhất; đệ quy trái/phải (với depth + 1)
```

Đây là thuật toán **tham lam** (greedy): ở mỗi node chọn câu hỏi tốt nhất **ngay lúc đó** và không bao giờ quay lại sửa. Tìm cây tối ưu toàn cục là bài toán **NP-khó**, tức chưa ai biết cách giải nhanh khi dữ liệu lớn (chấp nhận, không chứng minh) → CART chọn tham lam từng bước.

### 5.3. Bốn điều kiện dừng và giá trị của lá

Một node trở thành lá khi **bất kỳ** điều nào sau đây đúng:

| Điều kiện | Chi tiết |
|---|---|
| Node thuần nhất | mọi nhãn trong node giống nhau |
| `depth == max_depth` | depth ở đây là độ sâu của node đang xét, gốc là 0. `max_depth=None` nghĩa là không giới hạn |
| số mẫu `< min_samples_split` | **nhỏ hơn hẳn**: node có đúng `min_samples_split` mẫu vẫn được chia |
| gain tốt nhất `<= 0` | gồm cả trường hợp không có phép chia hợp lệ nào |

Ví dụ biên: node 6 mẫu với `min_samples_split=6` **được chia**; với `min_samples_split=7` thì thành lá. `max_depth=1` cho tối đa một câu hỏi, `max_depth=0` cho một lá duy nhất. `min_samples_split` không cấm con có ít mẫu (node 10 mẫu vẫn chia được thành 3 và 7); điều kiện được xét lại khi tới lượt từng con.

**Giá trị của lá** là **lớp đa số** trong các mẫu train rơi vào lá, vì đoán lớp đó thì số mẫu train bị sai trong lá là ít nhất. Khi **hoà phiếu, chọn nhãn nhỏ nhất**: lá có nhãn `[2, 0, 2, 0]` dự đoán 0; lá `[1, 1, 3]` dự đoán 1. Một bẫy: giá trị lá phải là **nhãn**, không phải vị trí của nhãn trong một mảng đếm. Lá `[3, 7, 7]` dự đoán 7, không phải 1. Hàm `np.argmax` trả về **vị trí** đầu tiên đạt giá trị lớn nhất, hãy kiểm xem vị trí đó ứng với nhãn nào trong cách đếm của bạn. Đề bài giả định nhãn là số nguyên không âm.

### 5.4. Dựng trọn cây trên ví dụ

Tham số mặc định: `max_depth=None`, `min_samples_split=2`, `criterion="gini"`.

**Gốc (depth 0)**, 8 khách `[2, 6]`. Không thuần, đủ mẫu. Phép chia tốt nhất (mục 4.2) là tuổi ≤ 31.5, gain 0.2083 > 0. Chia.

**Con phải (depth 1)**, khách 4 đến 8, `[0, 5]`: thuần → lá, đoán 1.

**Con trái (depth 1)**, khách 1, 2, 3, `[2, 1]`, Gini 4/9. Ngưỡng tính lại từ ba khách này:

| Đặc trưng | Ngưỡng | Trái | Phải | IG |
|---|---|---|---|---|
| tuổi | 23.5 | `[1, 0]` | `[1, 1]` | 0.1111 |
| tuổi | 26.5 | `[1, 1]` | `[1, 0]` | 0.1111 |
| thu nhập | 12 | `[1, 0]` | `[1, 1]` | 0.1111 |
| thu nhập | 18 | `[2, 0]` | `[0, 1]` | **0.4444** |

Chọn thu nhập ≤ 18. Con trái `[2, 0]` (khách 1, 3) thuần → lá 0. Con phải `[0, 1]` (khách 2) thuần → lá 1. Hết node cần chia, được đúng cây ở mục 1.2.

Đặt `max_depth=1` thì con trái của gốc đã ở độ sâu 1 = `max_depth`, nên thành lá đa số `[2, 1]` → đoán 0. Cây đó đoán sai khách 2, đúng 7/8 mẫu train. Đặt `min_samples_split=4` cũng ra đúng cây ấy, vì con trái chỉ có 3 mẫu < 4.

### 5.5. XOR: giới hạn của cách chọn tham lam

**XOR** là bài toán bốn điểm với nhãn 1 khi **đúng một** trong hai đặc trưng bằng 1:

```
x_1
 1 +   1           0
   |
 0 +   0           1
   +---+-----------+--> x_0
       0           1
```

Gốc `[2, 2]`. Chia theo `x_0 ≤ 0.5` được `[1, 1]` và `[1, 1]`; chia theo `x_1 ≤ 0.5` cũng vậy. Mọi phép chia đều có IG = 0 (hai con cùng tỉ lệ lớp, mục 3.3), nên cây theo quy tắc "gain <= 0 thì dừng" **chỉ có một lá** (đoán 0 vì hoà phiếu, đúng 50%), dù hai câu hỏi liên tiếp sẽ tách được hoàn hảo. Cây tham lam không thấy được lợi ích của câu hỏi thứ hai.

Chỉ cần dữ liệu lệch một chút là cây đi tiếp được. Thêm một bản sao của điểm (0, 0) nhãn 0: gốc thành `[3, 2]`, chia theo `x_0` có `IG = 0.48 − (3/5)(4/9) − (2/5)(0.5) = 0.0133 > 0`, rồi mỗi con chia theo `x_1` là thuần, được cây depth 2 đúng cả năm mẫu.

### 5.6. Lớp DecisionTreeClassifier trong bài tập

Đã cho sẵn: `__init__(max_depth=None, min_samples_split=2, criterion="gini")` và `self.root = None`. Bạn viết:

- **`fit(X, y)` phải `return self`.** Test gọi nối chuỗi như `DecisionTreeClassifier().fit(X, y).depth()`; thiếu dòng này `fit` trả `None` và test báo `AttributeError`. Cây dựng được lưu vào `self.root`.
- **`predict(X)`** trả về mảng nhãn, mỗi hàng của X một nhãn (mục 6).
- **`depth()`** trả về độ sâu **thực tế** của cây đã dựng (mục 1.1), có thể nhỏ hơn `max_depth`; cây một lá trả 0.
- `criterion` của lớp phải được truyền tới nơi tìm phép chia; test có dữ liệu mà Gini và entropy ra hai cây khác nhau.

Docstring gợi ý biểu diễn node bằng `dict`. Node trong chứa hai cây con, và cây con cũng là một cây: cấu trúc này đệ quy.

## 6. Dự đoán (bài 4: predict)

Với một mẫu x:

1. Bắt đầu ở gốc.
2. Nếu node hiện tại là lá, trả về giá trị của lá.
3. Ngược lại, đọc câu hỏi `(j, t)` của node: nếu `x_j ≤ t` sang con trái, nếu không sang con phải. Quay lại bước 2.

Với ma trận X shape `(n, d)`, làm lần lượt từng hàng và gom kết quả thành mảng shape `(n,)`.

Ba khách mới trên cây của ví dụ:

| (tuổi, thu nhập) | Đường đi | Dự đoán |
|---|---|---|
| (27, 20) | 27 ≤ 31.5 → trái; 20 > 18 → phải | 1 |
| (31.5, 18) | 31.5 ≤ 31.5 → trái; 18 ≤ 18 → trái | 0 |
| (60, 5) | 60 > 31.5 → phải, gặp lá | 1 |

Hàng thứ hai là trường hợp biên: giá trị **bằng đúng** ngưỡng đi sang **trái**, phải khớp với quy ước lúc huấn luyện. Hàng thứ ba không hề dùng thu nhập. Mỗi mẫu chỉ đi một đường, nên dự đoán tốn `O(depth)` cho một mẫu, rất nhanh.

## 7. Overfit và cắt tỉa

### 7.1. Cây sâu học thuộc dữ liệu

Cây không giới hạn cứ chia cho tới khi mọi lá thuần, trong trường hợp xấu nhất tới mức mỗi lá chỉ còn một mẫu. Khi đó nó đúng 100% trên tập train, kể cả những mẫu nhãn bị ghi sai. (Ngoại lệ: hai mẫu có đặc trưng giống hệt nhau mà nhãn khác nhau thì không tách được; và với quy tắc dừng khi `gain <= 0`, cấu trúc kiểu XOR cũng làm cây dừng sớm.) Mô hình khớp cả nhiễu, đúng trên train nhưng kém trên dữ liệu mới, gọi là **overfit**; quá đơn giản, kém cả hai, là **underfit**.

**Accuracy** (độ chính xác) là tỉ lệ mẫu đoán đúng. **Tập validation** là phần dữ liệu để riêng, không dùng để huấn luyện, chỉ dùng để so các lựa chọn; **tập test** giữ riêng nữa, đo một lần ở cuối (module 00, mục 1).

**Thí nghiệm.** 600 điểm ngẫu nhiên trong hình vuông `[−1, 1]²`, nhãn 1 nếu điểm nằm trong hình tròn `x_0² + x_1² < 0.6`, sau đó **lật ngẫu nhiên 20% nhãn** (nhiễu). 200 điểm đầu để train, 400 điểm sau làm validation. Dùng cây của scikit-learn (`random_state=0`) với `max_depth` tăng dần:

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | None |
|---|---|---|---|---|---|---|---|---|---|
| Số lá | 2 | 4 | 8 | 13 | 18 | 24 | 37 | 46 | 63 |
| Accuracy train | 0.610 | 0.680 | 0.740 | 0.780 | 0.810 | 0.825 | 0.900 | 0.935 | 1.000 |
| Accuracy val | 0.545 | 0.625 | 0.670 | 0.750 | 0.718 | 0.688 | 0.675 | 0.645 | 0.635 |

Accuracy train tăng đều tới 100%, còn validation đạt đỉnh ở `max_depth=4` rồi giảm. Độ sâu 1–2 underfit (một, hai tầng câu hỏi không vẽ nổi hình tròn), cây sâu overfit. Vì 20% nhãn bị lật ngẫu nhiên, không mô hình nào kỳ vọng đúng quá khoảng 80% trên dữ liệu mới, nên train 100% là học thuộc nhiễu. Chọn độ sâu theo **validation**, không theo train; con số trung thực cuối cùng phải đo trên tập test.

### 7.2. Pre-pruning: dừng sớm

**Pre-pruning** (cắt tỉa trước) là đặt thêm điều kiện dừng để cây không mọc quá sâu. Tên tham số theo scikit-learn:

| Tham số | Dừng hoặc chặn khi | Có trong bài tập |
|---|---|---|
| `max_depth` | node đã ở độ sâu tối đa | có |
| `min_samples_split` | node có ít hơn số này thì không chia | có |
| `min_samples_leaf` | phép chia nào để một con ít hơn số này mẫu đều bị loại | không |
| `max_leaf_nodes` | giới hạn tổng số lá | không |
| `min_impurity_decrease` | chỉ chia nếu `(n/n_train)·IG` đạt ngưỡng này | không |

Phân biệt hai tham số hay nhầm: với node 10 mẫu, `min_samples_split=5` vẫn cho phép chia 1 và 9; còn `min_samples_leaf=5` chỉ cho phép chia 5 và 5.

Pre-pruning rẻ nhưng có thể dừng quá sớm: một phép chia gain thấp đôi khi mở đường cho phép chia rất tốt phía dưới (XOR là ví dụ cực đoan).

### 7.3. Post-pruning: cost-complexity pruning

**Post-pruning** (cắt tỉa sau) làm ngược lại: cho cây mọc đầy rồi cắt bớt những nhánh đem lại ít giá trị. Cách phổ biến là **cost-complexity pruning**, tham số `ccp_alpha` trong scikit-learn. Ý tưởng giống regularization ở module 01: chấm điểm cây bằng "độ lẫn còn lại cộng tiền phạt theo kích thước":

```
C_α(T) = C(T) + α · số_lá(T)
C(T)   = Σ trên các lá v:  (n_v / n_train) · I(v)
```

`T` là một cây, `n_v` là số mẫu train ở node v, `I(v)` là impurity của các mẫu đó, `C(T)` là impurity trung bình của các lá (tài liệu scikit-learn viết là R(T)), và `α ≥ 0` là giá phải trả cho mỗi lá. α = 0 giữ cây đầy đủ; α càng lớn cây càng nhỏ.

<details><summary>Khi nào cắt một nhánh: công thức α_eff và ví dụ 8 khách</summary>

**Khi nào nên cắt một nhánh?** Gọi `T_v` là cây con mọc từ node trong v. Giữ nguyên `T_v` tốn `C(T_v) + α·số_lá(T_v)`; biến v thành một lá tốn `C(v) + α·1`, với `C(v) = (n_v/n_train)·I(v)`. Cắt lợi hơn (hoặc bằng) khi

```
C(v) + α ≤ C(T_v) + α·số_lá(T_v)
⇔ α ≥ (C(v) − C(T_v)) / (số_lá(T_v) − 1)  =  α_eff(v)
```

`α_eff(v)` là "mức giá" mà từ đó nhánh v không còn đáng giữ. Thuật toán cắt nhánh có `α_eff` nhỏ nhất (yếu nhất), **tính lại** các `α_eff`, rồi lặp cho tới khi mọi `α_eff` đều lớn hơn `ccp_alpha`.

**Trên ví dụ 8 khách.** Cây đầy đủ có ba lá thuần nên `C(T) = 0`.

| Node trong v | C(v) nếu thành lá | C(T_v) | Số lá của T_v | α_eff |
|---|---|---|---|---|
| node "thu nhập ≤ 18" | (3/8)·(4/9) = 0.1667 | 0 | 2 | 0.1667 |
| gốc | 0.375 | 0 | 3 | 0.1875 |

Nhánh thu nhập yếu nhất nên bị cắt đầu tiên, khi α đạt 1/6. Cây còn là stump với `C = 0.1667`, và `α_eff` của gốc **tính lại** thành `(0.375 − 0.1667)/1 = 0.2083`, tức đúng 5/24 (không còn là 0.1875). Vậy:

- `α < 1/6` (≈ 0.1667): giữ cả cây, 3 lá;
- `1/6 ≤ α < 5/24` (≈ 0.2083): còn 2 lá;
- `α ≥ 5/24`: còn 1 lá.

</details>

Chọn `ccp_alpha` bằng validation hoặc cross-validation (mục 12), không chọn bằng tập test.

### 7.4. Cây không ổn định (variance cao)

Cây chọn câu hỏi bằng cách so các con số IG; chênh lệch nhỏ cũng đủ đổi người thắng, và câu hỏi ở gốc đổi thì mọi thứ bên dưới đổi theo. Trên ví dụ 8 khách:

- Bỏ khách số 2 → gốc vẫn là tuổi ≤ 31.5, nhưng cây chỉ còn đúng một câu hỏi, thu nhập biến mất khỏi mô hình.
- Bỏ khách số 3 → ngưỡng gốc nhảy từ 31.5 sang 23.5.

Tức là **variance cao** (phương sai cao): đổi vài mẫu train thì mô hình đổi hẳn. Module 06 giảm điều này bằng cách lấy trung bình nhiều cây.

## 8. Cây hồi quy và trọng số mẫu (chuẩn bị cho module 06)

Bài tập module này không dùng mục 8, nhưng module 06 xây trên cả hai khái niệm.

### 8.1. Cây hồi quy

**Hồi quy** là đoán một con số thay vì một lớp. Cấu trúc cây giữ nguyên, chỉ đổi hai thứ:

- Impurity là **MSE quanh trung bình** của node: `I(y) = (1/n)·Σ (y_i − ȳ)²`, với `ȳ` là trung bình các y trong node (đây chính là phương sai tính với mẫu số n (`ddof=0`), không phải n − 1).
- Giá trị của lá là **trung bình** `ȳ` của lá.

Vì sao là trung bình: lá đoán một hằng số c, tổng bình phương sai số là `Σ(y_i − c)²`. Đạo hàm theo c là `−2Σ(y_i − c)`, cho bằng 0 được `c = (1/n)Σy_i = ȳ`.

> **Nhắc lại — trung bình, phương sai** (chi tiết: module 00, mục 5). `ȳ = (1/n)Σy_i`; phương sai đo các y_i tản quanh ȳ bao nhiêu.

**Ví dụ.** `x = [1, 2, 3, 4]`, `y = [2, 3, 10, 11]`. Gốc có `ȳ = 6.5`, MSE = 16.25. Ngưỡng 2.5 chia thành `[2, 3]` và `[10, 11]`, mỗi bên MSE 0.25, nên IG = 16.25 − 0.25 = 16; hai ngưỡng còn lại (1.5 và 3.5) chỉ được 6.75. Với `max_depth=1`, cây đoán 2.5 khi `x ≤ 2.5` và 10.5 khi `x > 2.5`. Hỏi tại `x = 100`, nó vẫn đoán 10.5: cây hồi quy **không ngoại suy** được (không đoán ra giá trị ngoài khoảng đã thấy), dù xu hướng dữ liệu đang tăng.

### 8.2. Trọng số mẫu (sample_weight) và stump

Muốn một số mẫu "nặng ký" hơn, gán cho mẫu i một **trọng số** `w_i ≥ 0` và thay việc **đếm** bằng **cộng trọng số**:

```
W   = Σ w_i  trên các mẫu trong node (W > 0)
p_k = (Σ w_i trên các mẫu lớp k trong node) / W
IG  = I(cha) − (W_L/W)·I(trái) − (W_R/W)·I(phải)
```

`W_L`, `W_R` là tổng trọng số của con trái, con phải. Lá dự đoán lớp có **tổng trọng số** lớn nhất. Mọi `w_i` bằng nhau thì trở về công thức cũ. Trọng số nguyên bằng 2 có tác dụng lên impurity giống như chép mẫu đó hai lần (nhưng `min_samples_split` của scikit-learn vẫn đếm số hàng, không đếm trọng số).

**Ví dụ.** `x = [1, 2, 3, 4]`, `y = [0, 0, 1, 1]`. Không trọng số: p = (0.5, 0.5), Gini 0.5. Với `w = [0.1, 0.1, 0.1, 0.7]`: p_0 = 0.2, p_1 = 0.8, Gini = `1 − 0.04 − 0.64 = 0.32`. Trọng số cũng đổi dự đoán: nếu cây chỉ có một lá, không trọng số thì hai lớp hoà (đoán 0), còn với `w` thì lớp 1 nặng hơn nên lá đoán 1.

Module 06 (AdaBoost) dùng **stump** (`max_depth=1`) của scikit-learn và truyền `sample_weight` vào `fit`: sau mỗi vòng, mẫu bị đoán sai được tăng trọng số để cây sau chú ý tới chúng. `DecisionTreeClassifier` trong bài tập module này **không** nhận `sample_weight`.

## 9. Feature importance

Cây cho biết đặc trưng nào được dùng nhiều. **Feature importance** (độ quan trọng đặc trưng) của đặc trưng j = tổng độ giảm impurity (có trọng số số mẫu) mà đặc trưng đó mang lại:

```
importance_j = Σ trên các node trong v chia theo j:  (n_v / n_train) · IG_v
```

rồi thường chia cho tổng để các importance cộng lại bằng 1 (scikit-learn làm vậy).

**Trên ví dụ:** tuổi chia ở gốc: `(8/8)·0.2083 = 0.2083`. Thu nhập chia ở node 3 mẫu: `(3/8)·0.4444 = 0.1667`. Tổng 0.375, đúng bằng Gini của gốc (vì mọi lá đều thuần). Sau chuẩn hoá: tuổi 0.556, thu nhập 0.444.

Hai cảnh báo:

- Con số này đo cây đã **dùng** đặc trưng thế nào trên tập train, không chứng minh đặc trưng thật sự liên quan, càng không chứng minh quan hệ nhân quả.
- Nó **thiên vị đặc trưng có nhiều giá trị khác nhau** (số thực liên tục, mã khách hàng): càng nhiều ngưỡng để thử, càng dễ tình cờ gặp ngưỡng "đẹp" trên nhiễu.

Cách kiểm khác là **permutation importance**: trên dữ liệu không dùng để train, xáo ngẫu nhiên giá trị của **một** cột rồi xem accuracy giảm bao nhiêu; cột vô dụng thì xáo cũng chẳng sao (`sklearn.inspection.permutation_importance`).

## 10. Ưu, nhược, khi nào dùng

**Ưu:**

- Dễ diễn giải (vẽ được, đọc được thành luật if/else); dự đoán rất nhanh; có feature importance.
- Không cần chuẩn hoá đặc trưng (phép chia chỉ so thứ tự, xem câu hỏi ôn tập 1).
- Xử lý được đặc trưng hỗn hợp nhiều thang đo. Về lý thuyết CART chia được cả cột phân loại, nhưng cây của scikit-learn chỉ nhận số: cột chữ phải mã hoá trước (module 00b).
- Nắm bắt quan hệ phi tuyến và **tương tác** (ảnh hưởng của thu nhập tuỳ thuộc tuổi).

**Nhược:**

- Variance rất cao (đổi vài mẫu → cây khác hẳn); chọn tham lam nên không đảm bảo cây tốt nhất.
- Ranh giới bậc thang: ranh giới chéo như `x_0 = x_1` phải xấp xỉ bằng nhiều đoạn ngang dọc.
- Không ngoại suy được.

Giải pháp cho variance: **ensemble** (ghép nhiều mô hình, module 06). Ghép nhiều cây cũng làm ranh giới mịn hơn nhưng vẫn **không** giúp cây ngoại suy.

**Nên dùng khi:** cần giải thích được từng quyết định; muốn xem nhanh đặc trưng nào đáng chú ý; làm mô hình gốc cho ensemble. **Không nên dùng khi:** cần độ chính xác cao nhất chỉ với một cây; quan hệ gần tuyến tính; cần ngoại suy.

## 11. Lỗi hay gặp

| Lỗi | Vì sao sai | Cách tránh |
|---|---|---|
| `fit` không `return self` | gọi nối chuỗi nhận `None` | cuối `fit` trả về chính đối tượng |
| IG không nhân `n_L/n`, `n_R/n` | ưu ái phép chia tách vài mẫu lẻ | mục 3.1 |
| Dùng `<` thay `≤` ở một chỗ | mẫu bằng ngưỡng đi hai đường khác nhau | trái luôn là `≤` |
| Dừng khi số mẫu `<= min_samples_split` | lệch một mẫu so với đề | dừng khi `<` |
| Quên truyền `criterion` | chọn "entropy" nhưng cây vẫn dùng Gini | kiểm đường đi của tham số |
| Lá trả vị trí thay vì nhãn | sai khi nhãn không liên tiếp từ 0 | mục 5.3 |
| Chọn `max_depth` theo train hoặc test | train luôn thích cây sâu; chọn theo test làm số test hết trung thực | validation hoặc cross-validation |

## 12. scikit-learn

Cây không cần chuẩn hoá, nên không cần `Pipeline` ở ví dụ này. Đoạn dưới chạy được nguyên văn: chọn siêu tham số bằng **cross-validation** trên train (chia train thành 5 phần, lần lượt huấn luyện trên 4 phần, đo trên phần còn lại rồi lấy trung bình; chi tiết ở module 03), tập test chỉ chạm một lần ở cuối.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

data = load_breast_cancer()
X, y, names = data.data, data.target, list(data.feature_names)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

# 1) pre-pruning: chọn bằng cross-validation trên train
grid = {"max_depth": [2, 3, 4, 5, None], "min_samples_leaf": [1, 5, 10]}
search = GridSearchCV(DecisionTreeClassifier(random_state=0), grid, cv=5).fit(X_train, y_train)

# 2) post-pruning: các mức ccp_alpha đáng thử lấy từ đường cắt tỉa của cây đầy đủ
path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X_train, y_train)
alphas = np.unique(np.clip(path.ccp_alphas[:-1], 0, None))   # bỏ mức cắt hết; chặn số âm do làm tròn
search_ccp = GridSearchCV(DecisionTreeClassifier(random_state=0), {"ccp_alpha": alphas}, cv=5).fit(X_train, y_train)

best = max((search, search_ccp), key=lambda s: s.best_score_)   # chọn bằng điểm cross-validation
tree = best.best_estimator_
print("tham số:", best.best_params_, "| CV:", round(best.best_score_, 3))
print("depth:", tree.get_depth(), "| số lá:", tree.get_n_leaves())

print(export_text(tree, feature_names=names))
# vẽ cây: import matplotlib.pyplot as plt; plot_tree(tree, feature_names=names, filled=True); plt.show()
top = np.argsort(tree.feature_importances_)[::-1][:3]
print("importance:", [(names[j], round(float(tree.feature_importances_[j]), 3)) for j in top])

print("test (đo một lần):", round(tree.score(X_test, y_test), 3))
```

`predict_proba(X)` của cây sklearn trả về **tỉ lệ lớp** trong lá mà mẫu rơi vào (module 06 dùng nó). `get_depth()` tương ứng `depth()` của bài tập.

Hai điểm sklearn **khác** bài tập:

- sklearn vẫn chia khi gain bằng 0 (trừ khi đặt `min_impurity_decrease > 0`), nên giải được XOR; bài tập dừng.
- Khi hai phép chia hoà nhau, sklearn chọn tuỳ theo `random_state`, có thể khác quy ước "gặp trước".

---

## Câu hỏi ôn tập

1. Vì sao cây quyết định không cần chuẩn hoá đặc trưng?
2. Cây có train accuracy 100%, test 75%. Nên chỉnh siêu tham số nào?
3. Vì sao cây hồi quy không ngoại suy được ngoài miền giá trị y của train?
4. So sánh Gini và Entropy.

<details><summary>Đáp án</summary>

1. Phép chia chỉ so sánh `x_j ≤ t` — bất biến với mọi biến đổi đơn điệu của từng đặc trưng.
2. Giảm max_depth, tăng min_samples_leaf / min_samples_split, dùng ccp_alpha, hoặc chuyển sang Random Forest.
3. Mỗi lá dự đoán mean của các y train trong lá → đầu ra luôn nằm trong [min y_train, max y_train].
4. Gần như cho cùng cây trong đa số trường hợp. Gini nhanh hơn (không tính log); Entropy hơi ưu tiên các phép chia cân bằng hơn.
</details>

<details><summary>Chú thích cho đáp án 1, 2, 4</summary>

- Câu 1: "đơn điệu" ở đây là tăng chặt (hoặc giảm chặt, khi đó trái và phải đổi chỗ); các cách chia tập **train** giữ nguyên. Chuẩn hoá `(x − mean)/std` giữ nguyên cả dự đoán trên mẫu mới. Phép phi tuyến như log thì có thể không: ngưỡng giữa 1 và 100 là 50.5, còn sau khi lấy log nó ứng với x = 10, nên mẫu mới x = 30 đổi bên.
- Câu 2: bài tập chỉ có `max_depth` và `min_samples_split`; thử giá trị bằng validation, không bằng tập test.
- Câu 4: đó là xu hướng thường thấy, không phải định lý.
</details>

## Bài tính tay

10 mẫu: 6 lớp A, 4 lớp B. Một phép chia cho: trái 5 mẫu (5 A, 0 B), phải 5 mẫu (1 A, 4 B).

**B1.** Tính Gini của cha, trái, phải và information gain.

**B2.** Tính entropy của cha và information gain theo entropy.

<details><summary>Đáp án</summary>

**B1.** Gini cha = 1 − (0.36 + 0.16) = 0.48. Trái = 0. Phải = 1 − (0.04 + 0.64) = 0.32. IG = 0.48 − 0.5·0 − 0.5·0.32 = 0.32.

**B2.** H cha = −0.6 log₂0.6 − 0.4 log₂0.4 = 0.971. H trái = 0. H phải = −0.2 log₂0.2 − 0.8 log₂0.8 = 0.722. IG = 0.971 − 0.5·0.722 = 0.610.
</details>

Hai bài sau dùng chung dữ liệu một đặc trưng: `x = [1, 2, 4, 7, 8]`, `y = [0, 0, 1, 1, 0]`.

**B3.** Liệt kê các ngưỡng ứng viên ở gốc, tính IG (Gini) của từng ngưỡng và chọn phép chia tốt nhất.

**B4.** Dựng cây với `max_depth=2`. Cây dự đoán gì cho x = 3, x = 3.1 và x = 100? Nếu thay bằng `min_samples_split=4` (không giới hạn độ sâu), cây khác đi thế nào?

<details><summary>Đáp án B3–B4</summary>

**B3.** Gốc `[3, 2]`, Gini 0.48. Bốn ngưỡng 1.5, 3, 5.5, 7.5 cho IG lần lượt 0.08, 0.2133, 0.0133, 0.08. Chọn t = 3: trái `[2, 0]`, phải `[1, 2]`, IG = 0.48 − (3/5)·(4/9) = 0.2133.

**B4.** Con trái (x = 1, 2) thuần → lá 0. Con phải (x = 4, 7, 8; y = 1, 1, 0) có ngưỡng 5.5 (IG 0.1111) và 7.5 (IG 0.4444), chọn 7.5, hai con đều thuần. Cây: `x ≤ 3` → 0; ngược lại `x ≤ 7.5` → 1, còn lại → 0; depth = 2. Dự đoán: x = 3 → 0 (bằng ngưỡng đi trái), x = 3.1 → 1, x = 100 → 0. Với `min_samples_split=4`, con phải chỉ có 3 mẫu < 4 nên thành lá đa số 1: cây depth 1, và x = 100 đoán 1.
</details>

## Bài tập lập trình (`exercises.py`)

| Bài | Hàm/Lớp | Ý chính | Đọc mục |
|---|---|---|---|
| 1 | `gini(y)`, `entropy(y)` | tỉ lệ lớp; y rỗng trả 0; entropy bỏ qua `p_k = 0` | 2.1, 2.2, 2.3, 2.5 |
| 2 | `information_gain(y, y_left, y_right, criterion)` | giảm impurity có trọng số; `criterion` là `"gini"` hoặc `"entropy"` | 3.1, 3.2, 3.3 |
| 3 | `best_split(X, y, criterion)` → (feature, threshold, gain) | trung điểm giữa các giá trị duy nhất; không có thì `(None, None, 0.0)` | 4.1, 4.2, 4.3 |
| 4 | `DecisionTreeClassifier` (max_depth, min_samples_split, criterion): `fit` | đệ quy, bốn điều kiện dừng, lá đa số, `return self` | 5.1, 5.2, 5.3, 5.4, 5.6 |
| 4 | `predict` | đi từ gốc tới lá, bằng ngưỡng thì sang trái | 6 |
| 4 | `depth()` | số câu hỏi trên đường dài nhất; một lá → 0 | 1.1, 5.6 |

Chấm bài: `python run.py 05`. Làm theo thứ tự 1 → 2 → 3 → 4 vì bài sau dùng lại bài trước.
