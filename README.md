# Lộ trình luyện thuật toán Machine Learning

Bộ tài liệu tự học: danh mục thuật toán ML, lộ trình luyện tập theo tuần, kiến thức lý thuyết cho từng thuật toán, và bài tập lập trình (chủ yếu tự cài đặt bằng NumPy; `000_basics`, `00_foundations`, `00b_data_handling`, `01_linear_regression` và `02_logistic_regression` có thêm bản R) kèm bài giải và bộ test tự chấm.

## Yêu cầu trước

**Chưa biết lập trình?** Bắt đầu ở module nhập môn [`000_basics`](000_basics/theory.md): dạy Python và R song song từ số 0, kèm bài tập tự chấm.

Từ `00_foundations` trở đi, bạn cần ở mức phổ thông (không cần sâu):

- **Python cơ bản**: biến, vòng lặp, hàm, lớp, list/dict, đọc được thông báo lỗi (traceback); biết tạo mảng NumPy, indexing, phép toán theo phần tử.
- **Đại số tuyến tính**: vector, ma trận, nhân ma trận, chuyển vị, nghịch đảo.
- **Giải tích**: đạo hàm, đạo hàm riêng, quy tắc chuỗi.
- **Xác suất – thống kê**: xác suất có điều kiện, kỳ vọng, phương sai, phân phối chuẩn.

Chưa chắc? Dành tuần 0 (tuỳ chọn, xem lộ trình) để học bù:

| Nội dung | Tài liệu |
|---|---|
| Lập trình từ số 0 | [`000_basics`](000_basics/theory.md) |
| Đại số tuyến tính | [3Blue1Brown — Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) |
| Giải tích | [3Blue1Brown — Essence of Calculus](https://www.3blue1brown.com/topics/calculus) |
| Xác suất & thống kê | [Khan Academy — Statistics and probability](https://www.khanacademy.org/math/statistics-probability) |
| Python / NumPy | [NumPy quickstart](https://numpy.org/doc/stable/user/quickstart.html) |

## Cách dùng

Cần Python 3 (kiểm bằng `python3 --version`). Các lệnh dưới dành cho Python; lệnh cho R ở mục [Học song song Python và R](#học-song-song-python-và-r).

```bash
cd ~/Documents/Study/ML
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt             # đủ cho module 000–10 (kèm pandas, matplotlib, jupyterlab)
pip install -r requirements-projects.txt    # thêm khi làm dự án ở 11_projects (imbalanced-learn, xgboost, lightgbm, shap, optuna, openpyxl, Pillow)

python run.py                    # chấm toàn bộ bài làm của bạn (exercises.py)
python run.py 000                # chỉ chấm module nhập môn 000_basics
python run.py 03                 # chỉ chấm module 03_knn
python run.py 00                 # chỉ chấm module 00_foundations
python run.py 00b                # chỉ chấm module 00b_data_handling (không dính 00_foundations)
python run.py 03 --solution      # chạy test trên bài giải mẫu (solutions.py)
```

Các module `000_basics`, `00_foundations`, `00b_data_handling`, `01_…` đến `10_…` đều có đủ 4 file dưới đây. `11_projects` chỉ có `README.md` (hướng dẫn dự án, không có test tự chấm).

| File | Nội dung |
|---|---|
| `theory.md` | Kiến thức: trực giác, công thức, thuật toán từng bước, siêu tham số, ưu/nhược, lỗi hay gặp, câu hỏi ôn tập + bài tính tay (có đáp án ẩn) |
| `exercises.py` | Khung bài tập — các hàm/lớp còn `raise NotImplementedError`, bạn điền code |
| `solutions.py` | Bài giải mẫu đầy đủ, có chú thích |
| `test.py` | Test tự chấm; `run.py` hiển thị PASS / FAIL / TODO cho từng bài |

`000_basics` là module nhập môn nên `theory.md` của nó dạy khái niệm lập trình (Python và R đặt cạnh nhau). `000_basics`, `00_foundations`, `00b_data_handling`, `01_linear_regression` và `02_logistic_regression` có thêm các file cho R (`03_…` đến `10_…` chưa có):

| File | Nội dung |
|---|---|
| `theory_r.md` | Có ở `00_foundations`, `00b_data_handling`, `01_linear_regression`, `02_logistic_regression`: phần R, cùng số mục với `theory.md` để mở hai file cạnh nhau |
| `exercises.R` | Khung bài tập R — thay từng dòng `stop(errorCondition("TODO", ...))` bằng code của bạn |
| `solutions.R` | Bài giải mẫu R |
| `test.R` | Test tự chấm; `run.R` hiển thị PASS / FAIL / TODO cho từng bài |

Thư mục [`data/`](data/README.md) chứa dữ liệu cho bản R: các bộ dữ liệu của scikit-learn xuất sẵn ra CSV và giá trị tham chiếu trong `data/ref/`. Test R tự đọc, bạn không cần làm gì thêm; bài tập Python không dùng thư mục này.

Quy trình mỗi module: đọc `theory.md` → làm câu hỏi ôn tập trên giấy → code `exercises.py` → `python run.py <số>` đến khi PASS hết → so với `solutions.py` → từ `00b_data_handling` trở đi, dùng thử bản scikit-learn tương ứng (cuối mỗi `theory.md`).

Nguyên tắc: chỉ mở `solutions.py` (hay `solutions.R`) sau khi đã thử ít nhất 30 phút hoặc test đã PASS.

## Học song song Python và R

Ở những module đã có bản R, bộ bài tập R trùng với bộ bài Python (cùng tên hàm, cùng số thứ tự) và có bài giải, test riêng. Vài quy ước khác nhau theo ngôn ngữ (ví dụ R đếm từ 1); chú thích đề trong `exercises.R` ghi rõ.

| Module | Bản R |
|---|---|
| `000_basics` | Có (Python và R chung một file `theory.md`) |
| `00_foundations` | Có (`theory_r.md`, `exercises.R`, `solutions.R`, `test.R`) |
| `00b_data_handling` | Có (`theory_r.md`, `exercises.R`, `solutions.R`, `test.R`) |
| `01_linear_regression` | Có (`theory_r.md`, `exercises.R`, `solutions.R`, `test.R`) |
| `02_logistic_regression` | Có (`theory_r.md`, `exercises.R`, `solutions.R`, `test.R`) |
| `03_…` đến `10_…` | Chưa có, hiện chỉ học bằng Python |

**Cài R** (một lần). Trên macOS có Homebrew (máy khác: tải bộ cài ở [CRAN](https://cran.r-project.org)):

```bash
brew install --cask r-app    # cài R
Rscript --version            # kiểm: in ra số phiên bản là được
```

Bản R chỉ dùng base R, không cần cài thêm gói.

**Chấm bài** (đứng ở thư mục gốc của repo; cách dùng giống `run.py`):

```bash
Rscript run.R                 # chấm mọi module có bản R (exercises.R)
Rscript run.R 000             # chỉ module nhập môn 000_basics
Rscript run.R 00              # chỉ 00_foundations
Rscript run.R 00b             # chỉ 00b_data_handling (không dính 00_foundations)
Rscript run.R 01              # chỉ 01_linear_regression
Rscript run.R 02              # chỉ 02_logistic_regression
Rscript run.R 00 -v           # in thêm traceback khi FAIL
Rscript run.R 00 --solution   # chạy test trên bài giải mẫu (solutions.R)
```

**Thứ tự đọc**:

1. [`000_basics/theory.md`](000_basics/theory.md), rồi làm bài ở cả `exercises.py` và `exercises.R`.
2. Lần lượt bốn module dưới đây. Ở mỗi module, mở `theory.md` cạnh `theory_r.md`, đọc cùng số mục: khái niệm và toán ở file đầu, cách viết R ở file sau.
   - `00_foundations`: [`theory.md`](00_foundations/theory.md) và [`theory_r.md`](00_foundations/theory_r.md)
   - `00b_data_handling`: [`theory.md`](00b_data_handling/theory.md) và [`theory_r.md`](00b_data_handling/theory_r.md)
   - `01_linear_regression`: [`theory.md`](01_linear_regression/theory.md) và [`theory_r.md`](01_linear_regression/theory_r.md)
   - `02_logistic_regression`: [`theory.md`](02_logistic_regression/theory.md) và [`theory_r.md`](02_logistic_regression/theory_r.md)
3. Với mỗi bài tập: làm ở một ngôn ngữ đến khi PASS, rồi viết bản kia.

Từ `03_knn` đến `10_neural_network` chưa có bản R: học tiếp bằng Python.

**Thời gian**: học cả hai ngôn ngữ tốn thêm giờ mỗi tuần. Con số 8–10 giờ/tuần của lộ trình bên dưới không tính phần R; hãy dự trù thêm và giãn lịch nếu cần.

---

## 1. Danh mục thuật toán Machine Learning

Ký hiệu: ★ NN = có module NN trong bộ này (có bài code); "(lý thuyết)" hoặc "chỉ lý thuyết" = chỉ có trong `theory.md` của module đó, chưa có bài code; ○ = có trong danh mục, đọc thêm ở phần "Học tiếp".

### 1.1. Học có giám sát — Hồi quy (dự đoán số)

| Thuật toán | Ý tưởng | Module |
|---|---|---|
| Linear Regression (OLS) | Đường/siêu phẳng tối thiểu tổng bình phương sai số | ★ 01 |
| Polynomial Regression | Linear regression trên đặc trưng đa thức | ★ 01 |
| Ridge (L2) | Phạt tổng bình phương trọng số, chống overfit | ★ 01 |
| Lasso (L1) | Phạt trị tuyệt đối, đẩy trọng số về 0 (chọn đặc trưng) | ★ 01 (lý thuyết) |
| Elastic Net | Kết hợp L1 + L2 | ○ |
| KNN Regressor | Trung bình nhãn của k láng giềng | ★ 03 |
| Decision Tree / Random Forest / Gradient Boosting Regressor | Cây chia không gian đặc trưng | ★ 06 (Gradient Boosting); cây và Random Forest hồi quy: 05, 06 (chỉ lý thuyết) |
| Support Vector Regression (SVR) | Biên ε-insensitive | ○ |
| Gaussian Process Regression | Phân phối trên hàm số, cho kèm độ bất định | ○ |

### 1.2. Học có giám sát — Phân loại (dự đoán nhãn)

| Thuật toán | Ý tưởng | Module |
|---|---|---|
| Logistic Regression | Tuyến tính + sigmoid → xác suất | ★ 02 |
| Softmax Regression | Logistic mở rộng cho nhiều lớp | ★ 02 (lý thuyết), 10 |
| K-Nearest Neighbors | Bỏ phiếu theo láng giềng gần nhất | ★ 03 |
| Naive Bayes (Gaussian, Multinomial, Bernoulli) | Định lý Bayes + giả định độc lập | ★ 04 (Gaussian, Multinomial); Bernoulli: chỉ lý thuyết |
| Decision Tree (ID3, C4.5, CART) | Chia dữ liệu theo câu hỏi if/else | ★ 05 |
| Support Vector Machine | Siêu phẳng có lề lớn nhất, kernel trick | ★ 07 |
| Linear / Quadratic Discriminant Analysis | Mô hình Gaussian theo lớp | ○ |
| Perceptron | Tổ tiên của mạng nơ-ron | ★ 07 |

### 1.3. Ensemble (kết hợp nhiều mô hình)

| Thuật toán | Ý tưởng | Module |
|---|---|---|
| Bagging | Huấn luyện trên các mẫu bootstrap, lấy trung bình | ★ 06 |
| Random Forest | Bagging cây + chọn ngẫu nhiên đặc trưng | ★ 06 |
| AdaBoost | Tăng trọng số mẫu bị sai | ★ 06 |
| Gradient Boosting | Mỗi cây mới khớp phần dư (gradient âm) | ★ 06 |
| XGBoost / LightGBM / CatBoost | Gradient boosting tối ưu hoá công nghiệp | ○ |
| Stacking / Voting | Kết hợp dự đoán của các mô hình khác loại | ○ |

### 1.4. Học không giám sát — Phân cụm

| Thuật toán | Ý tưởng | Module |
|---|---|---|
| K-Means / K-Means++ | Gán điểm về tâm gần nhất, cập nhật tâm | ★ 08 |
| DBSCAN | Cụm = vùng mật độ cao, phát hiện nhiễu | ★ 08 |
| Gaussian Mixture Model (EM) | Hỗn hợp Gaussian, gán mềm | ★ 08 |
| Hierarchical (Agglomerative) | Gộp dần các cụm gần nhau, vẽ dendrogram | ○ |
| Mean Shift, Spectral Clustering, HDBSCAN | Biến thể dựa trên mật độ / đồ thị | ○ |

### 1.5. Giảm chiều & biểu diễn

| Thuật toán | Ý tưởng | Module |
|---|---|---|
| PCA | Chiếu lên hướng phương sai lớn nhất | ★ 09 |
| SVD / Truncated SVD | Phân rã ma trận, nền của PCA và gợi ý | ★ 09 |
| LDA (Linear Discriminant Analysis) | Chiếu tối đa phân tách giữa các lớp | ○ |
| t-SNE, UMAP | Trực quan hoá dữ liệu nhiều chiều | ○ |
| Autoencoder | Mạng nơ-ron nén rồi tái tạo | ○ |

### 1.6. Mạng nơ-ron & Deep Learning

| Thuật toán | Ý tưởng | Module |
|---|---|---|
| MLP + Backpropagation | Nhiều lớp tuyến tính + phi tuyến, học bằng đạo hàm chuỗi | ★ 10 |
| Optimizers: SGD, Momentum, Adam | Cách cập nhật trọng số | ★ 00 (gradient descent), 10 (mini-batch SGD, Momentum, Adam) |
| CNN | Tích chập cho ảnh | ○ |
| RNN / LSTM / GRU | Dữ liệu chuỗi | ○ |
| Transformer / Attention | Nền tảng của LLM hiện đại | ○ |
| GAN, VAE, Diffusion | Mô hình sinh | ○ |

### 1.7. Các nhánh khác

| Nhánh | Thuật toán tiêu biểu |
|---|---|
| Phát hiện bất thường | Isolation Forest, One-Class SVM, Local Outlier Factor |
| Hệ gợi ý | Collaborative Filtering, Matrix Factorization (SVD, ALS) |
| Chuỗi thời gian | ARIMA, Exponential Smoothing, Prophet, LSTM |
| Luật kết hợp | Apriori, FP-Growth |
| Học tăng cường | Q-Learning, SARSA, DQN, Policy Gradient, PPO |
| Bán giám sát | Label Propagation, Self-training |

### 1.8. Kỹ năng dữ liệu & đánh giá (không phải thuật toán, nhưng gặp ở mọi dự án)

| Kỹ năng | Ý tưởng | Module |
|---|---|---|
| pandas, EDA, `ColumnTransformer`, `Pipeline` | Từ bảng thô (cột chữ, ô trống) tới ma trận số mà không làm rò rỉ thông tin của tập test | ★ 00b |
| Chia train/test stratified | Chia dữ liệu nhưng giữ tỉ lệ lớp | ★ 00b |
| Chuẩn hoá, one-hot, chia train/test bằng NumPy | Nền tảng của tiền xử lý | ★ 00 |
| Validation curve | Vẽ lỗi train và validation theo độ phức tạp mô hình (bậc đa thức) để thấy bias–variance | ★ 01 |
| Confusion matrix, precision / recall / F1, ROC-AUC | Đánh giá bài toán phân loại | ★ 02 |
| PR-AUC, chọn ngưỡng theo chi phí | Dữ liệu lệch lớp: đánh giá bằng precision–recall, chọn ngưỡng theo chi phí của FN và FP | ★ 02 |
| K-fold cross-validation | Ước lượng hiệu năng ổn định, chọn siêu tham số | ★ 03 |
| Silhouette | Đánh giá phân cụm khi không có nhãn | ★ 08 |

---

## 2. Lộ trình luyện tập (16 tuần + tuần 0 tuỳ chọn, ~8–10 giờ/tuần)

| Tuần | Module | Mục tiêu đầu ra | Dự án / lab | Checklist |
|---|---|---|---|---|
| 0 (tuỳ chọn) | `000_basics` (nhập môn lập trình); ôn toán (3Blue1Brown, Khan Probability), Python/NumPy | Viết được hàm dùng dãy và bảng tra; đọc được ký hiệu vector, ma trận, đạo hàm; viết được hàm NumPy cơ bản | – | [ ] |
| 1 | `00_foundations` | Thành thạo NumPy vectorize, đạo hàm, gradient descent, xác suất cơ bản | – | [ ] |
| 2 | `00b_data_handling` | Đọc và khám phá bảng bằng pandas, dựng `ColumnTransformer` + `Pipeline`, chia stratified, tránh data leakage | – | [ ] |
| 3 | `01_linear_regression` (+ validation curve) | Cài OLS + GD + Ridge, hiểu bias–variance, overfit với đa thức, vẽ validation curve | P1 giá nhà, bản rút gọn | [ ] |
| 4 | `02_logistic_regression` (+ PR-AUC, ngưỡng chi phí) | Cài logistic, cross-entropy, confusion matrix, precision/recall/F1, ROC-AUC, PR-AUC, chọn ngưỡng theo chi phí | Lab breast_cancer | [ ] |
| 5 | `03_knn` + `04_naive_bayes` | KNN: vectorize khoảng cách, k-fold cross-validation, chuẩn hoá đặc trưng. Naive Bayes: Gaussian + Multinomial, Laplace smoothing, log-probability | – | [ ] |
| 6 | Dự án | Chạy trọn quy trình của `11_projects` trên dữ liệu văn bản | P3 lọc spam | [ ] |
| 7 | `05_decision_tree` | Gini/entropy, information gain, cây đệ quy, cắt tỉa bằng max_depth | – | [ ] |
| 8 | `06_ensembles` | Random Forest, AdaBoost, Gradient Boosting từ đầu | – | [ ] |
| 9 | Dự án | Feature engineering, so sánh nhiều mô hình bằng cùng một cross-validation | P2 Titanic | [ ] |
| 10 | `07_svm` | Hinge loss, Perceptron, SVM tuyến tính bằng sub-gradient, kernel RBF | Lab SVM RBF | [ ] |
| 11 | Ôn giữa kỳ: câu phỏng vấn 1–6, 8; làm lại bài sai | Tự trả lời không nhìn tài liệu (câu hỏi ở `11_projects/README.md`); chạy lại `run.py` và sửa các bài từng FAIL | – | [ ] |
| 12 | `08_clustering` phần 1 (K-Means++, silhouette, DBSCAN) | K-Means++, silhouette, DBSCAN; chọn K và eps | – | [ ] |
| 13 | `08_clustering` phần 2 (GMM-EM) | GMM bằng EM, gán mềm, so với K-Means | – | [ ] |
| 14 | `09_pca` | PCA qua SVD, explained variance, tái tạo dữ liệu | P5 phân khúc khách hàng (PCA để vẽ) | [ ] |
| 15 | `10_neural_network` (+ Momentum/Adam) | MLP + backprop từ đầu, gradient checking, Momentum và Adam | – | [ ] |
| 16 | Rẽ nhánh theo mục tiêu | Chọn một nhánh (15 tuần trước là phần lõi chung cho mọi mục tiêu) | **A phỏng vấn**: P4 digits + câu 7, 9, 10.<br>**B app AI**: port MLP sang PyTorch + 1 mô hình pretrained.<br>**C nghiên cứu**: ISLR/Bishop, tái hiện 1 kết quả | [ ] |

Ghi chú:

- Tuần 6 và 9 là tuần dự án, không học module mới. Chi tiết từng dự án và lịch đầy đủ nằm ở [`11_projects/README.md`](11_projects/README.md).
- Tuần 0 bỏ qua được nếu bạn đã quen NumPy và toán phổ thông (xem "Yêu cầu trước"). Học thêm R mà chưa biết R thì vẫn làm `000_basics`. Người chưa từng lập trình có thể cần hơn một tuần cho tuần 0.
- Tuần 16 chỉ cần làm một nhánh. Bạn chưa phải chọn ngay từ đầu: phần lõi (tuần 1–15) giống nhau cho cả ba.

Gợi ý nhịp mỗi tuần:

1. Ngày 1–2: đọc `theory.md`, tự viết lại công thức chính ra giấy, làm phần câu hỏi ôn tập.
2. Ngày 3–4: làm `exercises.py` đến khi `run.py` PASS hết.
3. Ngày 5: so với `solutions.py`; so bản tự cài với bản scikit-learn (độ chính xác, tốc độ).
4. Ngày 6 (từ tuần 3): **lab dữ liệu 1–2 giờ** — chạy bản scikit-learn tương ứng bằng `Pipeline` trên dữ liệu thật + vẽ ít nhất 1 biểu đồ (learning/validation curve, ROC/PR, ma trận nhầm lẫn, silhouette, …). Tuần nào cột "Dự án / lab" đã ghi sẵn thì làm đúng lab đó; tuần dự án thì dự án thay lab; các tuần còn lại tự chọn một bộ dữ liệu có sẵn trong scikit-learn (`load_wine`, `load_breast_cancer`, `load_digits`, …).
5. Ngày 7: viết ghi chú ngắn "thuật toán này dùng khi nào, không dùng khi nào" — đây là câu hỏi phỏng vấn kinh điển.

### Sau 16 tuần — học tiếp

- Dự án làm sau lộ trình (xem `11_projects/README.md`): P6 phát hiện gian lận thẻ, P7 nén ảnh, P8 gợi ý phim.
- Deep Learning: PyTorch, CNN (ảnh), RNN/Transformer (văn bản). Khoá gợi ý: fast.ai, CS231n, Andrej Karpathy "Neural Networks: Zero to Hero".
- Boosting thực chiến: XGBoost/LightGBM trên dữ liệu bảng, thi Kaggle.
- MLOps: lưu mô hình, theo dõi thí nghiệm (MLflow), triển khai API.
- Sách: *Hands-On Machine Learning* (Géron), *An Introduction to Statistical Learning* (miễn phí), *Pattern Recognition and Machine Learning* (Bishop) khi muốn đi sâu toán.

---

## 3. Bản đồ chọn thuật toán nhanh

```
Có nhãn?
├── Có → Nhãn là số?
│        ├── Có  → Hồi quy: Linear/Ridge → Random Forest → Gradient Boosting
│        └── Không → Phân loại: Logistic → Random Forest/GBM → SVM (dữ liệu nhỏ) → NN (ảnh, chữ)
└── Không → Mục tiêu?
         ├── Gom nhóm     → K-Means (cụm tròn) / DBSCAN (hình dạng bất kỳ, có nhiễu) / GMM (gán mềm)
         ├── Giảm chiều   → PCA (tuyến tính) / t-SNE, UMAP (trực quan hoá)
         └── Tìm bất thường → Isolation Forest / LOF
```

Quy tắc vàng: luôn bắt đầu bằng baseline đơn giản (dự đoán trung bình / lớp đa số → mô hình tuyến tính), rồi mới thử mô hình phức tạp.
