# Lộ trình luyện thuật toán Machine Learning

Bộ tài liệu tự học: danh mục thuật toán ML, lộ trình luyện tập theo tuần, kiến thức lý thuyết cho từng thuật toán, và bài tập lập trình (tự cài đặt bằng NumPy) kèm bài giải và bộ test tự chấm.

## Cách dùng

```bash
cd ~/Documents/Study/ML
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run.py                    # chấm toàn bộ bài làm của bạn (exercises.py)
python run.py 03                 # chỉ chấm module 03_knn
python run.py 03 --solution      # chạy test trên bài giải mẫu (solutions.py)
```

Mỗi module có 4 file:

| File | Nội dung |
|---|---|
| `theory.md` | Kiến thức: trực giác, công thức, thuật toán từng bước, siêu tham số, ưu/nhược, lỗi hay gặp, câu hỏi ôn tập + bài tính tay (có đáp án ẩn) |
| `exercises.py` | Khung bài tập — các hàm/lớp còn `raise NotImplementedError`, bạn điền code |
| `solutions.py` | Bài giải mẫu đầy đủ, có chú thích |
| `test.py` | Test tự chấm; `run.py` hiển thị PASS / FAIL / TODO cho từng bài |

Quy trình mỗi module: đọc `theory.md` → làm câu hỏi ôn tập trên giấy → code `exercises.py` → `python run.py <số>` đến khi PASS hết → so với `solutions.py` → dùng thử bản scikit-learn tương ứng (cuối mỗi `theory.md`).

Nguyên tắc: chỉ mở `solutions.py` sau khi đã thử ít nhất 30 phút hoặc test đã PASS.

---

## 1. Danh mục thuật toán Machine Learning

Ký hiệu: ★ = có module bài tập trong bộ này, ○ = có trong danh mục, đọc thêm ở phần "Học tiếp".

### 1.1. Học có giám sát — Hồi quy (dự đoán số)

| Thuật toán | Ý tưởng | Module |
|---|---|---|
| Linear Regression (OLS) | Đường/siêu phẳng tối thiểu tổng bình phương sai số | ★ 01 |
| Polynomial Regression | Linear regression trên đặc trưng đa thức | ★ 01 |
| Ridge (L2) | Phạt tổng bình phương trọng số, chống overfit | ★ 01 |
| Lasso (L1) | Phạt trị tuyệt đối, đẩy trọng số về 0 (chọn đặc trưng) | ★ 01 (lý thuyết) |
| Elastic Net | Kết hợp L1 + L2 | ○ |
| KNN Regressor | Trung bình nhãn của k láng giềng | ★ 03 |
| Decision Tree / Random Forest / Gradient Boosting Regressor | Cây chia không gian đặc trưng | ★ 05, 06 |
| Support Vector Regression (SVR) | Biên ε-insensitive | ○ |
| Gaussian Process Regression | Phân phối trên hàm số, cho kèm độ bất định | ○ |

### 1.2. Học có giám sát — Phân loại (dự đoán nhãn)

| Thuật toán | Ý tưởng | Module |
|---|---|---|
| Logistic Regression | Tuyến tính + sigmoid → xác suất | ★ 02 |
| Softmax Regression | Logistic mở rộng cho nhiều lớp | ★ 02 (lý thuyết), 10 |
| K-Nearest Neighbors | Bỏ phiếu theo láng giềng gần nhất | ★ 03 |
| Naive Bayes (Gaussian, Multinomial, Bernoulli) | Định lý Bayes + giả định độc lập | ★ 04 |
| Decision Tree (ID3, C4.5, CART) | Chia dữ liệu theo câu hỏi if/else | ★ 05 |
| Support Vector Machine | Siêu phẳng có lề lớn nhất, kernel trick | ★ 07 |
| Linear / Quadratic Discriminant Analysis | Mô hình Gaussian theo lớp | ○ |
| Perceptron | Tổ tiên của mạng nơ-ron | ★ 07 (lý thuyết) |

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
| Optimizers: SGD, Momentum, Adam | Cách cập nhật trọng số | ★ 00, 10 |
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

---

## 2. Lộ trình luyện tập (12 tuần, ~8–10 giờ/tuần)

| Tuần | Module | Mục tiêu đầu ra | Checklist |
|---|---|---|---|
| 1 | `00_foundations` | Thành thạo NumPy vectorize, đạo hàm, gradient descent, xác suất cơ bản | [ ] |
| 2 | `01_linear_regression` | Cài OLS + GD + Ridge, hiểu bias–variance, overfit với đa thức | [ ] |
| 3 | `02_logistic_regression` | Cài logistic, cross-entropy, confusion matrix, precision/recall/F1, ROC-AUC | [ ] |
| 4 | `03_knn` | Vectorize khoảng cách, k-fold cross-validation, chuẩn hoá đặc trưng | [ ] |
| 5 | `04_naive_bayes` | Gaussian + Multinomial NB, Laplace smoothing, log-probability | [ ] |
| 6 | `05_decision_tree` | Gini/entropy, information gain, cây đệ quy, cắt tỉa bằng max_depth | [ ] |
| 7 | `06_ensembles` | Random Forest, AdaBoost, Gradient Boosting từ đầu | [ ] |
| 8 | `07_svm` | Hinge loss, SVM tuyến tính bằng sub-gradient, kernel RBF | [ ] |
| 9 | `08_clustering` | K-Means++, DBSCAN, GMM bằng EM | [ ] |
| 10 | `09_pca` | PCA qua SVD, explained variance, tái tạo dữ liệu | [ ] |
| 11 | `10_neural_network` | MLP + backprop từ đầu, gradient checking | [ ] |
| 12 | `11_projects` | Một dự án hoàn chỉnh từ dữ liệu thô đến báo cáo | [ ] |

Gợi ý nhịp mỗi tuần:

1. Ngày 1–2: đọc `theory.md`, tự viết lại công thức chính ra giấy, làm phần câu hỏi ôn tập.
2. Ngày 3–4: làm `exercises.py` đến khi `run.py` PASS hết.
3. Ngày 5: so với `solutions.py`, chạy bản scikit-learn trên một bộ dữ liệu thật, so độ chính xác và tốc độ.
4. Ngày 6: viết ghi chú ngắn "thuật toán này dùng khi nào, không dùng khi nào" — đây là câu hỏi phỏng vấn kinh điển.

### Sau 12 tuần — học tiếp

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
