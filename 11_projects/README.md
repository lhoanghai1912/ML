# 11 — Dự án tổng hợp

Mục tiêu: áp dụng toàn bộ quy trình ML trên dữ liệu thật, dùng scikit-learn (đã hiểu bên trong nhờ các module trước). Mỗi dự án nên là một notebook hoặc thư mục riêng, kết thúc bằng một báo cáo ngắn.

Cài thư viện: `pip install -r requirements.txt` (đủ cho phần lớn dự án) và `pip install -r requirements-projects.txt` (imbalanced-learn, xgboost, lightgbm, shap, optuna — cần cho P6 và các bước SHAP/Optuna; openpyxl — P5 đọc Excel; Pillow — P7 `load_sample_image`). Không cần cài lẻ thêm gói nào.

## Quy trình chuẩn (áp dụng cho mọi dự án)

1. **Hiểu bài toán**: dự đoán cái gì, metric nghiệp vụ nào quan trọng, baseline là gì.
2. **Chia dữ liệu trước tiên**: tách test set và cất đi. Không nhìn test cho tới bước cuối. Nếu dữ liệu có thứ tự thời gian (P6, P8), chia theo thời gian: train là quá khứ, test là tương lai — không xáo trộn.
3. **EDA**: phân phối từng cột, giá trị thiếu, ngoại lai, tương quan, mất cân bằng lớp.
4. **Tiền xử lý trong `Pipeline` / `ColumnTransformer`**: impute, scale số, one-hot cột phân loại. Mọi bước học từ dữ liệu (kể cả resample như SMOTE) phải nằm trong pipeline để chỉ fit trên phần train của từng fold.
5. **Baseline**: `DummyClassifier` / `DummyRegressor`, rồi một mô hình tuyến tính.
6. **Thử 3–4 họ mô hình** bằng cross-validation (cùng fold).
7. **Tinh chỉnh** mô hình tốt nhất (`RandomizedSearchCV`, hoặc Optuna).
8. **Đánh giá test một lần duy nhất**, phân tích lỗi (nhóm nào sai nhiều, vì sao).
9. **Diễn giải**: feature importance, permutation importance, SHAP.
10. **Báo cáo**: bài toán → dữ liệu → phương pháp → kết quả → hạn chế → bước tiếp theo.

Snippet dưới đây là bài toán **phân loại nhị phân** (`StratifiedKFold` + `roc_auc`). `model`, `num_cols`, `cat_cols`, `X_train`, `y_train` là biến của bạn.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
pipe = Pipeline([("pre", pre), ("model", model)])
cv = StratifiedKFold(5, shuffle=True, random_state=0)
scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
```

Hai bài toán khác chỉ đổi phần `cv` và `scoring` (giữ nguyên `pre` và `pipe`):

```python
# Hồi quy (P1): KFold, không stratify. sklearn trả về điểm âm của RMSE → đổi dấu để đọc.
from sklearn.model_selection import KFold
cv = KFold(5, shuffle=True, random_state=0)
rmse = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")
print(rmse.mean(), rmse.std())

# Đa lớp (P4): StratifiedKFold + f1_macro (hoặc "accuracy" khi các lớp cân bằng).
# "roc_auc" chỉ dành cho nhị phân; đa lớp dùng "roc_auc_ovr".
cv = StratifiedKFold(5, shuffle=True, random_state=0)
scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
```

## Danh sách dự án (từ dễ đến khó)

| # | Dự án | Dữ liệu | Loại bài | Thuật toán luyện | Metric |
|---|---|---|---|---|---|
| P1 | Dự đoán giá nhà | `sklearn.datasets.fetch_california_housing` | Hồi quy | Linear/Ridge → RF → GBM | RMSE, R² |
| P2 | Sống sót Titanic | Kaggle "Titanic" hoặc `fetch_openml("titanic", version=1)` | Phân loại nhị phân | Logistic, Tree, RF, feature engineering | Accuracy, ROC-AUC |
| P3 | Lọc thư rác | UCI "SMS Spam Collection" | Phân loại văn bản | CountVectorizer/TF-IDF + Naive Bayes vs Logistic vs LinearSVC | F1, PR-AUC |
| P4 | Nhận dạng chữ số | `load_digits` / MNIST (`fetch_openml("mnist_784")`) | Đa lớp | KNN, SVM RBF, MLP tự viết (module 10), PCA trước KNN | Accuracy, confusion matrix |
| P5 | Phân khúc khách hàng | UCI "Online Retail" (RFM) hoặc Kaggle "Mall Customers" | Phân cụm | K-Means, GMM, DBSCAN, PCA để vẽ | Silhouette + diễn giải nghiệp vụ |
| P6 | Phát hiện gian lận thẻ | Kaggle "Credit Card Fraud Detection" hoặc `fetch_openml(data_id=1597)` | Mất cân bằng nặng (0.17%) | Logistic + class_weight, RF, XGBoost/LightGBM, SMOTE trong pipeline, chọn ngưỡng | PR-AUC, recall @ precision cố định |
| P7 | Nén ảnh màu | Ảnh bất kỳ (ví dụ `load_sample_image("china.jpg")`) | Không giám sát / nén | K-Means lượng tử hoá màu, SVD nén ảnh xám | Tỉ lệ nén vs lỗi tái tạo |
| P8 | Hệ gợi ý phim | MovieLens 100K | Gợi ý | User/item-based KNN, Matrix Factorization (SVD/ALS) | RMSE, Precision@K |

## Lịch dự án (khớp lộ trình 16 tuần ở `README.md`)

| Dự án | Tuần | Làm sau khi học | Ghi chú |
|---|---|---|---|
| P1 giá nhà | 3 | 00b, 01 | Bản rút gọn: baseline + Linear + Ridge (chọn alpha bằng CV) + Ridge trên đặc trưng đa thức, kèm 1 validation curve. Chưa cần RF/GBM (học ở tuần 7–8) và bỏ bước 7, 9 của quy trình; quay lại bổ sung sau tuần 8 nếu muốn. Dùng `cross_val_score` như hộp đen (chỉ cần biết nó chia K phần, huấn luyện K lần); tự cài k-fold ở module 03 (tuần 5) |
| P3 lọc spam | 6 | 02, 03, 04 | `LinearSVC` dùng như hộp đen; hiểu bên trong ở tuần 10 |
| P2 Titanic | 9 | 05, 06 | Feature engineering là trọng tâm |
| P5 phân khúc khách hàng | 14 | 08, 09 | PCA chỉ để vẽ |
| P4 chữ số | 16, nhánh A (phỏng vấn) | 03, 07, 09, 10 | Dùng MLP tự viết ở module 10 và PCA |
| P6 gian lận thẻ | Sau lộ trình | 02, 06 | Cần `requirements-projects.txt` (imbalanced-learn, xgboost/lightgbm) |
| P7 nén ảnh | Sau lộ trình | 08, 09 | Dùng `KMeans` tự viết ở module 08 và SVD ở module 09 |
| P8 gợi ý phim | Sau lộ trình | 03, 09 | Tự cài Matrix Factorization bằng SGD |

## Nguồn dữ liệu

Kiểm ngày 2026-11-30 (môi trường soạn tài liệu truy cập được UCI, GroupLens, Kaggle, nhưng **không** truy cập được OpenML). Nguồn OpenML ghi "chưa kiểm".

| # | Cách lấy dữ liệu | Tài khoản Kaggle | Ghi chú |
|---|---|---|---|
| P1 | `fetch_california_housing(as_frame=True)` — tự tải và cache lần đầu | Không | Đã kiểm: 20 640 mẫu, 8 đặc trưng, nhãn `MedHouseVal` |
| P2 | (a) Kaggle: <https://www.kaggle.com/c/titanic> (`train.csv`)<br>(b) `fetch_openml("titanic", version=1, as_frame=True)` (id 40945) | (a) Có<br>(b) Không | Trang Kaggle còn sống; OpenML chưa kiểm. Bản OpenML có tên cột viết thường (`pclass`, `survived`, `sex`, `age`, …), bản Kaggle viết hoa đầu (`Pclass`, `Survived`, …). Bản OpenML có thêm `boat`, `body` (ghi sau tai nạn → leakage, phải bỏ). Nhãn OpenML là chuỗi `"0"`/`"1"`, dùng `.astype(int)` |
| P3 | <https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip> | Không | Đã kiểm: tải được; zip chứa `SMSSpamCollection` (5 574 tin, 747 spam), mỗi dòng `nhãn<TAB>nội dung`. Đọc: `pd.read_csv(path, sep="\t", header=None, names=["label", "text"], quoting=3)` — thiếu `quoting=3` sẽ mất 2 dòng |
| P4 | `load_digits()` (có sẵn trong scikit-learn, 1 797 ảnh 8×8, không cần mạng) hoặc `fetch_openml("mnist_784", version=1, as_frame=False)` | Không | `load_digits` đã kiểm. MNIST (OpenML) chưa kiểm; nên lấy 10 000 mẫu đầu để KNN/SVM chạy nhanh |
| P5 | (a) UCI Online Retail: <https://archive.ics.uci.edu/static/public/352/online+retail.zip> (file Excel; tính RFM theo `CustomerID`)<br>(b) Kaggle Mall Customers: <https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python> | (a) Không<br>(b) Có | (a) URL trả 200, chưa mở zip (tải chậm) nên tên file bên trong chưa kiểm; đọc bằng `pd.read_excel` (cần `openpyxl`, đã có trong `requirements-projects.txt`); làm sạch: bỏ hoá đơn huỷ (`InvoiceNo` bắt đầu bằng `C`), `Quantity` ≤ 0, `CustomerID` thiếu. (b) trang còn sống; ít cột nên dễ vẽ nhưng ít thực tế hơn |
| P6 | (a) Kaggle: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> (`creditcard.csv`)<br>(b) `fetch_openml(data_id=1597, as_frame=True)` | (a) Có<br>(b) Không | Trang Kaggle còn sống; OpenML chưa kiểm. 284 807 giao dịch, 492 gian lận; cột `Time`, `V1`–`V28`, `Amount`, `Class`. Nhãn OpenML `Class` là chuỗi/category (`"0"`/`"1"`), dùng `.astype(int)` như P2; CSV Kaggle đã là số nên `.astype(int)` vô hại |
| P7 | `sklearn.datasets.load_sample_image("china.jpg")` (hoặc `"flower.jpg"`), có sẵn trong gói, cần Pillow (đã có trong `requirements-projects.txt`); hoặc ảnh của bạn đọc bằng `matplotlib.pyplot.imread` | Không | Đã kiểm 2026-11-30 với scikit-learn 1.6.1 + Pillow 11: `china.jpg` và `flower.jpg` đều ra mảng `(427, 640, 3)` `uint8`, không cần mạng; thiếu Pillow sẽ báo `ImportError` |
| P8 | <https://files.grouplens.org/datasets/movielens/ml-100k.zip> (thư mục `ml-100k/`) | Không | Đã kiểm: tải được (4,9 MB). `u.data`: `user_id, item_id, rating, timestamp` ngăn cách bằng tab, 100 000 rating, 943 người dùng, 1 682 phim; `u.item` chứa tên phim. Trang giới thiệu <https://grouplens.org/datasets/movielens/100k/> lỗi 500/timeout lúc kiểm, link tải trực tiếp vẫn hoạt động |

Cần tài khoản Kaggle: P2 (nếu dùng bản Kaggle), P5 (nếu dùng Mall Customers), P6 (nếu dùng bản Kaggle). Các dự án còn lại, và P2/P5/P6 ở nguồn thay thế, không cần tài khoản.

## Yêu cầu tối thiểu mỗi dự án

### Nhóm có giám sát (P1–P4, P6)

- [ ] Có baseline và ít nhất 3 mô hình so sánh bằng cùng một cross-validation.
- [ ] Mọi tiền xử lý nằm trong Pipeline (không leakage).
- [ ] Test set chỉ dùng một lần, báo cáo cả độ lệch chuẩn CV.
- [ ] Một biểu đồ learning curve hoặc validation curve, giải thích bias/variance.
- [ ] Phân tích lỗi: ít nhất 10 ví dụ sai và giả thuyết vì sao.
- [ ] README ngắn: kết luận, hạn chế, cải tiến tiếp theo.

### P5 — Phân cụm (không có nhãn, không có test set)

- [ ] Đặc trưng RFM (Recency, Frequency, Monetary) hoặc cột có sẵn; xử lý lệch phải (log) và chuẩn hoá trong `Pipeline` trước khi phân cụm.
- [ ] So sánh ít nhất 2 thuật toán (K-Means và GMM hoặc DBSCAN) trên cùng dữ liệu đã chuẩn hoá.
- [ ] Chọn số cụm có căn cứ: silhouette trung bình theo K (kèm elbow hoặc BIC với GMM) và biểu đồ silhouette từng cụm.
- [ ] Kiểm tra độ ổn định: chạy lại với nhiều seed, so các lần chạy bằng `adjusted_rand_score`.
- [ ] Diễn giải cụm: bảng trung bình đặc trưng và kích thước từng cụm, đặt tên cụm (ví dụ "khách trung thành", "khách ngủ đông"), đề xuất một hành động kinh doanh cho mỗi cụm.
- [ ] PCA 2 chiều chỉ để vẽ; ghi rõ kết quả phân cụm không dựa trên PCA (hoặc so sánh hai cách).
- [ ] README: hạn chế — không có nhãn thật nên silhouette cao chưa chắc cụm có ích.

### P7 — Nén ảnh

- [ ] K-Means lượng tử hoá màu với K = 4, 16, 64 (fit trên mẫu con pixel, áp lên toàn ảnh).
- [ ] SVD ảnh xám với nhiều hạng r (ví dụ 5, 20, 50, 100).
- [ ] Tỉ lệ nén tính đúng: ảnh gốc 24 bit/pixel; sau lượng tử hoá là ⌈log₂K⌉ bit/pixel cộng bảng màu K × 24 bit; SVD hạng r lưu r(H + W + 1) số thay vì H·W số.
- [ ] Lỗi tái tạo (MSE hoặc PSNR so với ảnh gốc) cho từng K và từng r.
- [ ] Một biểu đồ tỉ lệ nén (trục x) vs lỗi tái tạo (trục y) cho cả hai phương pháp, chỉ ra điểm gối; ảnh gốc và ảnh nén đặt cạnh nhau.
- [ ] Thử ít nhất 2 ảnh khác tính chất (nhiều màu vs ít màu) và nhận xét.
- [ ] README: hạn chế (khác JPEG ở điểm nào), cải tiến tiếp theo.

### P8 — Hệ gợi ý

- [ ] Tách theo thời gian hoặc theo người dùng, không chia ngẫu nhiên từng rating: với mỗi người dùng, giữ khoảng 20% rating mới nhất (theo `timestamp`) làm test; validation tách từ train theo cùng cách. Giải thích vì sao chia ngẫu nhiên làm điểm lạc quan.
- [ ] Baseline tính chỉ trên train: trung bình toàn cục μ, μ + b_i, μ + b_u + b_i.
- [ ] Ít nhất 2 mô hình (user/item KNN, Matrix Factorization bằng SGD hoặc SVD) trên cùng split; báo RMSE trên validation, đo test đúng một lần.
- [ ] Precision@K (K = 10, "liên quan" khi rating ≥ 4): chỉ xếp hạng phim người dùng chưa xem trong train; so với baseline "phim phổ biến nhất".
- [ ] Cold-start: người dùng/phim xuất hiện ở test mà không có trong train — ghi cách xử lý (rơi về baseline) và đếm số dòng test bị ảnh hưởng.
- [ ] Đường RMSE train/validation theo epoch để chọn số epoch và hệ số L2; nhận xét RMSE tốt chưa chắc Precision@K tốt.
- [ ] README ngắn: kết luận, hạn chế, cải tiến tiếp theo.

## Gợi ý chi tiết

**P2 Titanic** — feature engineering là chìa khoá: tách danh xưng (Mr, Mrs, Master, …) từ tên, `FamilySize = SibSp + Parch + 1`, `IsAlone`, impute Age theo nhóm danh xưng, bin Fare. Accuracy ~0.78–0.80 trên leaderboard là tốt; >0.85 thường do leakage.

**P3 Spam** — so sánh `CountVectorizer` vs `TfidfVectorizer`, n-gram (1, 2), `alpha` của MultinomialNB. Xem các từ có `feature_log_prob_` chênh lệch lớn nhất giữa hai lớp.

**P4 Digits** — vẽ 2 thành phần PCA đầu tô màu theo nhãn; so sánh KNN trên dữ liệu gốc vs sau PCA 30 chiều (tốc độ và accuracy). Vẽ các mẫu bị nhầm.

**P5 Phân khúc** — với Online Retail: Recency = số ngày từ lần mua cuối đến ngày sau ngày cuối của dữ liệu, Frequency = số hoá đơn, Monetary = tổng tiền. Frequency và Monetary lệch phải mạnh nên lấy `log1p` rồi mới chuẩn hoá.

**P6 Fraud** — không dùng accuracy: đoán toàn "không gian lận" đã đạt ~99.83%. Thử `class_weight="balanced"`, undersampling, SMOTE (`imbalanced-learn`). Chọn ngưỡng trên validation theo chi phí (dùng lại `best_threshold_by_cost` của module 02): ví dụ mỗi FN mất 100 USD, mỗi FP tốn 2 USD chi phí kiểm tra. Lưu ý: `best_threshold_by_cost` của module 02 thử mọi giá trị `scores` khác nhau làm ngưỡng và dựng ma trận (số ngưỡng × n) nên tốn O(n²) bộ nhớ; với P6 (hàng chục nghìn mẫu validation) hãy làm tròn `scores` (3–4 chữ số, `np.round(scores, 4)`) để giảm số ngưỡng, hoặc tự quét lưới khoảng 200 ngưỡng (ví dụ `np.linspace(0, 1, 201)`).

- *Chia theo thời gian.* Dữ liệu có cột `Time` (giây kể từ giao dịch đầu tiên, trải trên 2 ngày). Sắp xếp theo `Time`, lấy 80% đầu làm train và 20% cuối làm test, rồi bỏ cột `Time` khỏi đặc trưng. Trong train, dùng `TimeSeriesSplit` (hoặc `StratifiedKFold` cho bản đầu tiên, điểm sẽ lạc quan hơn một chút). Chia ngẫu nhiên có thể đặt các giao dịch gian lận cùng một đợt tấn công vào cả train lẫn test, làm điểm lạc quan hơn thực tế.
- *SMOTE nằm trong pipeline của `imbalanced-learn`*, không phải `sklearn.pipeline.Pipeline` (pipeline của sklearn từ chối SMOTE vì nó không có `transform`):

```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler

df = df.sort_values("Time")
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
X_train, y_train = train.drop(columns=["Class", "Time"]), train["Class"].astype(int)  # OpenML: Class là chuỗi
X_test, y_test = test.drop(columns=["Class", "Time"]), test["Class"].astype(int)

pipe = ImbPipeline([
    ("scale", StandardScaler()),      # SMOTE dựa trên khoảng cách → scale trước
    ("smote", SMOTE(random_state=0)),
    ("model", LogisticRegression(max_iter=1000)),
])
scores = cross_val_score(pipe, X_train, y_train, cv=TimeSeriesSplit(5), scoring="average_precision")
```

- *Vì sao SMOTE trước khi chia gây leakage.* SMOTE sinh mẫu gian lận giả bằng cách nội suy giữa một mẫu gian lận và láng giềng của nó. Nếu chạy trên toàn bộ dữ liệu rồi mới chia (hoặc mới cross-validate), mẫu giả sinh ra từ các giao dịch của fold validation/test nằm lẫn trong train: mô hình đã "thấy" những điểm nằm sát mẫu test, nên recall và PR-AUC đo được cao hơn thực tế. Tập validation/test bị resample cũng không còn tỉ lệ 0.17%, nên precision và PR-AUC không còn phản ánh dữ liệu thật.
- *Cách đúng.* Trong `ImbPipeline`, SMOTE chỉ chạy ở bước `fit`, tức là chỉ trên phần train của từng fold; khi dự đoán trên fold validation và trên test, bước resample bị bỏ qua. Không resample validation và test.

**P7 Nén ảnh** — reshape ảnh (H, W, 3) → (H·W, 3), K-Means với K = 4, 16, 64, thay mỗi pixel bằng tâm cụm. Dùng chính `KMeans` tự viết ở module 08 (lấy mẫu con pixel để fit cho nhanh).

**P8 Gợi ý** — Matrix factorization bằng SGD: `r̂_ui = μ + b_u + b_i + p_uᵀq_i`, tối thiểu MSE + L2 trên các rating đã biết. Đây là bài tập rất tốt để tự cài từ đầu.

## Chuẩn bị phỏng vấn

Tự trả lời không nhìn tài liệu. Chia hai đợt vì câu 7, 9, 10 cần kiến thức học muộn trong lộ trình:

| # | Câu hỏi | Ôn khi |
|---|---|---|
| 1 | Giải thích bias–variance tradeoff với ví dụ cụ thể. | Tuần 11 |
| 2 | L1 vs L2 regularization: khác nhau thế nào, vì sao L1 tạo nghiệm thưa? | Tuần 11 |
| 3 | Random Forest vs Gradient Boosting: khi nào chọn cái nào? | Tuần 11 |
| 4 | Xử lý dữ liệu mất cân bằng như thế nào? | Tuần 11 |
| 5 | Precision vs recall — cho ví dụ ưu tiên mỗi cái. | Tuần 11 |
| 6 | Data leakage là gì? Kể 3 dạng leakage. | Tuần 11 |
| 7 | Viết công thức và giải thích gradient descent, backprop cho mạng 2 lớp. | Sau khi học xong (cần module 10, tuần 15) |
| 8 | Vì sao cần cross-validation? Khi nào không được xáo trộn dữ liệu? | Tuần 11 |
| 9 | K-Means thất bại khi nào? Thay bằng gì? | Sau khi học xong (cần module 08, tuần 12–13) |
| 10 | PCA làm gì, giả định gì, hạn chế gì? | Sau khi học xong (cần module 09, tuần 14) |
