# 11 — Dự án tổng hợp

Mục tiêu: áp dụng toàn bộ quy trình ML trên dữ liệu thật, dùng scikit-learn (đã hiểu bên trong nhờ các module trước). Mỗi dự án nên là một notebook hoặc thư mục riêng, kết thúc bằng một báo cáo ngắn.

## Quy trình chuẩn (áp dụng cho mọi dự án)

1. **Hiểu bài toán**: dự đoán cái gì, metric nghiệp vụ nào quan trọng, baseline là gì.
2. **Chia dữ liệu trước tiên**: tách test set và cất đi. Không nhìn test cho tới bước cuối.
3. **EDA**: phân phối từng cột, giá trị thiếu, ngoại lai, tương quan, mất cân bằng lớp.
4. **Tiền xử lý trong `Pipeline` / `ColumnTransformer`**: impute, scale số, one-hot cột phân loại.
5. **Baseline**: `DummyClassifier` / `DummyRegressor`, rồi một mô hình tuyến tính.
6. **Thử 3–4 họ mô hình** bằng cross-validation (cùng fold).
7. **Tinh chỉnh** mô hình tốt nhất (`RandomizedSearchCV`, hoặc Optuna).
8. **Đánh giá test một lần duy nhất**, phân tích lỗi (nhóm nào sai nhiều, vì sao).
9. **Diễn giải**: feature importance, permutation importance, SHAP.
10. **Báo cáo**: bài toán → dữ liệu → phương pháp → kết quả → hạn chế → bước tiếp theo.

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

## Danh sách dự án (từ dễ đến khó)

| # | Dự án | Dữ liệu | Loại bài | Thuật toán luyện | Metric |
|---|---|---|---|---|---|
| P1 | Dự đoán giá nhà | `sklearn.datasets.fetch_california_housing` | Hồi quy | Linear/Ridge → RF → GBM | RMSE, R² |
| P2 | Sống sót Titanic | Kaggle "Titanic" | Phân loại nhị phân | Logistic, Tree, RF, feature engineering | Accuracy, ROC-AUC |
| P3 | Lọc thư rác | UCI "SMS Spam Collection" | Phân loại văn bản | CountVectorizer/TF-IDF + Naive Bayes vs Logistic vs LinearSVC | F1, PR-AUC |
| P4 | Nhận dạng chữ số | `load_digits` / MNIST (`fetch_openml("mnist_784")`) | Đa lớp | KNN, SVM RBF, MLP tự viết (module 10), PCA trước KNN | Accuracy, confusion matrix |
| P5 | Phân khúc khách hàng | Kaggle "Mall Customers" hoặc "Online Retail" (RFM) | Phân cụm | K-Means, GMM, DBSCAN, PCA để vẽ | Silhouette + diễn giải nghiệp vụ |
| P6 | Phát hiện gian lận thẻ | Kaggle "Credit Card Fraud Detection" | Mất cân bằng nặng (0.17%) | Logistic + class_weight, RF, XGBoost/LightGBM, chọn ngưỡng | PR-AUC, recall @ precision cố định |
| P7 | Nén ảnh màu | Ảnh bất kỳ | K-Means lượng tử hoá màu, SVD nén ảnh xám | Tỉ lệ nén vs lỗi tái tạo |
| P8 | Hệ gợi ý phim | MovieLens 100K | Gợi ý | User/item-based KNN, Matrix Factorization (SVD/ALS) | RMSE, Precision@K |

## Yêu cầu tối thiểu mỗi dự án

- [ ] Có baseline và ít nhất 3 mô hình so sánh bằng cùng một cross-validation.
- [ ] Mọi tiền xử lý nằm trong Pipeline (không leakage).
- [ ] Test set chỉ dùng một lần, báo cáo cả độ lệch chuẩn CV.
- [ ] Một biểu đồ learning curve hoặc validation curve, giải thích bias/variance.
- [ ] Phân tích lỗi: ít nhất 10 ví dụ sai và giả thuyết vì sao.
- [ ] README ngắn: kết luận, hạn chế, cải tiến tiếp theo.

## Gợi ý chi tiết

**P2 Titanic** — feature engineering là chìa khoá: tách danh xưng (Mr, Mrs, Master, …) từ tên, `FamilySize = SibSp + Parch + 1`, `IsAlone`, impute Age theo nhóm danh xưng, bin Fare. Accuracy ~0.78–0.80 trên leaderboard là tốt; >0.85 thường do leakage.

**P3 Spam** — so sánh `CountVectorizer` vs `TfidfVectorizer`, n-gram (1, 2), `alpha` của MultinomialNB. Xem các từ có `feature_log_prob_` chênh lệch lớn nhất giữa hai lớp.

**P4 Digits** — vẽ 2 thành phần PCA đầu tô màu theo nhãn; so sánh KNN trên dữ liệu gốc vs sau PCA 30 chiều (tốc độ và accuracy). Vẽ các mẫu bị nhầm.

**P6 Fraud** — không dùng accuracy. Thử `class_weight="balanced"`, undersampling, SMOTE (`imbalanced-learn`). Chọn ngưỡng trên validation theo chi phí: ví dụ mỗi FN mất 100 USD, mỗi FP tốn 2 USD chi phí kiểm tra.

**P7 Nén ảnh** — reshape ảnh (H, W, 3) → (H·W, 3), K-Means với K = 4, 16, 64, thay mỗi pixel bằng tâm cụm. Dùng chính `KMeans` tự viết ở module 08 (lấy mẫu con pixel để fit cho nhanh).

**P8 Gợi ý** — Matrix factorization bằng SGD: `r̂_ui = μ + b_u + b_i + p_uᵀq_i`, tối thiểu MSE + L2 trên các rating đã biết. Đây là bài tập rất tốt để tự cài từ đầu.

## Chuẩn bị phỏng vấn

Sau khi xong lộ trình, tự trả lời không nhìn tài liệu:

1. Giải thích bias–variance tradeoff với ví dụ cụ thể.
2. L1 vs L2 regularization: khác nhau thế nào, vì sao L1 tạo nghiệm thưa?
3. Random Forest vs Gradient Boosting: khi nào chọn cái nào?
4. Xử lý dữ liệu mất cân bằng như thế nào?
5. Precision vs recall — cho ví dụ ưu tiên mỗi cái.
6. Data leakage là gì? Kể 3 dạng leakage.
7. Viết công thức và giải thích gradient descent, backprop cho mạng 2 lớp.
8. Vì sao cần cross-validation? Khi nào không được xáo trộn dữ liệu?
9. K-Means thất bại khi nào? Thay bằng gì?
10. PCA làm gì, giả định gì, hạn chế gì?
