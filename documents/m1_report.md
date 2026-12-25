# Báo cáo Mô hình M1 — Early Sparse Concat: TF-IDF + Tabular → Calibrated Linear SVM

- **Mã mô hình:** `m1` (`m1_tfidf_svm`)
- **Nhóm thế hệ:** Học máy cổ điển (*Classical Baseline*)
- **File cài đặt:** [`m1_tfidf_svm.py`](../src/benchmark_candidate/adapters/driven/models/m1_tfidf_svm.py)
- **File cấu hình:** [`benchmark.yaml`](../configs/benchmark.yaml)
- **Schema đặc trưng:** [`feature_schema.py`](../src/benchmark_candidate/domain/model/feature_schema.py)

---

## 1. Cơ sở lý thuyết

M1 đại diện cho trường phái **học máy thống kê phẳng (Early Sparse Concatenation)**: chuyển đổi từng phương thức dữ liệu thành vector số, ghép nối phẳng thành một ma trận thưa (sparse matrix), sau đó đưa vào bộ phân loại tuyến tính.

Pipeline gồm 5 bước:

### 1.1. Biểu diễn văn bản bằng TF-IDF (Sublinear TF + n-gram)
- Chuẩn hóa chữ thường (`lowercase=True`), tách **unigram + bigram** (`ngram_range=(1, 2)`), loại bỏ từ/cụm từ xuất hiện ở ít hơn 2 hồ sơ (`min_df=2`).
- Áp dụng **sublinear TF** (`sublinear_tf=True`) để giảm ảnh hưởng của từ lặp lại nhiều lần trong cùng một nhận xét:

$$\text{tf}'(t, d) = \begin{cases} 1 + \ln(\text{tf}(t, d)), & \text{nếu } \text{tf}(t, d) > 0 \\ 0, & \text{ngược lại} \end{cases}$$

- Nhân với $\text{idf}(t)$ để nhấn mạnh các từ/cụm từ mang tính phân biệt cao giữa các hồ sơ (ví dụ: nhận xét về tiến độ, teamwork, sự chủ động...).

### 1.2. Chuẩn hóa đặc trưng số (`StandardScaler`)
- Biến đổi z-score cho 11 biến số để đưa về trung bình 0 và độ lệch chuẩn 1, tránh việc SVM bị chi phối bởi các đặc trưng có thang đo lớn (như `kpi_execution_score` 0–100 so với `job_involvement` 1–4):

$$z = \frac{x - \mu}{\sigma}$$

### 1.3. Mã hóa đặc trưng phân loại (`OneHotEncoder`)
- Chuyển 3 cột phân loại thành vector nhị phân 0/1.
- Sử dụng `handle_unknown="ignore"` để tránh lỗi khi gặp giá trị chưa từng xuất hiện ở tập `train` lúc suy luận (mã hóa thành vector toàn 0).

### 1.4. Ghép nối đa phương thức sớm (Early Sparse Concatenation)
- Ghép ngang 3 khối đặc trưng thành một ma trận thưa CSR:

$$X = \big[\; X_{\text{TF-IDF}} \;\|\; X_{\text{num}} \;\|\; X_{\text{cat}} \;\big]$$

- **Nguyên tắc chống rò rỉ dữ liệu:** cả 3 bộ tiền xử lý (`TfidfVectorizer`, `StandardScaler`, `OneHotEncoder`) chỉ `fit` trên tập `train`, sau đó chỉ gọi `transform` trên tập `val`, `test` và khi suy luận.

### 1.5. Linear SVM và hiệu chỉnh xác suất (Platt Scaling)
- **`LinearSVC`** tìm siêu phẳng tối đa hóa lề (maximum margin) với hàm mất mát Squared Hinge và điều chuẩn $L_2$:

$$\min_{w} \frac{1}{2}\|w\|_2^2 + C \sum_{i=1}^{n} \omega_{y_i} \max\big(0,\; 1 - y_i w^\top x_i\big)^2$$

- Thiết lập `class_weight="balanced"` để gán trọng số $\omega_{y_i}$ nghịch đảo với tần suất lớp, giảm thiên lệch về lớp đa số (`End_No_Offer`: 39.1% ở tập `train`).
- Thiết lập `max_iter=20000` và `random_state=42` để đảm bảo hội tụ và tính tái lập.
- Vì `LinearSVC` mặc định không xuất xác suất, M1 bọc bộ phân loại trong **`CalibratedClassifierCV(cv=5, method="sigmoid")`** (Platt scaling qua 5-fold cross-validation trên tập `train`) để ánh xạ khoảng cách tới siêu phẳng thành xác suất phân lớp $P(y = k \mid x) \in [0, 1]$ có tổng bằng 1.
- Siêu tham số điều chuẩn `C` được chọn bằng grid search trên `[0.1, 0.3, 1.0, 3.0]` theo **Macro-F1** trên tập `val` (nếu hòa điểm thì giữ `C` nhỏ hơn — điều chuẩn mạnh hơn).

### 1.6. Hạn chế lý thuyết đáng lưu ý
- Do sử dụng túi từ (bag-of-ngrams) và bộ phân loại tuyến tính, M1 không nắm bắt sâu ngữ cảnh/phủ định dài trong nhận xét.
- Khó mô hình hóa tương tác phi tuyến, đặc biệt trong các tình huống mâu thuẫn giữa điểm số định lượng và nhận xét văn bản (`Leniency_Bias`, `Strict_Bias`, `Late_Bloomer`).
- Vì vậy, M1 đóng vai trò đường cơ sở (*baseline*) để so sánh với M2–M4.

---

## 2. Input của M1

Định nghĩa tại [`feature_schema.py`](../src/benchmark_candidate/domain/model/feature_schema.py), [`candidate.py`](../src/benchmark_candidate/domain/model/candidate.py), [`decision.py`](../src/benchmark_candidate/domain/model/decision.py) và [`DATASET_CARD.md`](../datasets/processed/DATASET_CARD.md).

### 2.1. Đặc trưng đầu vào mô hình được phép thấy (15 cột = 14 Tabular + 1 Text)

| Nhóm | Số lượng | Các cột | Xử lý trong M1 |
| :--- | :---: | :--- | :--- |
| **Categorical** | 3 | `department` (9 phòng ban), `education_level` (2 mức), `work_mode` (2 mức) | `OneHotEncoder(handle_unknown="ignore")` |
| **Numeric** | 11 | `work_hours_per_week`, `remote_work_pct`, `tasks_completed_3m`, `completion_time`, `attendance_rate`, `sick_days_3m`, `training_hours_3m`, `job_involvement`, `teamwork_satisfaction`, `mentor_rating`, `kpi_execution_score` | `StandardScaler()` |
| **Text** | 1 | `mentor_review_text` (tiếng Anh, đã ẩn danh `[INTERN]` và khử cụm từ tự khai nhãn 9-Box) | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)` |

### 2.2. Nhãn mục tiêu (chỉ dùng trong `fit()` qua `LabeledCandidate`)
Thứ tự lớp chuẩn hóa theo `Decision`:
- `0` — `End_No_Offer`
- `1` — `Extend_Internship`
- `2` — `Convert_Fulltime`

### 2.3. Các cột bị loại khỏi input (chống rò rỉ nhãn)
- `candidate_id` (chỉ dùng để định danh khi trả kết quả)
- `decision_label`, `readiness_score`
- `nine_box_category`, `pairing_profile` và các ID nguồn trong `lineage_and_audit.csv`

### 2.4. Quy mô các tập dữ liệu

| Tập dữ liệu | Số mẫu | `End_No_Offer` (0) | `Extend_Internship` (1) | `Convert_Fulltime` (2) |
| :--- | :---: | :---: | :---: | :---: |
| `train.csv` | 654 | 256 (39.1%) | 205 (31.3%) | 193 (29.5%) |
| `val.csv` | 116 | 46 (39.7%) | 38 (32.8%) | 32 (27.6%) |
| `test.csv` | 221 | 77 (34.8%) | 76 (34.4%) | 68 (30.8%) |
| **Tổng cộng** | **991** | **379 (38.2%)** | **319 (32.2%)** | **293 (29.6%)** |

### 2.5. Siêu tham số cấu hình (`configs/benchmark.yaml`)

| Tham số | Giá trị | Ý nghĩa |
| :--- | :--- | :--- |
| `c_grid` | `[0.1, 0.3, 1.0, 3.0]` | Tập giá trị `C` để tìm siêu tham số tối ưu trên `val` |
| `ngram_range` | `[1, 2]` | Sử dụng unigram và bigram |
| `min_df` | `2` | Loại bỏ term xuất hiện ở ít hơn 2 văn bản |
| `calibration_cv` | `5` | Số fold cho `CalibratedClassifierCV` (method `sigmoid`) |
| `seed` | `42` | Seed ngẫu nhiên đảm bảo tái lập |

---

## 3. Quy trình thực thi bước Train (`bc train m1`)

Điều phối bởi [`TrainModelService`](../src/benchmark_candidate/application/usecases/train_model_service.py), [`CsvCandidateRepository`](../src/benchmark_candidate/adapters/driven/persistence/csv_candidate_repository.py), [`M1TfidfSvmModel`](../src/benchmark_candidate/adapters/driven/models/m1_tfidf_svm.py), [`FsModelArtifactStore`](../src/benchmark_candidate/adapters/driven/artifacts/fs_artifact_store.py) và [`JsonExperimentTracker`](../src/benchmark_candidate/adapters/driven/tracking/json_tracker.py).

1. **Khởi tạo container & kiểm tra mô hình:**
   - Đọc cấu hình từ `configs/benchmark.yaml` (hoặc `--config` / `BC_CONFIG`).
   - Lấy adapter `m1` (`M1TfidfSvmModel`) từ catalog và kiểm tra nó cài đặt giao diện `Trainable` (`fit`, `save`, `load`).
2. **Nạp dữ liệu `train` và `val` (không đọc `test`, không đọc `lineage_and_audit.csv`):**
   - Đọc `datasets/processed/train.csv` (654 mẫu) và `datasets/processed/val.csv` (116 mẫu) thành danh sách `LabeledCandidate` (chỉ gồm `candidate_id`, 14 đặc trưng tabular, `mentor_review_text` và nhãn `decision_label` ánh xạ sang `Decision` `0, 1, 2`).
3. **Bắt đầu bấm giờ (`time.perf_counter()`) và tiền xử lý dữ liệu:**
   - Khởi tạo `TfidfVectorizer`, `StandardScaler`, `OneHotEncoder`.
   - `fit_transform` **chỉ trên tập `train`**, sau đó `transform` trên tập `val` để chống rò rỉ dữ liệu.
   - Ghép ngang 3 khối đặc trưng thành ma trận thưa CSR (`x_train`, `x_val`).
4. **Dò siêu tham số `C` và hiệu chỉnh xác suất (Grid Search):**
   - Với mỗi giá trị `C` trong `c_grid = [0.1, 0.3, 1.0, 3.0]`:
     - Khởi tạo `LinearSVC(C=c, class_weight="balanced", max_iter=20000, random_state=42)`.
     - Bọc trong `CalibratedClassifierCV(svm, cv=5, method="sigmoid")` và huấn luyện trên `(x_train, y_train)` (5-fold CV nội bộ trên tập train để học xác suất Platt scaling).
     - Dự đoán nhãn trên `x_val` và tính điểm **Macro-F1** so với `y_val`, lưu vào `val_macro_f1_by_c`.
     - Chọn `C` có `val_macro_f1` cao nhất (nếu hòa điểm, giữ `C` nhỏ hơn để ưu tiên điều chuẩn mạnh hơn).
   - Kiểm tra thứ tự lớp của classifier khớp đúng `[0, 1, 2]` (`Decision`).
5. **Lưu artifact mô hình:**
   - Đóng gói `self._state` (`vectorizer`, `scaler`, `encoder`, `classifier`, `best_c`) và ghi ra file `runs/artifacts/m1/model.joblib` bằng `joblib.dump`.
6. **Ghi log thực nghiệm và in tóm tắt ra terminal:**
   - Tạo `TrainingSummary` (`model_name`, `n_train`, `n_val`, `train_seconds`, `val_macro_f1`, `details` gồm `best_c`, `val_macro_f1_by_c`, `n_features`).
   - Ghi nối thêm 1 dòng JSON (event `"training"`, kèm timestamp UTC) vào `runs/experiments.jsonl`.
   - CLI in tóm tắt `val_macro_f1`, thời gian train và `details` ra màn hình.

*(Lưu ý: bước `bc train m1` **không** đụng tới tập `test.csv`; việc đánh giá độc lập trên `test` diễn ra ở bước `bc benchmark --models m1 --split test`.)*

---

## 4. Output & Phân tích kết quả thực nghiệm

Nguồn dữ liệu: [`experiments.jsonl`](../runs/experiments.jsonl), [`benchmark_test.md`](../runs/reports/benchmark_test.md), [`m1_test.csv`](../runs/predictions/m1_test.csv), model đã lưu tại `runs/artifacts/m1/model.joblib`.

### 4.1. Kết quả huấn luyện (`bc train m1`)

- **Thời điểm chạy (UTC):** `2026-12-24T18:34:23+00:00`
- **Quy mô:** `n_train = 654`, `n_val = 116`
- **Thời gian train:** `7.85s`
- **Tổng số đặc trưng sau ghép nối (`n_features`):** `6.217` (trong đó dữ liệu bảng tối đa 24 cột gồm 11 biến số + 13 cột one-hot; phần áp đảo ~6.193 cột đến từ TF-IDF unigram/bigram)
- **Kết quả dò siêu tham số `C` trên tập `val` (Macro-F1):**

| Giá trị `C` | `val_macro_f1` | Ghi chú |
| :---: | :---: | :--- |
| `0.1` | `0.7294` | Gần tối ưu |
| `0.3` | `0.7061` | Thấp nhất trong grid |
| **`1.0`** | **`0.7302`** | **Được chọn (`best_c = 1.0`)** |
| `3.0` | `0.7302` | Hòa với `C = 1.0` → quy tắc ưu tiên `C` nhỏ hơn (điều chuẩn mạnh hơn) |

- **Nhận xét nhanh:** Hiệu năng khá phẳng ở `C ∈ {0.1, 1.0, 3.0}` (~0.729–0.730), cho thấy mô hình không quá nhạy cảm với mức điều chuẩn và việc giữ `C = 1.0` thay vì `3.0` giúp giảm nguy cơ quá khớp (overfitting) khi số chiều đặc trưng lớn (`6.217` cột so với `654` mẫu train).

### 4.2. Kết quả đánh giá tổng thể trên tập `test` (`bc benchmark --models m1 --split test`)

- **Thời điểm chạy (UTC):** `2026-12-24T18:36:05+00:00`

| Chỉ số | Giá trị | Ý nghĩa |
| :--- | :---: | :--- |
| `N` | `221` | Toàn bộ tập `test` (100% `reviewed=True`) |
| `Accuracy` | `0.814` (`180/221`) | Dự đoán đúng 180 ca, sai 41 ca |
| **`Macro-F1` (95% Bootstrap CI)** | **`0.808` `[0.751, 0.858]`** | Chỉ số chính; biên CI rộng `~0.107` do `n = 221` |
| `Weighted-F1` | `0.806` | Sát `Macro-F1` vì phân phối 3 lớp trên `test` tương đối cân bằng |
| `Predict time` | `0.022s` | ~0.1 ms / ứng viên — rất nhanh, phù hợp làm baseline triển khai |

**So sánh `val` vs `test`:** `Macro-F1` trên `test` (`0.808`) cao hơn `val` (`0.730`) khoảng `+0.078`. Hai nguyên nhân hợp lý:
1. Tập `val` nhỏ (`n = 116`) nên phương sai ước lượng cao.
2. Theo [`DATASET_CARD.md`](../datasets/processed/DATASET_CARD.md), 100% tập `test` đã được con người kiểm duyệt (`reviewed=True`) nên văn bản sạch và nhất quán hơn.

*(Khi so sánh với M2–M4, cần xét đồng thời cả khoảng tin cậy `[0.751, 0.858]` / kiểm định paired bootstrap chứ không chỉ nhìn điểm đơn lẻ.)*

### 4.3. Chi tiết theo từng lớp & Ma trận nhầm lẫn (Confusion Matrix)

Hàng = nhãn thật, cột = nhãn dự đoán; thứ tự lớp: `End_No_Offer (0)`, `Extend_Internship (1)`, `Convert_Fulltime (2)`:

```text
                  Pred 0   Pred 1   Pred 2   | Support
True 0 (End)        72        5        0     |   77
True 1 (Extend)     18       45       13     |   76
True 2 (Convert)     0        5       63     |   68
---------------------------------------------+--------
Tổng dự đoán        90       55       76     |  221
```

| Lớp | Support | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| `0` — `End_No_Offer` | 77 | `0.800` (72/90) | `0.935` (72/77) | **`0.862`** |
| `1` — `Extend_Internship` | 76 | `0.818` (45/55) | **`0.592`** (45/76) | **`0.687`** |
| `2` — `Convert_Fulltime` | 68 | `0.829` (63/76) | `0.926` (63/68) | **`0.875`** |

**2 phát hiện quan trọng nhất:**
1. **Không có lỗi đối cực nghiêm trọng (`0 ↔ 2`):** có **0 ca** `End_No_Offer` bị đoán nhầm thành `Convert_Fulltime` và **0 ca** ngược lại. Về mặt nghiệp vụ HR, đây là tín hiệu rất tốt — M1 phân tách sạch hai cực năng lực rõ ràng.
2. **Nút thắt nằm ở lớp giữa `Extend_Internship`:**
   - 100% số lỗi (`41/41`) đều là nhầm giữa lớp giữa và hai lớp biên, trong đó riêng **31/41 lỗi (`75.6%`)** là các ca thật `Extend_Internship` bị đẩy sang `End_No_Offer` (`18` ca) hoặc `Convert_Fulltime` (`13` ca).
   - M1 chỉ dự đoán lớp 1 cho `55` ca (thực tế `76` ca), khiến **Recall chỉ đạt `59.2%`** dù Precision khá cao (`81.8%`). Đây là hiện tượng điển hình của bộ phân loại tuyến tính khi các hồ sơ vùng xám thiếu tín hiệu từ khóa cực đoan.

### 4.4. Phân tích theo lát cắt `pairing_profile`

| Lát cắt | `N` | Accuracy | Weighted-F1 | Macro-F1 (code) | F1 `[0, 1, 2]` | Confusion matrix |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **`Consistent`** | 182 | `0.846` | `0.841` | **`0.830`** | `[0.892, 0.696, 0.902]` | `[[62,4,0], [11,32,8], [0,5,60]]` |
| **`Discrepant`** *(gộp 3 nhóm dưới)* | 39 | `0.667` | `0.671` | **`0.642`** | `[0.714, 0.667, 0.545]` | `[[10,1,0], [7,13,5], [0,0,3]]` |
| `Leniency_Bias` | 16 | `0.750` | `0.704` | `0.581` | `[0.909, 0.333, 0.500]` | `[[10,0,0], [2,1,2], [0,0,1]]` |
| `Strict_Bias` | 8 | **`1.000`** | **`1.000`** | `0.667`* | `[0.000*, 1.000, 1.000]` | `[[0,0,0], [0,6,0], [0,0,2]]` |
| `Late_Bloomer` | 15 | **`0.400`** | `0.533` | `0.190`* | `[0.000, 0.571, 0.000*]` | `[[0,1,0], [5,6,3], [0,0,0]]` |

*(\*Lưu ý kỹ thuật về `Macro-F1` ở lát cắt nhỏ có lớp rỗng: xem giải thích bên dưới.)*

**Giải thích từng lát cắt:**
1. **`Consistent` (n=182, 82.4% tập test) vs `Discrepant` (n=39, 17.6% tập test):**
   - `Macro-F1` tụt mạnh **`-0.188`** (`0.830 → 0.642`) và `Accuracy` tụt **`-0.180`** (`0.846 → 0.667`) khi gặp hồ sơ mâu thuẫn giữa điểm số và nhận xét.
   - Đây là bằng chứng định lượng rõ ràng cho giới hạn của M1 (ghép nối tuyến tính phẳng không có cơ chế cổng/chú ý chéo để giải quyết xung đột đa phương thức).
2. **`Leniency_Bias` (n=16 — Mentor chấm điểm nương tay):**
   - M1 bắt đúng **10/10** ca `End_No_Offer` dù bị chấm nương tay (`F1 = 0.909`), chứng tỏ các đặc trưng định lượng + từ khóa tiêu cực trong TF-IDF giúp kéo lại được ở nhóm yếu rõ rệt.
   - Tuy nhiên, trên 5 ca `Extend_Internship`, M1 chỉ đoán đúng `1/5` (`2` ca bị kéo xuống `End_No_Offer`, `2` ca bị điểm nương tay kéo lên `Convert_Fulltime`).
3. **`Strict_Bias` (n=8 — Mentor chấm khắt khe) — Cảnh báo cách đọc `Macro-F1`:**
   - **M1 thực tế đoán đúng 8/8 (`Accuracy = 1.000`, `Weighted-F1 = 1.000`)**, gồm `6/6` `Extend_Internship` và `2/2` `Convert_Fulltime`.
   - Con số `Macro-F1 = 0.667` **không** phải do M1 sai, mà vì lát cắt này **không có mẫu nào thuộc lớp `0` (`End_No_Offer`)**; hàm `compute_metrics` gán `F1[0] = 0.0` (do mẫu số `0`) rồi chia đều cho cả 3 lớp: $(0.0 + 1.0 + 1.0) / 3 = 0.667$.
   - *Bài học báo cáo KLTN:* khi so sánh lát cắt nhỏ, luôn báo cáo kèm `Accuracy` / `Weighted-F1` và ma trận nhầm lẫn thay vì chỉ nhìn `Macro-F1` thô.
4. **`Late_Bloomer` (n=15 — Thực tập sinh bứt tốc / tiềm năng cao):**
   - Đây là **điểm yếu nhất thực sự** của M1 (`Accuracy = 0.400`, chỉ đúng `6/15` ca).
   - Lưu ý `Macro-F1 = 0.190` bị kéo thấp thêm do lớp `2` rỗng (`0` mẫu thật, `0` đoán → `F1[2] = 0.0`) và lớp `0` chỉ có `1` mẫu bị đoán nhầm (`F1[0] = 0.0`).
   - Nhưng ngay cả khi nhìn vào đúng bản chất: trong **14 ca thật `Extend_Internship`**, M1 chỉ nhận diện được `6/14` (`42.9%`), đánh rơi `5` ca tiềm năng xuống `End_No_Offer` và đẩy `3` ca lên `Convert_Fulltime`. Mô hình túi từ tuyến tính chưa hiểu được sắc thái "chậm ban đầu nhưng đang tiến bộ mạnh / giàu tiềm năng".

### 4.5. Kết luận & Giả thuyết kiểm chứng cho M2–M4

- **Vai trò baseline vững chắc:** M1 đạt `Macro-F1 = 0.808` (`CI: [0.751, 0.858]`), `Accuracy = 0.814`, không mắc lỗi đối cực `0 ↔ 2` và suy luận chỉ mất `0.022s`. Đây là mốc chuẩn đủ mạnh để các mô hình phức tạp hơn (M2–M4) phải vượt qua một cách có ý nghĩa thống kê.
- **3 khoảng trống cụ thể để đo mức cải thiện của M2, M3, M4:**
  1. Cải thiện `Recall` và `F1` của lớp giữa **`Extend_Internship`** (hiện `Recall = 0.592`, `F1 = 0.687`, chiếm `75.6%` tổng lỗi).
  2. Thu hẹp khoảng cách **`Consistent` – `Discrepant`** (hiện chênh `-0.188` Macro-F1).
  3. Nhận diện đúng nhóm **`Late_Bloomer`** (hiện `Accuracy = 0.400`, sai `5` ca `Extend → End_No_Offer`).
- **Lưu ý phương pháp khi viết báo cáo:** Với `Strict_Bias` (`n = 8`) và `Late_Bloomer` (`n = 15`), các lớp có support `= 0` khiến `Macro-F1` 3 lớp bị phạt nhân tạo; khi lập bảng so sánh tổng hợp giữa M1–M4 cần đọc song song `Accuracy`, `Weighted-F1`, `Macro-F1` và kiểm định khác biệt ghép cặp.
