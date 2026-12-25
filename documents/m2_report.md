# Báo cáo Mô hình M2 — Two-Stage Hybrid: Frozen BERT-base Embeddings + Tabular → CatBoost

- **Mã mô hình:** `m2` (`m2_bert_catboost`)
- **Nhóm thế hệ:** Mô hình nền tảng (*Foundational Hybrid Baseline*)
- **File cài đặt:** [`m2_bert_catboost.py`](../src/benchmark_candidate/adapters/driven/models/m2_bert_catboost.py)
- **File cấu hình:** [`benchmark.yaml`](../configs/benchmark.yaml)
- **Schema đặc trưng:** [`feature_schema.py`](../src/benchmark_candidate/domain/model/feature_schema.py)
- **So sánh tham chiếu:** [`m1_report.md`](m1_report.md)

---

## 1. Cơ sở lý thuyết

M2 đại diện cho trường phái **pipeline lai 2 giai đoạn chuẩn công nghiệp (Two-Stage Hybrid)**: tách riêng bước trích xuất biểu diễn ngữ nghĩa văn bản bằng Transformer tiền huấn luyện (*frozen pre-trained encoder*) và bước học quan hệ phi tuyến trên dữ liệu hỗn hợp bằng Gradient Boosted Decision Trees (**CatBoost**).

### 1.1. Biểu diễn văn bản bằng Frozen `bert-base-uncased` và Masked Mean Pooling
- Sử dụng mô hình `bert-base-uncased` (12 lớp Transformer, kích thước ẩn $d = 768$) ở chế độ đóng băng trọng số (`eval()` + `torch.no_grad()`), không fine-tune trên tập `train` để giữ pipeline nhẹ và ổn định trên bộ dữ liệu nhỏ (`n_train = 654`).
- Văn bản nhận xét được tokenize với `padding=True`, `truncation=True`, `max_length=256`.
- Thay vì chỉ lấy token `[CLS]` (vốn tối ưu cho tác vụ NSP khi pre-train), M2 áp dụng **masked mean pooling** trên đầu ra `last_hidden_state` để tổng hợp thông tin ngữ cảnh của toàn bộ câu nhận xét (bỏ qua token padding bằng attention mask $m_t \in \{0, 1\}$):

$$e = \frac{\sum_{t=1}^{L} m_t h_t}{\max\!\left(\sum_{t=1}^{L} m_t,\; 10^{-9}\right)} \in \mathbb{R}^{768}$$

### 1.2. Xử lý dữ liệu bảng gốc của CatBoost (`cat_features`)
- **3 cột phân loại** (`department`, `education_level`, `work_mode`) được truyền trực tiếp vào `catboost.Pool(..., cat_features=[0, 1, 2])` để CatBoost tự áp dụng *ordered target statistics* thay vì one-hot thưa (và không cần cài thêm `pandas`).
- **11 cột số** được giữ nguyên thang đo gốc vì mô hình cây quyết định bất biến với phép biến đổi đơn điệu theo từng đặc trưng (không cần `StandardScaler`).

### 1.3. Ghép nối đặc trưng 2 giai đoạn
- Mỗi hồ sơ được biểu diễn thành một hàng hỗn hợp gồm `782` chiều:

$$x = \big[\; x_{\text{cat}} \in \Sigma^{3} \;\|\; x_{\text{num}} \in \mathbb{R}^{11} \;\|\; e_{\text{BERT}} \in \mathbb{R}^{768} \;\big]$$

- Không có rò rỉ dữ liệu từ bước mã hóa văn bản vì BERT hoàn toàn đóng băng và chỉ đọc `mentor_review_text` của từng ứng viên độc lập.

### 1.4. Phân loại đa lớp bằng CatBoost (Oblivious Trees + Class Balancing)
- CatBoost xây dựng chuỗi cây quyết định đối xứng (*symmetric / oblivious trees*) tối ưu hàm mất mát **MultiClass** (cross-entropy đa lớp), dùng **ordered boosting** giúp giảm overfitting trên tập dữ liệu nhỏ.
- Do phân phối lớp hơi mất cân bằng (`End_No_Offer`: 39.1%, `Extend_Internship`: 31.3%, `Convert_Fulltime`: 29.5% ở `train`), M2 bật `auto_class_weights="Balanced"` để cân bằng trọng số lớp khi tối ưu gradient.
- Không giống `LinearSVC`, CatBoost xuất trực tiếp xác suất $P(y = k \mid x)$ qua hàm softmax nên không cần bước Platt scaling riêng.
- Việc chọn số vòng lặp tối ưu được thực hiện bằng early stopping (`early_stopping_rounds=50`, `use_best_model=True`) với `eval_metric="TotalF1:average=Macro"` trên tập `val`, đồng thời dò độ sâu cây `depth_grid=[4, 6]`.

### 1.5. Hạn chế lý thuyết đáng lưu ý
- Vì **BERT bị đóng băng**, vector embedding không thích nghi với từ vựng đặc thù của đánh giá thực tập sinh (ví dụ: sắc thái phủ định tinh tế hoặc mâu thuẫn giữa điểm số và nhận xét).
- **Không có cơ chế tương tác chéo (cross-modal gating/attention)** ở tầng biểu diễn giữa điểm số tabular và câu chữ; việc phát hiện xung đột chỉ phụ thuộc vào các nhánh rẽ cây của CatBoost.
- Dữ liệu embedding (`768` chiều) chiếm phần lớn số cột so với `14` cột bảng, và `best_iteration` được chọn qua early stopping trực tiếp trên tập `val` nhỏ (`n = 116`) nên có nguy cơ ước lượng lạc quan trên `val`.
- Chi phí suy luận CPU cao hơn M1 nhiều lần do phải chạy forward pass qua BERT.

---

## 2. Input của M2

Định nghĩa tại [`feature_schema.py`](../src/benchmark_candidate/domain/model/feature_schema.py), [`candidate.py`](../src/benchmark_candidate/domain/model/candidate.py), [`decision.py`](../src/benchmark_candidate/domain/model/decision.py) và [`DATASET_CARD.md`](../datasets/processed/DATASET_CARD.md).

### 2.1. Đặc trưng đầu vào mô hình được phép thấy (15 cột = 14 Tabular + 1 Text)

| Nhóm | Số lượng | Các cột | Xử lý trong M2 |
| :--- | :---: | :--- | :--- |
| **Categorical** | 3 | `department` (9 phòng ban), `education_level` (2 mức), `work_mode` (2 mức) | Truyền trực tiếp qua `cat_features=[0, 1, 2]` của CatBoost |
| **Numeric** | 11 | `work_hours_per_week`, `remote_work_pct`, `tasks_completed_3m`, `completion_time`, `attendance_rate`, `sick_days_3m`, `training_hours_3m`, `job_involvement`, `teamwork_satisfaction`, `mentor_rating`, `kpi_execution_score` | Giữ nguyên giá trị số thực (không scale) |
| **Text** | 1 | `mentor_review_text` (tiếng Anh, đã ẩn danh `[INTERN]` và khử cụm từ tự khai nhãn 9-Box) | Frozen `bert-base-uncased` (`max_length=256`) + masked mean pooling (`768` chiều) |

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
| `bert_model_name` | `bert-base-uncased` | Backbone BERT tiền huấn luyện (đóng băng) |
| `max_length` | `256` | Độ dài chuỗi token tối đa |
| `batch_size` | `32` | Kích thước lô khi trích xuất embedding |
| `pooling` | `mean` | Masked mean pooling trên `last_hidden_state` |
| `iterations` | `1000` | Số cây tối đa của CatBoost |
| `learning_rate` | `0.05` | Tốc độ học mỗi vòng boosting |
| `depth_grid` | `[4, 6]` | Tập độ sâu cây để dò trên `val` |
| `l2_leaf_reg` | `3.0` | Hệ số điều chuẩn $L_2$ tại lá |
| `early_stopping_rounds` | `50` | Số vòng chờ dừng sớm theo `TotalF1:average=Macro` |
| `seed` | `42` | Seed ngẫu nhiên đảm bảo tái lập |
| `device` | `auto` | Tự chọn GPU nếu khả dụng, ngược lại CPU |

---

## 3. Quy trình thực thi bước Train (`bc train m2`)

Điều phối bởi [`TrainModelService`](../src/benchmark_candidate/application/usecases/train_model_service.py), [`CsvCandidateRepository`](../src/benchmark_candidate/adapters/driven/persistence/csv_candidate_repository.py), [`M2BertCatBoostModel`](../src/benchmark_candidate/adapters/driven/models/m2_bert_catboost.py), [`FsModelArtifactStore`](../src/benchmark_candidate/adapters/driven/artifacts/fs_artifact_store.py) và [`JsonExperimentTracker`](../src/benchmark_candidate/adapters/driven/tracking/json_tracker.py).

1. **Khởi tạo container & kiểm tra mô hình:**
   - Đọc cấu hình từ `configs/benchmark.yaml`, lấy adapter `m2` (`M2BertCatBoostModel`) từ catalog và xác nhận cài đặt `Trainable` (`fit`, `save`, `load`).
2. **Nạp dữ liệu `train` và `val` (không đọc `test`, không đọc `lineage_and_audit.csv`):**
   - Đọc `train.csv` (654 mẫu) và `val.csv` (116 mẫu) thành `LabeledCandidate`.
3. **Trích xuất embedding văn bản một lần:**
   - Tự động chọn thiết bị (`device = cpu` trên máy hiện tại), nạp `bert-base-uncased` (lần đầu tải về cache `~/.cache/huggingface/`).
   - Chạy suy luận không tính gradient để tạo ma trận embedding `train_emb` `(654, 768)` và `val_emb` `(116, 768)`, ghép với 3 cột categorical + 11 cột numeric thành `catboost.Pool`.
4. **Dò siêu tham số `depth` với early stopping trên `val`:**
   - Với mỗi giá trị `depth ∈ {4, 6}`, huấn luyện `CatBoostClassifier` (`MultiClass`, `auto_class_weights="Balanced"`, `eval_metric="TotalF1:average=Macro"`, `early_stopping_rounds=50`, `use_best_model=True`, `allow_writing_files=False`).
   - Đánh giá lại bằng hàm `macro_f1` thuần Python trong `domain/` và chọn `depth` tốt nhất (hòa điểm giữ cây nông hơn).
   - Kiểm tra thứ tự lớp `classes_` khớp đúng `[0, 1, 2]`.
5. **Lưu artifact gọn nhẹ:**
   - Lưu mô hình CatBoost ra `runs/artifacts/m2/model.cbm` (`70.248` byte) và metadata encoder (`bert_model_name`, `max_length`, `batch_size`, `pooling`, `device`) ra `runs/artifacts/m2/metadata.json` (`132` byte).
   - Không nhân bản trọng số `bert-base-uncased` vào thư mục `runs/`; khi suy luận/benchmark, encoder được nạp trễ từ cache Hugging Face.
6. **Ghi log thực nghiệm:**
   - Ghi nối thêm 1 dòng JSON (event `"training"`) vào [`experiments.jsonl`](../runs/experiments.jsonl) và in tóm tắt ra terminal.

*(Lưu ý: bước `bc train m2` không đụng tới tập `test.csv`; việc đánh giá độc lập diễn ra ở bước `bc benchmark --models m1,m2 --split test` với `HF_HUB_OFFLINE=1`.)*

---

## 4. Output & Phân tích kết quả thực nghiệm

Nguồn dữ liệu: [`experiments.jsonl`](../runs/experiments.jsonl), [`benchmark_test.md`](../runs/reports/benchmark_test.md), [`m2_test.csv`](../runs/predictions/m2_test.csv), artifact tại `runs/artifacts/m2/model.cbm` và `metadata.json`.

### 4.1. Kết quả huấn luyện (`bc train m2`)

- **Thời điểm chạy (UTC):** `2026-12-24T20:07:01+00:00`
- **Thiết bị thực thi:** `cpu`
- **Quy mô:** `n_train = 654`, `n_val = 116`
- **Thời gian train:** `159.5s` (bao gồm cả thời gian tải/nạp trọng số BERT lần đầu và trích xuất embedding train + val trên CPU)
- **Tổng số đặc trưng (`n_features`):** `782` (`3` categorical + `11` numeric + `768` BERT embedding)
- **Số vòng lặp tốt nhất (`best_iteration`):** `50` / `1000`
- **Kết quả dò `depth` trên tập `val` (Macro-F1):**

| `depth` | `val_macro_f1` | Ghi chú |
| :---: | :---: | :--- |
| **`4`** | **`0.8975`** | **Được chọn (`best_depth = 4`)** |
| `6` | `0.8724` | Thấp hơn `-0.0251`, dấu hiệu cây sâu dễ quá khớp trên `n_train = 654` |

### 4.2. Kết quả đánh giá tổng thể trên tập `test` (`bc benchmark --models m1,m2 --split test`)

- **Thời điểm chạy (UTC):** `2026-12-24T20:07:58+00:00`

| Chỉ số | Giá trị | Ý nghĩa |
| :--- | :---: | :--- |
| `N` | `221` | Toàn bộ tập `test` (100% `reviewed=True`) |
| `Accuracy` | `0.814` (`180/221`) | Dự đoán đúng 180 ca, sai 41 ca (bằng số ca đúng của M1) |
| **`Macro-F1` (95% Bootstrap CI)** | **`0.817` `[0.766, 0.864]`** | Chỉ số chính; CI hẹp hơn nhẹ so với M1 (`0.098` vs `0.107`) |
| `Weighted-F1` | `0.815` | Gần sát `Macro-F1`, cho thấy hiệu năng cân bằng hơn giữa 3 lớp |
| `Predict time` | `36.08s` | `~163.3 ms / ứng viên` trên CPU (phần lớn là forward pass BERT) |

**Chênh lệch `val` vs `test`:** `val_macro_f1` (`0.8975`) cao hơn `test_macro_f1` (`0.8169`) là **`+0.0806`**. Khác với M1 (nơi `val` thấp hơn `test`), ở M2 việc dừng sớm theo `TotalF1:average=Macro` trực tiếp trên tập `val` nhỏ (`n = 116`) kết hợp 782 đặc trưng có thể tạo ra *selection optimism* — chọn đúng điểm đỉnh ngẫu nhiên của `val` (`best_iteration = 50`). Cần lưu ý điểm này khi báo cáo học thuật (có thể kiểm chứng bằng k-fold CV ở bước tinh chỉnh sau nếu cần).

### 4.3. Chi tiết theo từng lớp & Ma trận nhầm lẫn (Confusion Matrix)

Hàng = nhãn thật, cột = nhãn dự đoán; thứ tự lớp: `End_No_Offer (0)`, `Extend_Internship (1)`, `Convert_Fulltime (2)`:

```text
                  Pred 0   Pred 1   Pred 2   | Support
True 0 (End)        63       14        0     |   77
True 1 (Extend)      9       57       10     |   76
True 2 (Convert)     0        8       60     |   68
---------------------------------------------+--------
Tổng dự đoán        72       79       70     |  221
```

| Lớp | Support | Precision | Recall | F1 | So với M1 (F1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0` — `End_No_Offer` | 77 | `0.875` (63/72) | `0.818` (63/77) | **`0.846`** | `-0.016` |
| `1` — `Extend_Internship` | 76 | `0.722` (57/79) | **`0.750`** (57/76) | **`0.735`** | **`+0.048`** |
| `2` — `Convert_Fulltime` | 68 | `0.857` (60/70) | `0.882` (60/68) | **`0.870`** | `-0.005` |

**2 phát hiện quan trọng:**
1. **Tiếp tục giữ `0` lỗi đối cực (`0 ↔ 2`):** không có ca `End_No_Offer` nào bị đoán nhầm thành `Convert_Fulltime` hoặc ngược lại.
2. **Phân bổ lỗi cân bằng hơn hẳn ở lớp giữa `Extend_Internship`:**
   - Tổng lỗi vẫn là `41/221`, nhưng số lỗi thật `Extend_Internship` bị đẩy sang 2 lớp biên giảm từ **`31/41` (75.6% ở M1)** xuống còn **`19/41` (46.3% ở M2)**.
   - Số ca được dự đoán là `Extend_Internship` tăng từ `55` (M1) lên `79` (sát support thật `76`), giúp **Recall tăng mạnh `+15.8%` (`59.2% → 75.0%`)**, đánh đổi bằng Precision giảm nhẹ (`81.8% → 72.2%`) do một số ca biên (`14` ca `End_No_Offer`, `8` ca `Convert_Fulltime`) bị kéo vào lớp giữa.

### 4.4. Phân tích theo lát cắt `pairing_profile`

| Lát cắt | `N` | Accuracy | Weighted-F1 | Macro-F1 (code) | F1 `[0, 1, 2]` | Confusion matrix |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **`Consistent`** | 182 | `0.824` | `0.828` | **`0.819`** | `[0.871, 0.709, 0.877]` | `[[54,12,0], [4,39,8], [0,8,57]]` |
| **`Discrepant`** *(gộp 3 nhóm dưới)* | 39 | **`0.769`** | **`0.774`** | **`0.757`** | `[0.720, 0.800, 0.750]` | `[[9,2,0], [5,18,2], [0,0,3]]` |
| `Leniency_Bias` | 16 | `0.750` | `0.774` | `0.663` | `[0.889, 0.600, 0.500]` | `[[8,2,0], [0,3,2], [0,0,1]]` |
| `Strict_Bias` | 8 | **`1.000`** | **`1.000`** | `0.667`* | `[0.000*, 1.000, 1.000]` | `[[0,0,0], [0,6,0], [0,0,2]]` |
| `Late_Bloomer` | 15 | **`0.667`** | **`0.749`** | `0.356`* | `[0.286, 0.783, 0.000*]` | `[[1,0,0], [5,9,0], [0,0,0]]` |

*(\*Lưu ý kỹ thuật: giống báo cáo M1, `Strict_Bias` không có mẫu thật/dự đoán lớp `0` và `Late_Bloomer` không có mẫu thật/dự đoán lớp `2`, nên `compute_metrics` gán `F1 = 0.0` cho lớp rỗng rồi chia đều cho 3 lớp. Cần đọc song song `Accuracy`, `Weighted-F1` và ma trận nhầm lẫn.)*

**Giải thích từng lát cắt:**
1. **`Consistent` (`n=182`) vs `Discrepant` (`n=39`):**
   - Nhờ embedding ngữ nghĩa BERT và mô hình cây phi tuyến, M2 nâng nhóm `Discrepant` từ **`0.642 → 0.757`** (`+0.115` Macro-F1; Accuracy `0.667 → 0.769`).
   - Khoảng cách **`Consistent − Discrepant`** thu hẹp mạnh từ **`0.188`** (M1) xuống chỉ còn **`0.062`** (M2), dù `Consistent` giảm nhẹ `-0.011` (`0.830 → 0.819`).
2. **`Leniency_Bias` (`n=16`):**
   - Accuracy giữ nguyên `0.750` (`12/16`), nhưng chất lượng phân biệt lớp giữa tốt hơn rõ rệt: bắt đúng `3/5` ca `Extend_Internship` (so với `1/5` ở M1), đưa `F1[1]` từ `0.333 → 0.600` và `Macro-F1` từ `0.581 → 0.663` (đánh đổi `2/10` ca `End_No_Offer` bị kéo lên `Extend_Internship`).
3. **`Strict_Bias` (`n=8`):**
   - Tiếp tục đạt tuyệt đối **`8/8` (`Accuracy = 1.000`, `Weighted-F1 = 1.000`)**.
4. **`Late_Bloomer` (`n=15`):**
   - Đây là bước tiến lớn nhất của M2: **`Accuracy = 0.667` (`10/15`, tăng `+0.267` so với M1 `6/15`)**, `Weighted-F1` tăng `0.533 → 0.749`.
   - M2 nhận diện đúng ca `End_No_Offer` duy nhất (`1/1`) và nâng tỷ lệ bắt đúng `Extend_Internship` từ **`6/14` (`42.9%`) → `9/14` (`64.3%`)** (`F1[1]`: `0.571 → 0.783`), không còn đẩy nhầm ca nào lên `Convert_Fulltime` (giảm từ `3` xuống `0`). Tuy nhiên vẫn còn **`5/14`** ca bị dự đoán xuống `End_No_Offer`.

### 4.5. Bảng so sánh tổng hợp M1 vs M2 trên tập `test`

| Hạng mục | M1 (`tfidf_svm`) | M2 (`bert_catboost`) | Chênh lệch (M2 − M1) |
| :--- | ---: | ---: | ---: |
| `val_macro_f1` | `0.7302` | **`0.8975`** | `+0.1673` |
| `Train time (s)` | **`7.85`** | `159.53` | `+151.68` |
| `Predict time (s)` (`test`) | **`0.06`** | `36.08` | `+36.02` |
| `Accuracy` (`test`, `n=221`) | `0.814` | `0.814` | `0.000` |
| **`Macro-F1` (95% CI)** | `0.808` `[0.751, 0.858]` | **`0.817`** `[0.766, 0.864]` | `+0.009` |
| `Weighted-F1` | `0.806` | **`0.815`** | `+0.009` |
| `Extend_Internship` Recall / F1 | `0.592` / `0.687` | **`0.750` / `0.735`** | **`+0.158` / `+0.048`** |
| `Consistent` Macro-F1 (`n=182`) | **`0.830`** | `0.819` | `-0.011` |
| **`Discrepant` Macro-F1 (`n=39`)** | `0.642` | **`0.757`** | **`+0.115`** |
| Gap `Consistent − Discrepant` | `0.188` | **`0.062`** | **`-0.126`** |
| `Late_Bloomer` Accuracy (`n=15`) | `0.400` (`6/15`) | **`0.667` (`10/15`)** | **`+0.267`** |
| Lỗi đối cực (`0 ↔ 2`) | `0` | `0` | `0` |

### 4.6. Kết luận & Giả thuyết kiểm chứng cho M3–M4

- **Kiểm chứng 3 khoảng trống từ báo cáo M1:** cả 3 mục tiêu đều được M2 cải thiện rõ về mặt thực tiễn — `Extend_Internship` Recall `+15.8%`, gap `Consistent − Discrepant` giảm 3 lần (`0.188 → 0.062`), và `Late_Bloomer` Accuracy tăng từ `40.0% → 66.7%`.
- **Thận trọng thống kê:** tổng thể `Macro-F1` chỉ nhích `+0.009` (`0.808 → 0.817`) và hai khoảng tin cậy 95% vẫn chồng lấp đáng kể (`[0.751, 0.858]` vs `[0.766, 0.864]`). Do đó **chưa thể kết luận M2 vượt trội M1 có ý nghĩa thống kê trên toàn bộ tập `test`**, dù hành vi phân lớp ở vùng xám và hồ sơ mâu thuẫn tốt hơn rõ rệt.
- **Định hướng cho M3 (`DeBERTa-v3 + FT-Transformer + GMU`) và M4 (`TabLLM + LoRA`):**
  1. Fine-tune trực tiếp bộ mã hóa văn bản và dùng cơ chế cổng đa phương thức (GMU) để xử lý đồng thời hai mục tiêu mà M2 còn bỏ lỡ: **giữ Recall cao ở hai lớp biên (`End_No_Offer`, `Convert_Fulltime`)** như M1 mà vẫn **bắt tốt `Extend_Internship` / `Discrepant` / `Late_Bloomer`** (hiện còn `5/14` ca `Late_Bloomer` bị kéo xuống `End_No_Offer`).
  2. Theo dõi sát hiện tượng chênh lệch `val` – `test` (`+0.081` ở M2) khi chọn checkpoint bằng early stopping trên tập `val` nhỏ (`n = 116`).
  3. Ghi nhận đánh đổi chi phí suy luận (`0.06s` ở M1 vs `36.08s` ở M2 trên CPU) để bàn luận khả năng triển khai thực tế trong khóa luận.
