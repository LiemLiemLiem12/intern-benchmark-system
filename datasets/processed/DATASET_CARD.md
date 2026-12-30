# Dataset Card — BENCHMARK-CANDIDATE Multimodal Intern Evaluation

**Ngày khởi tạo:** 2026-12-22  
**Script sinh dữ liệu:** `src/build_dataset.py` (`SEED = 42`)  
**Tổng số bản ghi sạch:** **991 hồ sơ thực tập sinh đa ngành** (100% văn bản nhận xét độc nhất, không trùng lặp xuyên tập)

---

## 1. Cấu trúc các File trong `datasets/processed/`

| Tên file | Số dòng | Mục đích sử dụng |
| :--- | :---: | :--- |
| `train.csv` | `654` | Tập huấn luyện mô hình (ghép từ `archive/train_set.csv`). |
| `val.csv` | `116` | Tập tinh chỉnh tham số / Early Stopping (ghép từ `archive/validation_set.csv`). |
| `test.csv` | `221` | Tập kiểm thử độc lập để Benchmark (ghép 1-1 từ `archive/test_set.csv`, 100% đã được con người kiểm duyệt `reviewed=True`). |
| `benchmark_intern_multimodal_full.csv` | `991` | Bản gộp cả 3 tập (có thêm cột `split`) phục vụ vẽ biểu đồ thống kê EDA cho báo cáo KLTN. |
| `lineage_and_audit.csv` | `991` | Bảng truy vết ID gốc (`source_review_id`, `source_intern_id`, `source_ext_emp_id`, `source_ibm_emp_no`), nhãn `nine_box_category` ẩn, `pairing_profile` và 3 cột nguồn năm thô (`raw_projects_handled`, `raw_sick_days`, `raw_training_hours`) chỉ để đối chiếu. **Lưu ý:** Không đưa file này vào làm feature khi train để tránh rò rỉ nhãn. |
| `dropped_reviews_log.csv` | `6` | Nhật ký các dòng văn bản gốc bị loại bỏ (5 mẫu lạc đề thể thao/trường học, 1 mẫu trùng lặp nội dung sau ẩn danh). |
| `dataset_summary.json` | - | Thống kê tổng hợp dạng JSON. |

---

## 2. Từ điển Dữ liệu (Data Dictionary — 19 cột)

### A. Cột Định danh (1 cột — Không đưa vào mô hình)
- `candidate_id`: Mã định danh hồ sơ (`CAND_0001` → `CAND_0991`).

### B. Đặc trưng Đầu vào Dạng Bảng — Tabular Input Features (14 cột)
1. `department` *(Categorical - 9 giá trị)*: Phòng ban thực tập (`IT`, `Engineering`, `Finance`, `Marketing`, `Sales`, `HR`, `Operations`, `Customer Support`, `Legal`).
2. `education_level` *(Categorical - 2 giá trị)*: Bậc học (`Bachelor`, `Master`).
3. `work_mode` *(Categorical - 2 giá trị)*: Hình thức thực tập (`Full-time` nếu `>= 36h/tuần`, `Part-time` nếu `< 36h/tuần`).
4. `work_hours_per_week` *(Numeric, `24–45`)*: Số giờ thực tập trung bình mỗi tuần.
5. `remote_work_pct` *(Numeric, `0/25/50/75/100`)*: Tỷ lệ thời gian làm việc từ xa (%).
6. `tasks_per_month` *(Numeric, `0.00–4.08`, TB `1.95`)*: Số lượng đầu việc/tiểu dự án hoàn thành trung bình mỗi tháng (`Projects_Handled / 12.0`).
7. `completion_time` *(Numeric, `1.00–7.00`)*: Thời gian trung bình hoàn thành một đầu việc chuẩn *(giá trị càng nhỏ tốc độ thực thi càng nhanh)*.
8. `attendance_rate` *(Numeric, `15.0–100.0`)*: Tỷ lệ chuyên cần thực tế (%).
9. `sick_day_rate_pct` *(Numeric, `0.00–5.38`, TB `2.30`)*: Tỷ lệ ngày nghỉ ốm/nghỉ đột xuất trên tổng số ngày làm việc trong năm (`100 × Sick_Days / 260.0`, đơn vị `%`).
10. `training_time_ratio_pct` *(Numeric, `0.00–7.61`, TB `2.83`)*: Tỷ lệ tổng giờ làm việc dành cho đào tạo nội bộ / tự học (`100 × Training_Hours / (work_hours_per_week × 52.0)`, đơn vị `%`).
11. `job_involvement` *(Ordinal, `1–4`)*: Mức độ dấn thân và chủ động trong công việc.
12. `teamwork_satisfaction` *(Ordinal, `1–4`)*: Đánh giá mức độ phối hợp nhóm & hòa nhập đồng nghiệp.
13. `mentor_rating` *(Numeric, `1.00–5.00`)*: Điểm đánh giá cảm tính của Mentor trên thang 5 *(có chứa thiên kiến nương tay hoặc khắt khe thực tế)*.
14. `kpi_execution_score` *(Numeric, `25.95–100.00`)*: Điểm hoàn thành KPI thực thi định lượng trong kỳ.

### C. Đặc trưng Đầu vào Văn bản — NLP Input Feature (1 cột)
15. `mentor_review_text` *(Text - Tiếng Anh)*: Nhận xét chi tiết cuối kỳ của Mentor (đã sửa lỗi mã hóa UTF-8, ẩn danh tên riêng thành `[INTERN]` bao gồm cả lỗi chính tả tên riêng khoảng cách Levenshtein = 1, và xóa cụm từ tự khai nhãn 9-Box).

### D. Biến Mục tiêu — Target Columns (3 cột — Chỉ dùng làm nhãn `y`, tuyệt đối không đưa vào `X`)
- `decision_label` *(3 lớp phân loại chính)*:
  - `End_No_Offer` (`decision_id = 0`): Kết thúc thực tập, không đề xuất tuyển dụng.
  - `Extend_Internship` (`decision_id = 1`): Gia hạn thực tập / Bồi dưỡng thêm.
  - `Convert_Fulltime` (`decision_id = 2`): Đề xuất chuyển đổi lên nhân viên chính thức.
- `decision_id` *(Integer `0, 1, 2`)*: Mã số hóa của `decision_label`.
- `readiness_score` *(Float `15.0–99.0`)*: Điểm sẵn sàng tổng hợp liên tục *(dành cho bài toán Regression / Ranking nếu muốn mở rộng thực nghiệm)*.

---

## 3. Thống kê Phân phối Tập dữ liệu đã ghép

### Phân phối Nhãn mục tiêu (`decision_label`) theo Tập

| Tập dữ liệu | Tổng số mẫu | `End_No_Offer` (0) | `Extend_Internship` (1) | `Convert_Fulltime` (2) |
| :--- | :---: | :---: | :---: | :---: |
| **Train (`train.csv`)** | **654** (66.0%) | 256 (39.1%) | 205 (31.3%) | 193 (29.5%) |
| **Validation (`val.csv`)** | **116** (11.7%) | 46 (39.7%) | 38 (32.8%) | 32 (27.6%) |
| **Test (`test.csv`)** | **221** (22.3%) | 77 (34.8%) | 76 (34.4%) | 68 (30.8%) |
| **Tổng cộng** | **991** (100%) | **379 (38.2%)** | **319 (32.2%)** | **293 (29.6%)** |

### Phân phối 9 Ngành nghề (`department`) trên toàn bộ 991 mẫu
- `Engineering`: 112 | `HR`: 112 | `Legal`: 111 | `IT`: 110 | `Operations`: 110 | `Customer Support`: 110 | `Finance`: 109 | `Sales`: 109 | `Marketing`: 108 *(Cân bằng đồng đều ~11.1% mỗi ngành)*.

### Phân phối Kịch bản Thực tế Nhân sự (`pairing_profile`)
- **Consistent (Nhất quán):** `804` mẫu (**81.1%**)
- **Leniency_Bias (Mentor chấm điểm nương tay):** `97` mẫu (**9.8%**)
- **Strict_Bias (Mentor chấm điểm khắt khe):** `46` mẫu (**4.6%**)
- **Late_Bloomer (Thực tập sinh bứt tốc / giàu tiềm năng):** `44` mẫu (**4.4%**)
