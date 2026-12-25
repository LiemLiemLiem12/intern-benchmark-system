# Lịch sử Lựa chọn & Quyết định Dự án (Decision History)

**Dự án:** Mô hình Học máy Chấm điểm & Đánh giá Ứng viên Thực tập (`BENCHMARK-CANDIDATE` - KLTN)  
**Cập nhật lần cuối:** 2026-12-25

---

## 1. Các quyết định về Phạm vi bài toán (Project Scope)

| STT | Hạng mục | Lựa chọn đã chốt | Ghi chú / Lý do |
| :--- | :--- | :--- | :--- |
| 1 | **Mục tiêu tổng quát** | Xây dựng mô hình Học máy chấm điểm, đánh giá thực tập sinh | Hỗ trợ ra quyết định nhân sự khách quan, minh bạch và giải thích được. |
| 2 | **Thời điểm đánh giá** | **Cuối kỳ thực tập** *(End-of-Internship Evaluation)* | Đánh giá kết quả cả kỳ thực tập để chấm điểm tổng kết & đề xuất chuyển đổi lên nhân viên chính thức (*Intern-to-Fulltime Conversion*). |
| 3 | **Phạm vi lĩnh vực** | **Đa ngành nghề** *(Multi-industry / Domain-agnostic)* | Áp dụng chung cho nhiều khối ngành (IT, Marketing, Sales, HR, Finance, Operations...), sử dụng bộ chỉ số năng lực chuẩn hóa thay vì chỉ số đặc thù riêng lẻ của 1 ngành. |
| 4 | **Tình trạng dữ liệu ban đầu** | **Chưa có sẵn Dataset** | Cần thu thập và kết hợp/xây dựng từ các bộ dữ liệu mở đã kiểm chứng. |
| 5 | **Kiến trúc & Hướng tiếp cận** | **Phương án B — Multimodal (Dữ liệu bảng + Văn bản nhận xét của Mentor)** | Kết hợp **Tabular ML** (chỉ số KPI, tiến độ, độ dốc tiến bộ, chuyên cần) + **NLP** (phân tích văn bản nhận xét tự do của Mentor cuối kỳ) + **Explainable AI (SHAP)** để phát hiện cả những trường hợp điểm số nương tay nhưng nhận xét chữ lộ điểm yếu. |

---

## 2. Nguồn Dataset gốc đã tải về & Thông tin trích nguồn (Downloaded Datasets & Citations)

**Trạng thái:** Đã tải về máy ngày **2026-12-22**

| STT | Tên bộ dữ liệu (Dataset Title) | Tác giả / Người công bố | Năm | Nền tảng | Giấy phép (License) | Vai trò trong dự án | Link gốc |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Employee Review** *(9-Box Manager Evaluation Feedback)* | Fiodar Ryzhykau (`fiodarryzhykau`) | 2021 | Kaggle | GPL 2.0 | Trục văn bản nhận xét của quản lý (`feedback`) & nhãn `9-Box` (*Performance* x *Potential*) | https://www.kaggle.com/datasets/fiodarryzhykau/employee-review |
| 2 | **Employees Reviews Dataset** | Manish Kumar (`kmrmanish`) | 2023 | Hugging Face | Apache-2.0 | Bổ trợ ngữ liệu và từ vựng đánh giá môi trường công sở | https://huggingface.co/datasets/kmrmanish/Employees_Reviews_Dataset |
| 3 | **Intern Performance Prediction Dataset** | M Ahmad Makhdoom (`makhdoombhi`) | 2026 | Kaggle | CC0: Public Domain | Trục phân phối chỉ số thực tập sinh (10.000 dòng) & mô phỏng nhiễu thực tế / manager bias | https://www.kaggle.com/datasets/makhdoombhi/intern-performance-prediction-dataset |
| 4 | **HR Analytics: Employee Promotion Data** | Möbius (`arashnic`) | 2020 | Kaggle | CC0: Public Domain | Cấu trúc 9 phòng ban đa ngành, chỉ số KPI, điểm đào tạo & xét duyệt thăng tiến | https://www.kaggle.com/datasets/arashnic/hr-ana |
| 5 | **Employee Performance and Productivity Data** | `mexwell` | 2024 | Kaggle | CC0: Public Domain | Tham chiếu mở rộng chỉ số năng suất, số dự án, chuyên cần đa phòng ban (100.000 dòng) | https://www.kaggle.com/datasets/mexwell/employee-performance-and-productivity-data |
| 6 | **IBM HR Analytics Employee Attrition & Performance** | IBM Data Scientists / `pavansubhasht` | 2017 | Kaggle | Open Database (ODbL) | Tham chiếu chuẩn thang đo đánh giá nhân sự doanh nghiệp (`PerformanceRating`, `JobInvolvement`) | https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset |

### Kiểm kê File thực tế trong `datasets/raw/` (Đã xác nhận trên máy)

- `datasets/raw/archive/train_set.csv` (678 dòng), `validation_set.csv` (119 dòng), `test_set.csv` (227 dòng) — *Bản chia tập chuẩn hóa của bộ Employee Review (9-Box), tổng 1.024 bản ghi. Hai file `employee_review_mturk_dataset_v10_kaggle.csv` và `employee_review_mturk_dataset_test_v6_kaggle.csv` là bản thô trùng nội dung nên chỉ giữ đối chiếu, không gộp chồng.*
- `datasets/raw/intern_dataset_realistic.csv` (10.000 dòng) — *Các cột: `Intern_ID`, `Completion_Time`, `Feedback_Rating`, `Attendance`, `Performance_Score`.*
- `datasets/raw/Extended_Employee_Performance_and_Productivity_Data.csv` (100.000 dòng) — *9 phòng ban đa ngành (`IT`, `Engineering`, `Finance`, `Marketing`, `Sales`, `HR`, `Operations`, `Customer Support`, `Legal`) cùng các cột `Projects_Handled`, `Training_Hours`, `Work_Hours_Per_Week`, `Sick_Days`, `Remote_Work_Frequency`, `Performance_Score`, `Employee_Satisfaction_Score`.*
- `datasets/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv` (1.470 dòng) — *Các cột thái độ/tham gia công việc: `JobInvolvement`, `RelationshipSatisfaction`, `EnvironmentSatisfaction`.*

### Mẫu trích dẫn chuẩn cho Báo cáo KLTN (IEEE / APA / BibTeX)

#### Chuẩn IEEE (Thường dùng trong KLTN CNTT / Khoa học Máy tính)
- `[1]` F. Ryzhykau, "Employee Review: Realistic feedback/review data used for 9box evaluation of employees by managers," *Kaggle*, Feb. 2, 2021. [Online]. Available: https://www.kaggle.com/datasets/fiodarryzhykau/employee-review. [Accessed: Dec. 22, 2026].
- `[2]` M. Kumar (`kmrmanish`), "Employees Reviews Dataset," *Hugging Face Datasets*, Oct. 16, 2023. [Online]. Available: https://huggingface.co/datasets/kmrmanish/Employees_Reviews_Dataset. [Accessed: Dec. 22, 2026].
- `[3]` M. A. Makhdoom, "Intern Performance Prediction Dataset," *Kaggle*, Mar. 3, 2026. [Online]. Available: https://www.kaggle.com/datasets/makhdoombhi/intern-performance-prediction-dataset. [Accessed: Dec. 22, 2026].
- `[4]` Möbius (`arashnic`), "HR Analytics: Employee Promotion Data," *Kaggle*, Dec. 23, 2020. [Online]. Available: https://www.kaggle.com/datasets/arashnic/hr-ana. [Accessed: Dec. 22, 2026].
- `[5]` `mexwell`, "Employee Performance and Productivity Data," *Kaggle*, Sep. 4, 2024. [Online]. Available: https://www.kaggle.com/datasets/mexwell/employee-performance-and-productivity-data. [Accessed: Dec. 22, 2026].
- `[6]` IBM Data Scientists and P. Subhash (`pavansubhasht`), "IBM HR Analytics Employee Attrition & Performance," *Kaggle*, Mar. 31, 2017. [Online]. Available: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset. [Accessed: Dec. 22, 2026].

#### Chuẩn APA (7th Edition)
- Ryzhykau, F. (2021). *Employee Review* [Data set]. Kaggle. https://www.kaggle.com/datasets/fiodarryzhykau/employee-review (Truy cập ngày 22/12/2026).
- Kumar, M. [`kmrmanish`]. (2023). *Employees Reviews Dataset* [Data set]. Hugging Face. https://huggingface.co/datasets/kmrmanish/Employees_Reviews_Dataset (Truy cập ngày 22/12/2026).
- Makhdoom, M. A. (2026). *Intern Performance Prediction Dataset* [Data set]. Kaggle. https://www.kaggle.com/datasets/makhdoombhi/intern-performance-prediction-dataset (Truy cập ngày 22/12/2026).
- Möbius [`arashnic`]. (2020). *HR Analytics: Employee Promotion Data* [Data set]. Kaggle. https://www.kaggle.com/datasets/arashnic/hr-ana (Truy cập ngày 22/12/2026).
- `mexwell`. (2024). *Employee Performance and Productivity Data* [Data set]. Kaggle. https://www.kaggle.com/datasets/mexwell/employee-performance-and-productivity-data (Truy cập ngày 22/12/2026).
- Subhash, P. [`pavansubhasht`], & IBM Data Scientists. (2017). *IBM HR Analytics Employee Attrition & Performance* [Data set]. Kaggle. https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset (Truy cập ngày 22/12/2026).

#### BibTeX (Dành cho báo cáo viết bằng LaTeX / Overleaf)
```bibtex
@misc{ryzhykau2021employeereview,
  author       = {Fiodar Ryzhykau},
  title        = {Employee Review: Realistic feedback/review data used for 9box evaluation of employees by managers},
  year         = {2021},
  howpublished = {\url{https://www.kaggle.com/datasets/fiodarryzhykau/employee-review}},
  note         = {Kaggle dataset, License: GPL-2.0. Accessed: 2026-12-22}
}

@misc{kmrmanish2023employeesreviews,
  author       = {kmrmanish},
  title        = {Employees Reviews Dataset},
  year         = {2023},
  howpublished = {\url{https://huggingface.co/datasets/kmrmanish/Employees_Reviews_Dataset}},
  note         = {Hugging Face Datasets, License: Apache-2.0. Accessed: 2026-12-22}
}

@misc{makhdoom2026internperformance,
  author       = {M Ahmad Makhdoom},
  title        = {Intern Performance Prediction Dataset},
  year         = {2026},
  howpublished = {\url{https://www.kaggle.com/datasets/makhdoombhi/intern-performance-prediction-dataset}},
  note         = {Kaggle dataset, License: CC0 Public Domain. Accessed: 2026-12-22}
}

@misc{mobius2020hrpromotion,
  author       = {M{\"o}bius and arashnic},
  title        = {HR Analytics: Employee Promotion Data},
  year         = {2020},
  howpublished = {\url{https://www.kaggle.com/datasets/arashnic/hr-ana}},
  note         = {Kaggle dataset, License: CC0 Public Domain. Accessed: 2026-12-22}
}

@misc{mexwell2024employeeproductivity,
  author       = {mexwell},
  title        = {Employee Performance and Productivity Data},
  year         = {2024},
  howpublished = {\url{https://www.kaggle.com/datasets/mexwell/employee-performance-and-productivity-data}},
  note         = {Kaggle dataset, License: CC0 Public Domain. Accessed: 2026-12-22}
}

@misc{ibm2017hrattrition,
  author       = {pavansubhasht and {IBM Data Scientists}},
  title        = {IBM HR Analytics Employee Attrition \& Performance},
  year         = {2017},
  howpublished = {\url{https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset}},
  note         = {Kaggle dataset, License: Open Database. Accessed: 2026-12-22}
}
```

---

## 3. Bộ Tiêu chí Làm sạch & Ghép Dataset Đã Chốt (Approved Multimodal Pairing Criteria)

**Trạng thái:** Đã duyệt & Triển khai ngày **2026-12-22**

### A. Quy tắc chọn File nguồn trong `datasets/raw/`
1. **Nhánh Văn bản & Ma trận 9-Box:** Chỉ sử dụng bộ 3 file chuẩn đã chia tập `datasets/raw/archive/train_set.csv` (`678` dòng), `validation_set.csv` (`119` dòng), `test_set.csv` (`227` dòng). Không gộp chồng 2 file `employee_review_mturk_dataset_*.csv` để tránh trùng lặp rò rỉ dữ liệu.
2. **Nhánh Thực thi Thực tập sinh & Thiên kiến Quản lý:** Sử dụng `datasets/raw/intern_dataset_realistic.csv` (`10.000` dòng: `Completion_Time`, `Feedback_Rating`, `Attendance`, `Performance_Score`).
3. **Nhánh Đa ngành nghề & Đào tạo/Dự án:** Sử dụng `datasets/raw/Extended_Employee_Performance_and_Productivity_Data.csv` (`100.000` dòng: `Department` gồm 9 ngành `IT`, `Engineering`, `Finance`, `Marketing`, `Sales`, `HR`, `Operations`, `Customer Support`, `Legal`; `Education_Level`, `Projects_Handled`, `Training_Hours`, `Work_Hours_Per_Week`, `Sick_Days`, `Remote_Work_Frequency`). Loại bỏ các biến gây bias hoặc không phù hợp thực tập sinh (`Gender`, `Age`, `Monthly_Salary`, `Years_At_Company`, `Job_Title`, `Promotions`, `Resigned`).
4. **Nhánh Bổ trợ Hành vi & Phối hợp nhóm:** Sử dụng `datasets/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv` (`1.470` dòng: `JobInvolvement`, `RelationshipSatisfaction`).

### B. 6 Tiêu chí Làm sạch & Ghép nối Chính thức
1. **Tiêu chí 1 — Bảo toàn Phân chia Tập gốc (Split Preservation):** Văn bản thuộc `train_set.csv`, `validation_set.csv`, `test_set.csv` chỉ được ghép vào đúng tập `train`, `val`, `test` tương ứng (tập `test` ghép 1-1 tuyệt đối, không nhân bản văn bản).
2. **Tiêu chí 2 — Lọc Nhiễu Văn bản MTurk, Khử Rò rỉ Nhãn & Ẩn danh hóa:**
   - Loại bỏ các mẫu lạc đề ngoài công sở (thể thao/bóng rổ/khúc côn cầu, học sinh phổ thông).
   - Xóa các cụm từ tự khai nhãn trực tiếp trong văn bản (VD: `"category 5"`, `"category 6 worker"`, `"classification 8"`, `"9 'star' employee"`).
   - Sửa lỗi mã hóa UTF-8 (`Ã¢â‚¬â„¢` -> `'`, `â€™` -> `'`).
   - Ẩn danh hóa tên riêng `person_name` trong `feedback` thành `[INTERN]` và loại bỏ cột `person_name`.
3. **Tiêu chí 3 — Khớp Trục Hiệu suất (`performance_class` `0, 1, 2`) với `intern_dataset_realistic.csv`:**
   - Xử lý giá trị khuyết (`NaN`) và lọc dị biệt nhập liệu vô lý (VD: `Attendance == 0` nhưng `Performance_Score > 80`).
   - Ánh xạ phân tầng hiệu suất thực thi (`Performance_Score` & `Completion_Time`) theo 3 mức `0 (Low)`, `1 (Moderate)`, `2 (High)`.
4. **Tiêu chí 4 — Khớp Trục Tiềm năng (`potential_class` `0, 1, 2`) với Dữ liệu Đào tạo & Dấn thân:**
   - Ánh xạ `potential_class` với phân tầng `Training_Hours` (quy đổi về kỳ thực tập 3 tháng), `Projects_Handled` (quy đổi về số đầu việc kỳ thực tập) và `JobInvolvement` (`1–4`).
5. **Tiêu chí 5 — Khớp Ngữ nghĩa Chi tiết (Aspect Consistency) & Ngữ cảnh 9 Phòng ban (`Department`):**
   - Văn bản có từ khóa chuyên môn hẹp được gán đúng ngành (`coding/CI-CD/bugs/software` -> `IT`/`Engineering`; `sales/deals/marketing` -> `Sales`/`Marketing`; `customer service` -> `Customer Support`/`Sales`; `hiring/HR` -> `HR`; `legal/attorney/audit/budget` -> `Legal`/`Finance`). Văn bản năng lực chung phân bổ cân bằng cho cả 9 phòng ban.
   - Văn bản phản ánh đi trễ/nghỉ không phép/trễ hạn khớp với nhóm `Attendance` thấp & `Sick_Days` cao; văn bản khen/chê teamwork khớp với `RelationshipSatisfaction` cao (`3–4`) hoặc thấp (`1–2`).
6. **Tiêu chí 6 — Mô phỏng Độ lệch Điểm số Thực tế (~80% Nhất quán / ~20% Lệch pha) & Quy tắc Nhãn Đầu ra:**
   - Duy trì tỷ lệ thực tế gồm ~80% hồ sơ nhất quán và ~20% hồ sơ lệch pha (*Leniency Bias* - Mentor chấm `Feedback_Rating` nương tay cao hơn thực lực; *Strict Rater Bias* - Mentor khó tính chấm thấp dù KPI cao; *Late Bloomer / Potential Gem*).
   - Nhãn quyết định `decision_label` (3 lớp):
     - `Convert_Fulltime`: Nhóm 9-Box cao (`Category 6, 8, 9`) và đạt kỷ luật chuyên cần (`Attendance >= 75%`).
     - `Extend_Internship`: Nhóm trung gian hoặc giàu tiềm năng cần bồi dưỡng (`Category 3, 5, 7`), hoặc nhóm năng lực cao nhưng chuyên cần mức cảnh báo (`60% <= Attendance < 75%`).
     - `End_No_Offer`: Nhóm chưa đạt yêu cầu (`Category 1, 2, 4`) hoặc vi phạm kỷ luật chuyên cần nghiêm trọng (`Attendance < 60%`).
   - Giữ ngôn ngữ văn bản Tiếng Anh gốc từ bộ 9-Box để đảm bảo tính toàn vẹn học thuật trong giai đoạn Benchmark.

---

## 4. Hệ thống 4 Mô hình Benchmark Chính thức Đã Chốt (1 Cổ điển — 1 Nền tảng — 2 SOTA)

**Trạng thái:** Đã chốt ngày **2026-12-23**  
**Cấu trúc thực nghiệm:** Tập trung vào **4 mô hình Đa phương thức (Multimodal: 14 cột Tabular + 1 cột Text)** đại diện cho 4 trường phái kiến trúc tiến hóa khác nhau:

| Mã MH | Nhóm thế hệ | Tên mô hình & Kiến trúc | Trường phái đại diện | Tài liệu / Repo tham chiếu |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | **Cổ điển** *(Classical - 1 đại diện)* | **`Early Sparse Concat: [TF-IDF + Scaled/One-Hot Tabular] → Linear SVM`** *(kèm Calibrated Probabilities)* | Học máy thống kê phẳng (Flat Statistical Vector Concatenation) | Chuẩn ML tuyến tính cổ điển (`scikit-learn`) |
| **M2** | **Nền tảng** *(Foundational - 1 đại diện)* | **`Two-Stage Hybrid: [BERT-base Embeddings + Tabular] → CatBoost`** | Pipeline lai 2 giai đoạn chuẩn công nghiệp (Pre-trained Transformer đời đầu + Cây GBDT) | Shi et al., NeurIPS 2021 — https://github.com/sxjscience/automl_multimodal_benchmark |
| **M3** | **SOTA #1** *(Deep Cross-Modal - đại diện 1/2)* | **`Gated Cross-Modal Network: DeBERTa-v3 + FT-Transformer + Gated Multimodal Unit (GMU)`** | Học sâu giao thoa đa phương thức có cổng điều tiết phi tuyến (xử lý mâu thuẫn điểm số vs. câu chữ) | Georgian Multimodal-Toolkit — https://github.com/georgian-io/Multimodal-Toolkit ; DeBERTa-v3 — https://huggingface.co/microsoft/deberta-v3-base ; FT-Transformer — https://github.com/yandex-research/rtdl-revisiting-models |
| **M4** | **SOTA #2** *(LLM Paradigm - Hướng 2B, đại diện 2/2)* | **`TabLLM: Table-to-Text Serialization + LoRA Fine-tuned LLM`** *(VD: `Qwen2.5-3B/7B-Instruct` hoặc `Llama-3.2-3B-Instruct` với QLoRA/LoRA)* | Ngôn ngữ hóa dữ liệu bảng (Table-to-Text Serialization) kết hợp tinh chỉnh tham số hiệu quả (PEFT/LoRA) trên Large Language Model | Hegselmann et al. (MIT CSAIL), AISTATS 2023 — https://github.com/clinicalml/TabLLM |

### Trích dẫn Học thuật cho 4 Kiến trúc Mô hình (Chuẩn IEEE cho KLTN)
- `[M2 - Multimodal Benchmark]` X. Shi, J. Mueller, N. Erickson, M. Li, and A. J. Smola, "Benchmarking Multimodal AutoML for Tabular Data with Text Fields," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2021. [Online]. Available: https://arxiv.org/abs/2111.02705.
- `[M3 - DeBERTa-v3]` P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing," in *Proc. ICLR*, 2023.
- `[M3 - FT-Transformer]` Y. Gorishniy, I. Rubachev, V. Khrulkov, and A. Babenko, "Revisiting Deep Learning Models for Tabular Data," in *Proc. NeurIPS*, 2021.
- `[M4 - TabLLM]` S. Hegselmann, A. Buendia, H. Lang, M. Agrawal, X. Jiang, and D. Sontag, "TabLLM: Few-shot Classification of Tabular Data with Large Language Models," in *Proc. AISTATS (PMLR)*, vol. 206, pp. 5549–5581, 2023.

---

## 5. Kiến trúc Phần mềm Đã Chốt — Hexagonal (Ports & Adapters)

**Trạng thái:** Đã chốt ngày **2026-12-23**. **Môi trường huấn luyện:** chạy toàn bộ trên **Google Colab**.

**Mục tiêu:** Một lõi domain duy nhất; đổi/thêm mô hình chỉ cần viết 1 adapter + 1 dòng đăng ký + 1 dòng config, không sửa domain/use case.

**Quy tắc phụ thuộc (một chiều):** `adapters -> application -> domain`. Domain là Python thuần (không import `sklearn`, `torch`, `pandas`, `transformers`).

| Tầng | Thư mục (`src/benchmark_candidate/`) | Nội dung |
| :--- | :--- | :--- |
| Domain core | `domain/model`, `domain/services` | `Candidate` (không nhãn), `Decision`, `Prediction`, `EvaluationContext`, `FeatureSchema`, metrics Macro-F1 thuần Python, slicing theo `pairing_profile` |
| Inbound ports (driving) | `application/ports/inbound` | `TrainModelUseCase`, `PredictCandidateUseCase`, `RunBenchmarkUseCase` |
| Outbound ports (driven) | `application/ports/outbound` | `ScoringModel` (predict), `Trainable` (fit/save/load), `ModelCatalog`, `CandidateRepository`, `ReportWriter`, `ExperimentTracker`... |
| Use cases | `application/usecases` | Cài đặt inbound ports, chỉ điều phối qua ports |
| Driving adapters | `adapters/driving` | CLI (`bc`), entry cho Colab, (sau) API/Streamlit |
| Driven adapters | `adapters/driven` | CSV repository, `m1..m4`, `precomputed_predictions`, report Markdown, tracker JSON |
| Composition root | `bootstrap` | Nối port với adapter theo `configs/benchmark.yaml` |

**Quyết định thiết kế then chốt:**
- `ScoringModel.predict` chỉ nhận `Candidate` (không nhãn, không `pairing_profile`, không 9-box) -> chống rò rỉ nhãn từ kiểu dữ liệu. `EvaluationContext` chỉ evaluator được đọc.
- Tách `ScoringModel` (predict) khỏi `Trainable` (fit) theo ISP, để model train trên Colab vẫn tham gia benchmark qua adapter `PrecomputedPredictionsModel` (đọc `preds_Mx.csv`).
- Tiền xử lý đặc thù (TF-IDF, tokenizer, table-to-text serializer của M4) nằm trong adapter model, không nằm trong domain.
- Thư viện nặng chỉ import trễ trong adapter tương ứng; `pyproject.toml` dùng extras `classic`, `bert`, `deep`, `llm`.
- Kiểm thử: domain thuần, use case với Fake, **contract test chung cho mọi adapter model**, kiểm tra luật import bằng test kiến trúc.
- Phạm vi bước đầu: dựng khung + hiện thực `M1` chạy end-to-end; sau đó lần lượt `M2`, `M3`, `M4`. `src/build_dataset.py` giữ nguyên, chưa refactor.

---

## 6. Các quyết định cần chốt tiếp theo (Pending Decisions)

- [x] Bộ tiêu chí làm sạch & ghép nối 4 nguồn dữ liệu thực tế trong `datasets/raw/` *(Đã chốt ngày 2026-12-22)*.
- [x] Danh sách 4 mô hình Benchmark chính thức theo khung `1 Cổ điển (TF-IDF + Linear SVM) — 1 Nền tảng (BERT-base + CatBoost) — 2 SOTA (DeBERTa-v3 + FT-Transformer GMU & TabLLM + LoRA LLM)` *(Đã chốt ngày 2026-12-23)*.
- [x] Môi trường huấn luyện: chạy toàn bộ trên **Google Colab** *(Đã chốt ngày 2026-12-23)*.
- [x] Kiến trúc Hexagonal, tên package `benchmark_candidate`, phạm vi bước đầu là khung + `M1` *(Đã chốt ngày 2026-12-23)*.
- [ ] Hình thức Demo sản phẩm khóa luận (VD: Web App chấm điểm & giải thích SHAP bằng `Streamlit` / `Gradio` / `FastAPI + React`).

---

## 7. Agent Governance & Repository Guidelines (`AGENTS.md`)

**Status:** Approved & added on **2026-12-25** (written in English).

- Created `AGENTS.md` at the repository root documenting the Hexagonal architecture, repository map, architectural/data invariants, `datasets/raw/` vs `datasets/processed/` boundary, `bc` CLI, model extension workflow, and current gaps (`M2`–`M4`, `configs/colab.yaml`, `tests/`).
- Enforced four mandatory agent rules:
  1. Never read, write, create, or print `.env`, `.env.*` (including `.env.example`), secret/credential files, or secret-bearing env vars; non-secret project configs (`configs/*.yaml`, `pyproject.toml`) remain allowed.
  2. Always present a plan and wait for user approval before modifying any code, model config, or data pipeline (read-only questions do not require approval).
  3. Keep comments minimal — one-line function/class purpose comments only, no verbose business-logic comments or edit rationales in source code (applies to new/modified code only).
  4. Automatically log substantive decisions to `DECISION_HISTORY.md` in English (relevant section + timestamped `Changelog` entry), keeping prior Vietnamese entries intact.

---

## 8. M2 Local Execution & Hyperparameter Configuration (`m2_bert_catboost`)

**Status:** Approved & implemented on **2026-12-25** (written in English).

- **Execution environment:** M2 (`m2_bert_catboost`) runs directly on the local machine instead of Google Colab to iterate faster on the lightweight two-stage hybrid model.
- **Text encoder:** Frozen `bert-base-uncased` via `transformers` (`AutoTokenizer` + `AutoModel`, `eval()`, `torch.no_grad()`), `max_length=256`, `batch_size=32`, masked `mean` pooling (768-dim embedding), `device="auto"` (`cuda` if available, else `cpu`).
- **Tabular fusion & classifier:** Native CatBoost handling of the 3 categorical columns (`department`, `education_level`, `work_mode` via `cat_features=[0, 1, 2]`) concatenated with the 11 numeric columns and 768 embedding floats (no `pandas` dependency added).
- **Training & tuning:** `CatBoostClassifier(loss_function="MultiClass", eval_metric="TotalF1:average=Macro", auto_class_weights="Balanced", iterations=1000, learning_rate=0.05, l2_leaf_reg=3.0, early_stopping_rounds=50, random_seed=42)` with `depth_grid=[4, 6]` selected by `val` Macro-F1 (ties keep the smaller depth).
- **Artifact storage:** Saves `runs/artifacts/m2/model.cbm` and `metadata.json`; the frozen BERT backbone is lazily reloaded from the Hugging Face cache at inference time.

---

## 9. M3 Colab Execution & Hyperparameter Configuration (`m3_deberta_gmu`)

**Status:** Approved & implemented on **2026-12-25** (written in English).

- **Execution environment:** M3 (`m3_deberta_gmu`) is trained on **Google Colab (GPU T4+)** using `configs/colab.yaml` and `notebooks/train_m3_colab.ipynb`, then integrated into local benchmarks via the `precomputed` adapter (`runs/predictions/m3_val.csv`, `runs/predictions/m3_test.csv`).
- **Text branch:** End-to-end fine-tuned `microsoft/deberta-v3-base` (`max_length=256`, masked mean pooling, configurable `freeze_layers=0` to allow freezing bottom layers if overfitting occurs).
- **Tabular branch:** Train-only `_TabularPreprocessor` (numeric standardization + categorical vocab with index `0` for unseen values) feeding a lightweight pre-norm FT-Transformer (`ft_d_token=64`, `ft_n_heads=4`, `ft_n_layers=2`, `ft_ff_mult=2`, `[CLS]` readout).
- **Fusion & head:** Gated Multimodal Unit (GMU, `d_fusion=128`, `dropout=0.2`) with `LayerNorm` on each modality input and sigmoid gate `z` balancing text vs. tabular representations before a 3-class linear head. Logs `val_mean_text_gate` per epoch for interpretability.
- **Optimization & stability:** Class-weighted `CrossEntropyLoss`, `AdamW` with differential LR (`text_lr=2e-5`, `head_lr=3e-4`, `eps=1e-6`, `weight_decay=0.01`, no decay on biases/norms), cosine schedule with `warmup_ratio=0.1`, gradient clipping (`max_grad_norm=1.0`), `batch_size=16`, `epochs=10`, early stopping (`patience=4`) on `val` Macro-F1, `amp="off"` by default, explicit `.float()` cast on `text_encoder` after loading so master weights are always `torch.float32`, `seed=42`.
- **Dependencies & artifacts:** Added `sentencepiece` and `protobuf>=7.36.1` to the `deep` extra in `pyproject.toml` (matching `sentencepiece`'s generated proto version on Colab). Saves `model.pt` (`state_dict`) and `metadata.json` (including serialized `_TabularPreprocessor`).
- **Baseline result & overfitting diagnosis:** Baseline `m3` (`freeze_layers=0`, `epochs=10`, no label smoothing) achieved `val` Macro-F1 `0.837` → `test` Macro-F1 `0.745` (`mean_max_p=0.945`, `62.9%` test predictions `> 0.99`), showing severe overfitting and text modality dominance (`CAND_0085` and `CAND_0091` predicted `Convert_Fulltime` despite low KPI/rating).
- **Ablation (`m3_tuned`):** Added backward-compatible adapter options (`label_smoothing`, `aux_tab_loss_weight`, `text_modality_dropout`; all default to `0.0`). Configured `m3_tuned` in `configs/colab.yaml` with `freeze_layers=9`, `text_lr=1e-5`, `head_lr=1.5e-4`, `ft_d_token=32`, `ft_n_layers=1`, `d_fusion=64`, `dropout=0.35`, `weight_decay=0.05`, `label_smoothing=0.08`, `aux_tab_loss_weight=0.4`, `text_modality_dropout=0.2`, `epochs=15`, `patience=5`, `seed=42`. Parameterized `notebooks/train_m3_colab.ipynb` with `MODEL_NAME = "m3_tuned"`.
- **Ablation result & report:** `m3_tuned` reduced the `val → test` gap (`9.2 → 3.0` pts), cured overconfidence (`62.9% → 0.0%` predictions `> 0.99`), raised `Discrepant` (`0.622 → 0.708`), and achieved the highest `Leniency_Bias` (`0.719` vs `m2` `0.663`, `m1` `0.581`), though overall test Macro-F1 dipped (`0.745 → 0.725`). Finalized findings in `documents/m3_report.md`.

---

## 10. M4 Colab Execution & Hyperparameter Configuration (`m4_tabllm_lora`)

**Status:** Approved & implemented on **2026-12-26** (written in English).

- **Execution environment:** Google Colab GPU (T4+) using `configs/colab.yaml` and `notebooks/train_m4_colab.ipynb`, integrated back locally via `precomputed` (`runs/predictions/m4_val.csv`, `runs/predictions/m4_test.csv`).
- **Base model:** Open-weight `Qwen/Qwen2.5-3B-Instruct` (no HF gated access token required), loaded in 4-bit NF4 (`use_4bit=true`, `bnb_4bit_compute_dtype=float16`, `device_map={"": 0}`) with gradient checkpointing.
- **Method (TabLLM verbalizer-logit classification):** Serializes all 14 tabular features + `mentor_review_text` inside the adapter (no hardcoded decision rules, zero leakage). Extracts single-token logits for `(" A", " B", " C")` (fallback `("A", "B", "C")`) at the final prompt position and optimizes class-weighted `CrossEntropyLoss(label_smoothing=0.05)` without `GradScaler`.
- **LoRA & optimization:** `r=16`, `lora_alpha=32`, `lora_dropout=0.1` on attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), `max_length=384`, `batch_size=4`, `grad_accum_steps=4` (effective batch 16), `gradient_checkpointing=false`, `lr=1.5e-4`, `weight_decay=0.01`, `warmup_ratio=0.1`, `max_grad_norm=1.0`, `epochs=4`, `patience=2` on `val` Macro-F1, `seed=42`. Uses last-token-only `lm_head` projection, dynamic per-batch padding, and flushed per-epoch progress logging for fast Colab T4 execution.
- **Artifacts:** Saves compact PEFT adapter directory (`runs/artifacts/m4/adapter/`) and `metadata.json`.

---

## Nhật ký thay đổi (Changelog)
- **2026-12-22 22:39:** Khởi tạo file lưu lịch sử quyết định. Chốt thời điểm đánh giá (*Cuối kỳ thực tập*), phạm vi (*Đa ngành nghề*), hướng tiếp cận (*Phương án B: Tabular + NLP Mentor Review*), và danh sách 6 nguồn dataset gốc đã kiểm chứng link hoạt động.
- **2026-12-22 22:52:** Xác nhận đã tải về đầy đủ các bộ dataset gốc từ Kaggle và Hugging Face. Bổ sung bảng thông tin metadata học thuật (Tác giả, Năm công bố, Nền tảng, Giấy phép bản quyền License, Ngày truy cập `22/12/2026`) cùng định dạng trích dẫn chuẩn **IEEE, APA 7th và BibTeX** phục vụ viết báo cáo KLTN.
- **2026-12-22 23:05:** Kiểm tra thực tế toàn bộ 8 file CSV trong `datasets/raw/` và thiết lập bộ tiêu chí ghép dữ liệu chi tiết gắn trực tiếp với tên file & tên cột thực tế (bao gồm quy tắc chống trùng lặp trong thư mục `archive/` và lọc nhiễu văn bản MTurk).
- **2026-12-22 23:22:** Người dùng chính thức phê duyệt toàn bộ **6 Tiêu chí Làm sạch & Ghép Dataset**. Bắt đầu triển khai code pipeline xử lý và tạo bộ dữ liệu đích trong `datasets/processed/`.
- **2026-12-22 23:26:** Hoàn tất xây dựng & kiểm định pipeline `src/build_dataset.py` (`SEED=42`). Xuất thành công **991 hồ sơ đa phương thức sạch** (`train.csv`: 654, `val.csv`: 116, `test.csv`: 221), cân bằng trên 9 ngành nghề (108–112 mẫu/ngành) và 3 nhãn đầu ra (`End_No_Offer`: 379, `Extend_Internship`: 319, `Convert_Fulltime`: 293), kèm bảng truy vết nguồn `lineage_and_audit.csv` và tài liệu mô tả `datasets/processed/DATASET_CARD.md`.
- **2026-12-23 00:14:** Chốt danh sách **4 mô hình Đa phương thức chính** cho bảng Benchmark theo khung `1 Cổ điển + 1 Nền tảng + 2 SOTA`: `M1` (`TF-IDF + Tabular → Linear SVM`), `M2` (`BERT-base + Tabular → CatBoost`), `M3` (`DeBERTa-v3 + FT-Transformer + Gated Multimodal Unit`), và `M4` (Hướng 2B — `TabLLM: Table-to-Text Serialization + LoRA Fine-tuned LLM`). Bổ sung trích dẫn IEEE của các bài báo gốc.
- **2026-12-23 00:35:** Chốt kiến trúc **Hexagonal (driving / inbound port / outbound port / driven)** với lõi domain duy nhất, package `benchmark_candidate`, huấn luyện toàn bộ trên **Google Colab**. Phạm vi bước đầu: dựng khung (domain, ports, use case, CLI, CSV repository, contract test) và hiện thực `M1` chạy end-to-end. Chi tiết xem mục 5.
- **2026-12-25 01:06:** Added English `AGENTS.md` documenting the Hexagonal architecture, data layout (`datasets/raw/` vs `datasets/processed/`), invariants, CLI, and current gaps. Established mandatory rules for blocking `.env`/secret config access, plan-before-code approval, minimal one-line function comments, and automatic English decision logging to `DECISION_HISTORY.md` (preserving existing Vietnamese history). See Section 7.
- **2026-12-25 03:02:** Implemented M2 (`m2_bert_catboost`) adapter for local execution using frozen `bert-base-uncased` masked mean-pooled embeddings (`max_length=256`, `batch_size=32`, `device=auto`) + native CatBoost `cat_features` (`auto_class_weights="Balanced"`, `depth_grid=[4, 6]`, early stopping on `val` Macro-F1). Registered in `model_registry.py` and configured in `configs/benchmark.yaml`. See Section 8.
- **2026-12-25 19:52:** Implemented M3 (`m3_deberta_gmu`) adapter for Google Colab GPU training (`microsoft/deberta-v3-base` + FT-Transformer + GMU, differential LR, class-weighted CE, `amp="off"` default, configurable `freeze_layers`), registered in `model_registry.py`, added `configs/colab.yaml`, commented `precomputed` slot in `configs/benchmark.yaml`, added `sentencepiece`/`protobuf` to `pyproject.toml` `deep` extra, and created `notebooks/train_m3_colab.ipynb`. See Section 9.
- **2026-12-25 20:35:** Pinned `protobuf>=7.36.1` in `pyproject.toml` `deep` extra to resolve `sentencepiece` gencode/runtime mismatch on Colab (`6.33.6`), and hardened `notebooks/train_m3_colab.ipynb` to use `subprocess.run(..., check=True)` (with `--upgrade`) and fail explicitly if `m3_val.csv` or `m3_test.csv` is missing during export.
- **2026-12-25 20:41:** Fixed M3 epoch-1 non-finite loss on Colab (caused by `microsoft/deberta-v3-base` loading as `torch.float16` master weights) by casting `text_encoder.float()` after loading, setting `AdamW(..., eps=1e-6)`, and adding diagnostic fields (`epoch`, `batch`, `amp`, `text_dtype`, `logits_finite`) to the non-finite loss error message.
- **2026-12-26 01:38:** Added backward-compatible anti-overfitting and anti-dominance options (`label_smoothing`, `aux_tab_loss_weight`, `text_modality_dropout`) to `M3DebertaGmuModel`, configured `m3_tuned` ablation in `configs/colab.yaml`, added commented `m3_tuned` `precomputed` slot in `configs/benchmark.yaml`, and parameterized `notebooks/train_m3_colab.ipynb` with `MODEL_NAME = "m3_tuned"`. See Section 9.
- **2026-12-26 02:11:** Documented final `m3` / `m3_tuned` benchmark findings in `documents/m3_report.md` and implemented M4 (`m4_tabllm_lora`) adapter (`Qwen/Qwen2.5-3B-Instruct`, 4-bit QLoRA, TabLLM table-to-text serialization + verbalizer logits over A/B/C), registered in `model_registry.py`, configured in `configs/colab.yaml`, and added `notebooks/train_m4_colab.ipynb`. See Section 10.
- **2026-12-26 02:55:** Optimized M4 training speed on Colab T4 by computing `lm_head` only on the final non-pad token, switching to dynamic per-batch padding, disabling `gradient_checkpointing`, lowering `max_length=384` and `epochs=4`, and adding flushed batch/epoch progress logs. See Section 10.
