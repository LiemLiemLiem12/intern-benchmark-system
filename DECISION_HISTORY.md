# Lịch sử Lựa chọn & Quyết định Dự án (Decision History)

**Dự án:** Mô hình Học máy Chấm điểm & Đánh giá Ứng viên Thực tập (`BENCHMARK-CANDIDATE` - KLTN)  
**Cập nhật lần cuối:** 2026-12-26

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

## 7. Quy tắc Quản trị Agent & Hướng dẫn Repository (`AGENTS.md`)

**Trạng thái:** Đã duyệt & bổ sung ngày **2026-12-25** *(chuyển sang tiếng Việt ngày 2026-12-26)*.

- Tạo `AGENTS.md` tại thư mục gốc tài liệu hóa kiến trúc Hexagonal, sơ đồ thư mục, các bất biến kiến trúc/dữ liệu, ranh giới `datasets/raw/` vs `datasets/processed/`, CLI `bc`, quy trình mở rộng mô hình, và các khoảng trống tại thời điểm tạo (`M2`–`M4`, `configs/colab.yaml`, `tests/`).
- Ban hành 4 quy tắc bắt buộc cho coding agent:
  1. Tuyệt đối không đọc, ghi, tạo hoặc in `.env`, `.env.*` (kể cả `.env.example`), file chứng chỉ/bí mật, hoặc biến môi trường chứa secret; các file cấu hình dự án không nhạy cảm (`configs/*.yaml`, `pyproject.toml`) vẫn được phép dùng.
  2. Luôn trình bày kế hoạch ngắn gọn và chờ người dùng duyệt trước khi sửa bất kỳ file code, cấu hình mô hình hoặc pipeline dữ liệu nào (câu hỏi chỉ đọc/giải thích không cần xin phép trước).
  3. Giữ comment tối giản — chỉ viết docstring/comment 1 dòng nêu mục đích hàm/lớp, không viết giải thích nghiệp vụ dài dòng hay lý do chỉnh sửa trong code nguồn (áp dụng cho code mới/sửa).
  4. Tự động ghi nhận các quyết định quan trọng vào `DECISION_HISTORY.md` (cập nhật vào mục tương ứng + nối thêm dòng có timestamp vào `Nhật ký thay đổi`).

---

## 8. Thực thi M2 trên Máy Local & Cấu hình Siêu tham số (`m2_bert_catboost`)

**Trạng thái:** Đã duyệt & triển khai ngày **2026-12-25**.

- **Môi trường chạy:** M2 (`m2_bert_catboost`) chạy trực tiếp trên máy local thay vì Google Colab để thử nghiệm nhanh hơn với mô hình lai 2 giai đoạn gọn nhẹ.
- **Bộ mã hóa văn bản (Text encoder):** Đóng băng `bert-base-uncased` qua `transformers` (`AutoTokenizer` + `AutoModel`, `eval()`, `torch.no_grad()`), `max_length=256`, `batch_size=32`, masked `mean` pooling (vector 768 chiều), `device="auto"` (`cuda` nếu có, ngược lại `cpu`).
- **Hợp nhất dữ liệu bảng & bộ phân loại:** Tận dụng cơ chế xử lý biến phân loại nguyên bản của CatBoost cho 3 cột (`department`, `education_level`, `work_mode` qua `cat_features=[0, 1, 2]`), ghép với 11 cột số và 768 chiều embedding (không thêm phụ thuộc `pandas`).
- **Huấn luyện & tinh chỉnh:** `CatBoostClassifier(loss_function="MultiClass", eval_metric="TotalF1:average=Macro", auto_class_weights="Balanced", iterations=1000, learning_rate=0.05, l2_leaf_reg=3.0, early_stopping_rounds=50, random_seed=42)` với `depth_grid=[4, 6]` chọn theo `val` Macro-F1 (nếu bằng điểm thì giữ cây nông hơn).
- **Lưu trữ artifact:** Lưu `runs/artifacts/m2/model.cbm` và `metadata.json`; backbone BERT đóng băng được nạp trễ (lazy reload) từ bộ nhớ đệm Hugging Face khi suy luận.

---

## 9. Thực thi M3 trên Colab & Cấu hình Siêu tham số (`m3_deberta_gmu`)

**Trạng thái:** Đã duyệt & triển khai ngày **2026-12-25** *(kèm ablation `m3_tuned` ngày 2026-12-26)*.

- **Môi trường chạy:** M3 (`m3_deberta_gmu`) được huấn luyện trên **Google Colab (GPU T4+)** qua `configs/colab.yaml` và `notebooks/train_m3_colab.ipynb`, sau đó tích hợp về local qua adapter `precomputed` (`runs/predictions/m3_val.csv`, `runs/predictions/m3_test.csv`).
- **Nhánh văn bản:** Fine-tune đầu-cuối `microsoft/deberta-v3-base` (`max_length=256`, masked mean pooling, hỗ trợ `freeze_layers=0` có thể chỉnh để đóng băng các lớp dưới khi cần giảm overfitting).
- **Nhánh dữ liệu bảng:** `_TabularPreprocessor` chỉ fit trên `train` (chuẩn hóa biến số + lập từ vựng biến phân loại với index `0` cho giá trị chưa gặp), đưa vào mạng pre-norm FT-Transformer gọn nhẹ (`ft_d_token=64`, `ft_n_heads=4`, `ft_n_layers=2`, `ft_ff_mult=2`, đọc từ token `[CLS]`).
- **Hợp nhất & đầu phân loại:** Gated Multimodal Unit (GMU, `d_fusion=128`, `dropout=0.2`) có `LayerNorm` cho từng nhánh đầu vào và cổng sigmoid `z` cân bằng giữa biểu diễn văn bản và dữ liệu bảng trước lớp tuyến tính 3 nhãn. Ghi lại `val_mean_text_gate` mỗi epoch để phục vụ giải thích mô hình.
- **Tối ưu hóa & độ ổn định:** `CrossEntropyLoss` có trọng số lớp cân bằng, `AdamW` với tốc độ học phân tầng (`text_lr=2e-5`, `head_lr=3e-4`, `eps=1e-6`, `weight_decay=0.01`, không áp weight decay lên bias/norm), lịch cosine với `warmup_ratio=0.1`, cắt gradient (`max_grad_norm=1.0`), `batch_size=16`, `epochs=10`, dừng sớm (`patience=4`) theo `val` Macro-F1, mặc định `amp="off"`, ép kiểu `.float()` tường minh cho `text_encoder` sau khi nạp để trọng số gốc luôn là `torch.float32`, `seed=42`.
- **Phụ thuộc & artifact:** Bổ sung `sentencepiece` và `protobuf>=7.36.1` vào nhóm `deep` trong `pyproject.toml` (khớp phiên bản proto của `sentencepiece` trên Colab). Lưu `model.pt` (`state_dict`) và `metadata.json` (gồm cả `_TabularPreprocessor` đã tuần tự hóa).
- **Kết quả baseline & chẩn đoán overfitting:** Bản `m3` gốc (`freeze_layers=0`, `epochs=10`, không label smoothing) đạt `val` Macro-F1 `0.837` → `test` Macro-F1 `0.745` (`mean_max_p=0.945`, `62.9%` dự đoán tập `test` `> 0.99`), bộc lộ hiện tượng học vẹt (overfitting) nặng và nhánh văn bản lấn át nhánh bảng (`CAND_0085` và `CAND_0091` bị đoán nhầm thành `Convert_Fulltime` dù KPI/rating thấp).
- **Ablation (`m3_tuned`):** Bổ sung các tham số tương thích ngược (`label_smoothing`, `aux_tab_loss_weight`, `text_modality_dropout`; mặc định đều là `0.0`). Cấu hình `m3_tuned` trong `configs/colab.yaml` với `freeze_layers=9`, `text_lr=1e-5`, `head_lr=1.5e-4`, `ft_d_token=32`, `ft_n_layers=1`, `d_fusion=64`, `dropout=0.35`, `weight_decay=0.05`, `label_smoothing=0.08`, `aux_tab_loss_weight=0.4`, `text_modality_dropout=0.2`, `epochs=15`, `patience=5`, `seed=42`. Tham số hóa `notebooks/train_m3_colab.ipynb` với `MODEL_NAME = "m3_tuned"`.
- **Kết quả ablation & báo cáo:** `m3_tuned` kéo giảm khoảng cách `val → test` (`9.2 → 3.0` điểm), triệt tiêu tình trạng tự tin ảo (`62.9% → 0.0%` dự đoán `> 0.99`), nâng nhóm `Discrepant` (`0.622 → 0.708`) và đạt điểm `Leniency_Bias` cao nhất toàn bộ các mô hình (`0.719` so với `m2` `0.663`, `m1` `0.581`), dù Macro-F1 tổng thể trên `test` giảm nhẹ (`0.745 → 0.725`). Tổng kết chi tiết trong `documents/m3_report.md`.

---

## 10. Thực thi M4 trên Colab & Cấu hình Siêu tham số (`m4_tabllm_lora`)

**Trạng thái:** Đã duyệt & triển khai ngày **2026-12-26**.

- **Môi trường chạy:** Google Colab GPU (T4+) qua `configs/colab.yaml` và `notebooks/train_m4_colab.ipynb`, tích hợp về local qua `precomputed` (`runs/predictions/m4_val.csv`, `runs/predictions/m4_test.csv`).
- **Mô hình nền (Base model):** `Qwen/Qwen2.5-3B-Instruct` mã nguồn mở (không cần HF token xin quyền truy cập), nạp ở chế độ lượng tử hóa 4-bit NF4 (`use_4bit=true`, `bnb_4bit_compute_dtype=float16`, `device_map={"": 0}`) kèm gradient checkpointing.
- **Phương pháp (TabLLM phân loại qua verbalizer logits):** Chuyển đổi toàn bộ 14 đặc trưng bảng + `mentor_review_text` thành văn bản tiếng Anh ngay trong adapter (không nhồi luật quyết định cứng, không rò rỉ nhãn). Trích xuất logits của 3 token đơn `(" A", " B", " C")` (dự phòng `("A", "B", "C")`) tại vị trí cuối prompt và tối ưu `CrossEntropyLoss(label_smoothing=0.05)` có cân bằng trọng số lớp (không dùng `GradScaler`).
- **LoRA & tối ưu hóa:** `r=16`, `lora_alpha=32`, `lora_dropout=0.1` gắn trên các lớp chiếu attention và MLP (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), `max_length=384`, `batch_size=4`, `grad_accum_steps=4` (batch hiệu dụng = 16), `gradient_checkpointing=true` (bắt buộc bật để không tràn 16 GB VRAM trên Colab T4), `lr=1.5e-4`, `weight_decay=0.01`, `warmup_ratio=0.1`, `max_grad_norm=1.0`, `epochs=4`, `patience=2` theo `val` Macro-F1, `seed=42`. Chỉ chiếu `lm_head` trên đúng 1 token cuối cùng, kết hợp dynamic padding theo từng batch và in log tiến độ trực tiếp sau mỗi epoch.
- **Artifact:** Lưu thư mục adapter PEFT gọn nhẹ (`runs/artifacts/m4/adapter/`) và `metadata.json`.
- **Kết quả benchmark cuối cùng & báo cáo:** `m4` xếp **hạng #1 toàn cục** trên tập `test` (`N=221`) với Accuracy `0.828`, Macro-F1 `0.831` (`[0.783, 0.877]`), Weighted-F1 `0.829`, `0` lỗi đối cực (`0 <-> 2`), chênh lệch `val → test` cực thấp (`0.006`: `0.837 → 0.831`), `0.0%` dự đoán `> 0.99`, và đạt Accuracy `93.3%` (`14/15`, Macro-F1 `0.543`) trên nhóm `Late_Bloomer`. Tổng kết chi tiết trong `documents/m4_report.md`.

---

## 11. Quyết định Chọn M4 làm Mô hình Chính & Lộ trình Ablation Sạch (Flow 2 — Niêm phong Tập `test`)

**Trạng thái:** Đã chốt & rà soát chống rò rỉ tập `test` ngày **2026-12-26** — *mới chốt quy trình và lộ trình tài liệu, chưa sửa code thực thi*.

- **Mô hình được chọn:** **`m4` (`m4_tabllm_lora` — `Qwen/Qwen2.5-3B-Instruct` + 4-bit QLoRA TabLLM)** được chọn làm mô hình trung tâm để cải tiến dựa trên báo cáo đối sánh 4 trường phái (`documents/benchmark_comparison_report.md`, `documents/benchmark_comparison_simple.md`):
  - Dẫn đầu mọi chỉ số tổng thể trên `test`: Accuracy `0.828`, Macro-F1 `0.831 [0.783, 0.877]`, Weighted-F1 `0.829`, `0` lỗi đối cực (`0 <-> 2`).
  - Hiệu chỉnh xác suất (calibration) tốt nhất (`ECE=0.049`, `Brier=0.257`, `NLL=0.435`, `0.0% > 0.99`) và độ chênh `val → test` nhỏ nhất (`0.006`).
  - Vượt trội ở nhóm khó `Late_Bloomer` (`14/15 = 93.3%` Accuracy, Macro-F1 `0.543`); thắng có ý nghĩa thống kê trước `m3` (`p=0.0054`) và `m3_tuned` (`p=0.0007`), tuy chưa tách biệt thống kê hoàn toàn khỏi `m2` (`p=0.7283`) và `m1` (`p=0.7877`) do cỡ mẫu `test` nhỏ (`N=221`).
- **Quy trình thực nghiệm bắt buộc — Flow 2 (2 Pha niêm phong tập `test`):**
  - **Pha 1 (Thử nghiệm & chọn lọc — chỉ mở `train`/`val`):** mọi lượt cải tiến (`M4-V1..M4-V5`) chỉ thay đổi **1 nhóm yếu tố/lượt**, chỉ đánh giá và ra quyết định `Giữ / Loại bỏ` trên `val` (`N=116`, theo dõi `Macro-F1` kèm `NLL`, `Brier`, `ECE` và confusion matrix). Notebook Colab có thể xuất sẵn file `*_test.csv` để khỏi chạy lại GPU, nhưng **tuyệt đối không chấm `--split test`** ở Pha 1. Tuyệt đối không đọc `pairing_profile`/`nine_box_category` khi train.
  - **Pha 2 (Mở khóa `test` đúng 1 lần duy nhất):** sau khi chốt xong cấu hình tốt nhất ở Pha 1 (cam kết không quay lại sửa mô hình), chạy một lệnh `bc benchmark --models ... --split test` để xuất trọn vẹn bảng Ablation cuối cùng cho báo cáo KLTN.
- **Kết quả thanh lọc các hạng mục bị nhiễm `test` / ngoài phạm vi `M4` (đối chiếu độc lập trên `train` + `val`):**
  - **Loại bỏ khỏi Ablation ML:**
    - `A1` (*Policy / Rule Guard*): trên `val`, `m4` đã tuân thủ đúng quy chế `47/47` mẫu (`10` mẫu `att < 60%`, `37` mẫu `60–75%`, `0` lỗi); ý tưởng trước đây xuất phát từ ca `CAND_0113` ở `test`. *(Chỉ giữ như quy tắc nghiệp vụ minh bạch ở tầng UI/App nếu triển khai Demo.)*
    - `A3` (*Calibrated Ensemble `m2 + m4`* & bản nháp `A3_raw`): xuất phát từ phép trộn hậu kiểm `50/50` trên `test` và giả định `m4` yếu ở `Strict_Bias` (thực tế trên `val`, `m4` đúng `8/8` ở `Strict_Bias`); đồng thời `m2` đã early-stop trên `val` (`0.8975` vs `0.837`) gây lệch khi dò trọng số và nằm ngoài phạm vi cải tiến bản thân `m4`.
    - `B3` (*Few-Shot Anchor Examples*): rủi ro cherry-picking theo lỗi `test` và tăng độ dài prompt dễ vượt `max_length=384` trên T4.
    - `C4` (*Scale-up `Qwen2.5-7B`*): động cơ cũ dựa trên `p-value` của `test` và vượt giới hạn 16 GB VRAM Colab T4 *(chuyển sang mục Hướng phát triển)*.
    - Chi tiết nhắc từ đơn lẻ `"Unfortunately"` trong `B2`: xuất phát từ `CAND_0127` ở `test`, không hề xuất hiện trong `19` ca lỗi `val` của `m4`.
  - **Tách riêng sang tính năng Demo:** `B4` (*Self-Explanation XAI*) không thay đổi xác suất/điểm benchmark.
- **3 quy luật lỗi thật sự ghi nhận độc lập trên `val` (`N=116`, `CM = [[39, 7, 0], [4, 30, 4], [0, 4, 28]]`, `19` ca sai):**
  1. `7/7` lỗi của lớp `0` đều là nới tay `True 0 → Pred 1` (dù `tasks_completed_3m` chỉ `1–6`, `job_involvement=1–2`).
  2. `4/4` lỗi `True 1 → Pred 2` có `KPI` trung bình (`61.5–68.2`) kèm nhận xét tròn vai thường quy; thêm `2` lỗi `Leniency_Bias` (`CAND_0280`, `CAND_0286`) có `mentor_rating = 4.96–5.0` lệch hẳn với `KPI ≈ 70–72` và `attendance ≈ 65–67%`.
  3. `19/19` lỗi đều nằm ở biên lân cận (`0 ↔ 1` hoặc `1 ↔ 2`), `0` lỗi đối cực `0 ↔ 2`.
- **Lộ trình cải tiến `M4` đã làm sạch (100% từ `train` + `val`):**
  - **`M4-V1` (Local CPU) — Hiệu chỉnh Class-Prior có chính quy hóa (`l2_reg = 0.002`):** *(Đã hoàn tất Pha 1 ngày 2026-12-26 — **Giữ**)* cài đặt adapter `class_prior_calibration` (`m4_v1`), tìm được `weights = [2.6, 1.2, 1.0]` ổn định qua 5-fold CV trong `val`. Trên `val` (`N=116`): Acc `0.836 → 0.845`, Macro-F1 `0.837 → 0.846` (CV `0.848`), NLL `0.390 → 0.367` (CV `0.370`), Brier `0.230 → 0.221`, ECE `0.056 → 0.055`, tăng F1 cả 3 lớp (`[0.879, 0.769, 0.889]`), `0` lỗi đối cực. Tập `test` vẫn niêm phong.
  - **`M4-V2` (Colab GPU) — Tóm tắt đặc trưng định lượng chuẩn hóa từ `train` (`Quantitative Feature Hints`):** *(Đã hoàn tất Pha 1 ngày 2026-12-26 — **Giữ làm mốc nền mới**)* trên nền `7` lớp `r=16` (`include_feature_hints=true`), `val` (`N=116`): Acc `0.836 → 0.862`, Macro-F1 `0.837 → 0.862` (`[0.796, 0.923]`), `F1=[0.899, 0.795, 0.892]`, NLL `0.390 → 0.352`, Brier `0.230 → 0.204`, ECE `0.056 → 0.045`, `Discrepant` MF1 `0.921`, `Late_Bloomer` `4/4` (`100%`), `0` lỗi đối cực. `Leniency_Bias` giữ `9/11` nhưng `p(class 1)` tăng rõ (`CAND_0280`: `0.239 → 0.462`, `CAND_0286`: `0.218 → 0.310`). File `m4_v2_test.csv` vẫn niêm phong chờ Pha 2.
  - **`M4-V3` (Colab GPU) — Rubric Prompt tổng quát theo 2 trục Hiệu suất × Tiềm năng *(xây trên `M4-V2`, đã khử `test`)*:** *(Đã hoàn tất Pha 1 ngày 2026-12-26 — **Loại bỏ**)* `val` (`N=116`): Acc `0.862 → 0.836`, Macro-F1 `0.862 → 0.831`, `F1=[0.884, 0.743, 0.866]`, NLL `0.352 → 0.476` (`+0.124`), Brier `0.204 → 0.263`, ECE `0.045 → 0.079`, `Discrepant` MF1 `0.921 → 0.882`, `Late_Bloomer` `4/4 → 3/4`, phát sinh `1` lỗi đối cực (`CAND_0311`: `2 → 0`). Câu rubric làm phân cực xác suất (bóp lớp `1`: `mean_prob 0.350 → 0.289`, kéo quá tay sang lớp `0`). Giữ **`M4-V2`** làm mốc nền cho `M4-V4`. File `m4_v3_test.csv` vẫn niêm phong.
  - **`M4-V4` (Colab GPU) — Focal Loss (`gamma = 1.5`, nền `M4-V2`):** *(Đã hoàn tất Pha 1 ngày 2026-12-27 — **Loại bỏ**)* `val` (`N=116`): Acc `0.862 → 0.836`, Macro-F1 `0.862 → 0.837`, `F1=[0.867, 0.753, 0.892]`, NLL `0.352 → 0.359`, Brier `0.204 → 0.221`, **ECE `0.045 → 0.024`** *(thấp nhất Pha 1)*, `Discrepant` MF1 `0.921 → 0.882`, `Late_Bloomer` `4/4 → 3/4`, `0` lỗi đối cực. Dồn gradient vào biên nhiễu làm lật `5` ca sát ngưỡng `0.5` (`CAND_0258`, `0269`, `0270`, `0307`, `0310`). Giữ **`M4-V2`** làm cấu hình thắng Pha 1. File `m4_v4_test.csv` vẫn niêm phong.
  - **`M4-V5a` (Colab GPU) — Attention-only LoRA (`q/k/v/o_proj`, `r=8`, `alpha=16`):** *(Đã chạy ngày 2026-12-26 — **Loại bỏ**)* `3.69M` tham số, `~339s/epoch` (nhanh hơn `~22%`), nhưng best epoch 3 chỉ đạt `val` MF1 `0.7262` (sau `load()` là `0.688`, Acc `0.698` — giảm `-0.111` đến `-0.149` so với `m4` gốc `0.837`). Quay lại nền `m4` gốc (`7` lớp `r=16`) cho `M4-V2`. Đồng thời phát hiện & vá lỗi lệch `dtype` trong `M4TabLlmLoraModel.load()` (thiếu `use_cache=False` và `prepare_model_for_kbit_training(..., use_gradient_checkpointing=False)`).
  - **`M4-V5b` (Colab GPU) — Multi-Seed Ensemble (`42, 123, 2026` trên nền `M4-V2`):** *(Đã hoàn tất Pha 1 ngày 2026-12-28 — **Giữ**)* cả 3/3 seed đều vượt xa `m4` gốc (`0.837`) trên `val` (`N=116`): `s42=0.862`, `s123=0.869`, `s2026=0.861` → **`mean ± std = 0.8641 ± 0.0042` MF1**, `0.8649 ± 0.0050` Acc, `0` lỗi đối cực. Bản ensemble đều 3 seed (`m4_v5b`): Acc `0.853`, MF1 `0.852`, **NLL `0.3521`** *(tốt nhất)*, Brier `0.2045`, **ECE `0.0432`** *(thấp hơn cả 3 seed)*, xác suất trung bình `[0.381, 0.328, 0.291]` khớp sát phân phối thật `[0.397, 0.328, 0.276]`. Toàn bộ `*_test.csv` vẫn niêm phong chờ Pha 2.
- **Thứ tự triển khai:** `M4-V1` (Local CPU) → **`M4-V5a`** (Colab) → `M4-V2` (Colab) → `M4-V3` (Colab) → `M4-V4` (Colab) → `M4-V5b` (Colab) → **Pha 2: chấm `test` 1 lần duy nhất**.

---

## 12. Chuẩn hóa Schema sang Bộ Hybrid Bất biến Thời gian (`feat/hybrid-monthly-schema`)

**Trạng thái:** Đã duyệt & triển khai bước dữ liệu/domain/local validation ngày **2026-12-31** *(chờ chạy lại `M3`/`M4` trên Colab GPU)*.

- **Động cơ:** Loại bỏ 3 đặc trưng bị khóa cứng ở khung 3 tháng (`tasks_completed_3m`, `sick_days_3m`, `training_hours_3m`) để hệ thống vận hành linh hoạt ở nhiều mốc thời gian đánh giá khác nhau.
- **Chiến lược nhánh:** Thực hiện trên nhánh git mới `feat/hybrid-monthly-schema` để bảo toàn nguyên vẹn dữ liệu `3m` và kết quả Pha 2 trên `main`.
- **Công thức quy đổi trực tiếp từ nguồn năm thô *(đã loại bỏ hoàn toàn bước trung gian `*_3m`, `round(...)` trung gian và hệ số `/ 3.5`)*:**
  - Bảo toàn 100% 991 cặp ghép (`source_*_id`, `SEED=42`, `split`, `decision_label`, `pairing_profile`). Riêng `readiness_score` chỉ lệch tối đa `0.0200` do bỏ làm tròn `0.1` của `training_hours_3m` (`0.0875 * raw_training_hours`).
  - Quy chiếu năm: `ANNUAL_WEEKS = 52.0`, `ANNUAL_WORK_DAYS = 260.0`; giữ `intern_hrs` khớp nhất quán với cột `work_hours_per_week`.
  - `tasks_per_month = round(Projects_Handled / 12.0, 2)` (miền `0.00 – 4.08`, TB `1.95`, `16` mẫu bằng `0`, `train corr = +0.259`).
  - `sick_day_rate_pct = round(100.0 * Sick_Days / 260.0, 2)` (miền `0.00 – 5.38%`, TB `2.30%`, `67` mẫu bằng `0`, `train corr = -0.041`).
  - `training_time_ratio_pct = round(100.0 * Training_Hours / (intern_hrs * 52.0), 2)` (miền `0.00 – 7.61%`, TB `2.83%`, `8` mẫu bằng `0`, `train corr = +0.518`).
  - Ngưỡng lọc `select_extended_record` chuyển sang trực tiếp `raw_sick_days >= 6` / `<= 12` (tương đương chính xác bộ lọc cũ).
  - Lưu 3 cột gốc năm (`raw_projects_handled`, `raw_sick_days`, `raw_training_hours`) vào `lineage_and_audit.csv` chỉ để truy vết đối chiếu (không dùng làm feature).
- **Cập nhật mã nguồn:** `src/build_dataset.py`, `domain/model/feature_schema.py`, `domain/model/candidate.py`, `adapters/driven/models/m4_tabllm_lora.py` (cập nhật 3 dòng serialize và bỏ cụm `"end-of-internship"` ở câu mở đầu), và `datasets/processed/DATASET_CARD.md`.
- **Kiểm chứng trên `val` (`N=116`, chưa chấm `test`):**
  - Bản Hybrid **trực tiếp từ raw** *(chốt hiện tại)*:
    - `m1` (`m1_tfidf_svm`): Macro-F1 `0.7455` (`+0.0153` vs `3m` `0.7302`, `best_c=1.0`, Acc `0.767`, CI `[0.668, 0.817]`).
    - `m2` (`m2_bert_catboost`): Macro-F1 `0.8791` (`-0.0184` vs `3m` `0.8975`, `best_depth=4`, `best_iteration=27`, Acc `0.879`, CI `[0.817, 0.931]`).
  - *(Tham chiếu bản chuyển qua `*_3m` trước đó: `m1` `0.7517`, `m2` `0.8846`.)*
- **Bước tiếp theo:** Chạy lại `M4` (`m4_v2` / 3 seed `m4_v5b`) và `M3` (nếu đồng bộ cả 4 mô hình) trên Google Colab GPU với schema mới, đánh giá `val`, rồi mới chấm `test`.

---

## Nhật ký thay đổi (Changelog)
- **2026-12-22 22:39:** Khởi tạo file lưu lịch sử quyết định. Chốt thời điểm đánh giá (*Cuối kỳ thực tập*), phạm vi (*Đa ngành nghề*), hướng tiếp cận (*Phương án B: Tabular + NLP Mentor Review*), và danh sách 6 nguồn dataset gốc đã kiểm chứng link hoạt động.
- **2026-12-22 22:52:** Xác nhận đã tải về đầy đủ các bộ dataset gốc từ Kaggle và Hugging Face. Bổ sung bảng thông tin metadata học thuật (Tác giả, Năm công bố, Nền tảng, Giấy phép bản quyền License, Ngày truy cập `22/12/2026`) cùng định dạng trích dẫn chuẩn **IEEE, APA 7th và BibTeX** phục vụ viết báo cáo KLTN.
- **2026-12-22 23:05:** Kiểm tra thực tế toàn bộ 8 file CSV trong `datasets/raw/` và thiết lập bộ tiêu chí ghép dữ liệu chi tiết gắn trực tiếp với tên file & tên cột thực tế (bao gồm quy tắc chống trùng lặp trong thư mục `archive/` và lọc nhiễu văn bản MTurk).
- **2026-12-22 23:22:** Người dùng chính thức phê duyệt toàn bộ **6 Tiêu chí Làm sạch & Ghép Dataset**. Bắt đầu triển khai code pipeline xử lý và tạo bộ dữ liệu đích trong `datasets/processed/`.
- **2026-12-22 23:26:** Hoàn tất xây dựng & kiểm định pipeline `src/build_dataset.py` (`SEED=42`). Xuất thành công **991 hồ sơ đa phương thức sạch** (`train.csv`: 654, `val.csv`: 116, `test.csv`: 221), cân bằng trên 9 ngành nghề (108–112 mẫu/ngành) và 3 nhãn đầu ra (`End_No_Offer`: 379, `Extend_Internship`: 319, `Convert_Fulltime`: 293), kèm bảng truy vết nguồn `lineage_and_audit.csv` và tài liệu mô tả `datasets/processed/DATASET_CARD.md`.
- **2026-12-23 00:14:** Chốt danh sách **4 mô hình Đa phương thức chính** cho bảng Benchmark theo khung `1 Cổ điển + 1 Nền tảng + 2 SOTA`: `M1` (`TF-IDF + Tabular → Linear SVM`), `M2` (`BERT-base + Tabular → CatBoost`), `M3` (`DeBERTa-v3 + FT-Transformer + Gated Multimodal Unit`), và `M4` (Hướng 2B — `TabLLM: Table-to-Text Serialization + LoRA Fine-tuned LLM`). Bổ sung trích dẫn IEEE của các bài báo gốc.
- **2026-12-23 00:35:** Chốt kiến trúc **Hexagonal (driving / inbound port / outbound port / driven)** với lõi domain duy nhất, package `benchmark_candidate`, huấn luyện toàn bộ trên **Google Colab**. Phạm vi bước đầu: dựng khung (domain, ports, use case, CLI, CSV repository, contract test) và hiện thực `M1` chạy end-to-end. Chi tiết xem mục 5.
- **2026-12-25 01:06:** Bổ sung file `AGENTS.md` mô tả kiến trúc Hexagonal, ranh giới dữ liệu (`datasets/raw/` vs `datasets/processed/`), các bất biến kiến trúc, CLI `bc` và các phần chưa làm. Thiết lập quy tắc bắt buộc về bảo mật `.env`/secret, lập kế hoạch trước khi sửa code, comment 1 dòng tối giản và tự động ghi log quyết định vào `DECISION_HISTORY.md`. Xem Mục 7.
- **2026-12-25 03:02:** Triển khai adapter M2 (`m2_bert_catboost`) chạy local dùng embedding `bert-base-uncased` đóng băng với masked mean pooling (`max_length=256`, `batch_size=32`, `device=auto`) kết hợp `cat_features` nguyên bản của CatBoost (`auto_class_weights="Balanced"`, `depth_grid=[4, 6]`, dừng sớm theo `val` Macro-F1). Đăng ký vào `model_registry.py` và cấu hình trong `configs/benchmark.yaml`. Xem Mục 8.
- **2026-12-25 19:52:** Triển khai adapter M3 (`m3_deberta_gmu`) để huấn luyện trên GPU Google Colab (`microsoft/deberta-v3-base` + FT-Transformer + GMU, tốc độ học phân tầng, CE cân bằng lớp, mặc định `amp="off"`, hỗ trợ `freeze_layers`), đăng ký vào `model_registry.py`, tạo `configs/colab.yaml`, thêm sẵn slot `precomputed` ở dạng comment trong `configs/benchmark.yaml`, bổ sung `sentencepiece`/`protobuf` vào nhóm `deep` trong `pyproject.toml`, và tạo `notebooks/train_m3_colab.ipynb`. Xem Mục 9.
- **2026-12-25 20:35:** Ghim phiên bản `protobuf>=7.36.1` trong nhóm `deep` của `pyproject.toml` để xử lý lỗi lệch phiên bản gencode/runtime của `sentencepiece` trên Colab (`6.33.6`), đồng thời siết chặt `notebooks/train_m3_colab.ipynb` dùng `subprocess` kiểm tra mã thoát và báo lỗi rõ nếu thiếu `m3_val.csv` hoặc `m3_test.csv` khi xuất kết quả.
- **2026-12-25 20:41:** Sửa lỗi loss `NaN` ở epoch 1 của M3 trên Colab (do `microsoft/deberta-v3-base` nạp trọng số gốc ở `torch.float16`) bằng cách ép `text_encoder.float()` ngay sau khi nạp, đặt `AdamW(..., eps=1e-6)`, và bổ sung thông tin chẩn đoán (`epoch`, `batch`, `amp`, `text_dtype`, `logits_finite`) vào thông báo lỗi.
- **2026-12-26 01:38:** Bổ sung các tùy chọn chống overfitting và chống lấn át nhánh văn bản tương thích ngược (`label_smoothing`, `aux_tab_loss_weight`, `text_modality_dropout`) vào `M3DebertaGmuModel`, cấu hình bản ablation `m3_tuned` trong `configs/colab.yaml`, thêm slot `m3_tuned` vào `configs/benchmark.yaml`, và tham số hóa `notebooks/train_m3_colab.ipynb` với `MODEL_NAME = "m3_tuned"`. Xem Mục 9.
- **2026-12-26 02:11:** Tổng kết kết quả thực nghiệm `m3` / `m3_tuned` vào `documents/m3_report.md` và triển khai adapter M4 (`m4_tabllm_lora`: `Qwen/Qwen2.5-3B-Instruct`, 4-bit QLoRA, tuần tự hóa bảng thành văn bản theo TabLLM + verbalizer logits trên 3 nhãn A/B/C), đăng ký vào `model_registry.py`, cấu hình trong `configs/colab.yaml`, và tạo `notebooks/train_m4_colab.ipynb`. Xem Mục 10.
- **2026-12-26 02:55:** Tối ưu tốc độ huấn luyện M4 trên Colab T4 bằng cách chỉ tính `lm_head` tại vị trí token không-padding cuối cùng, chuyển sang dynamic padding theo từng batch, tắt thử `gradient_checkpointing`, giảm `max_length=384` và `epochs=4`, đồng thời bổ sung log tiến độ trực tiếp theo batch/epoch. Xem Mục 10.
- **2026-12-26 12:10:** Bật lại `gradient_checkpointing=true` cho `m4` trong `configs/colab.yaml` để khớp với lượt chạy thành công trên Colab T4 (tắt gây tràn 16 GB VRAM) và kích hoạt `m4` (`precomputed`) trong `configs/benchmark.yaml`.
- **2026-12-26 12:15:** Hoàn tất đánh giá toàn bộ 4 trường phái (`m1`, `m2`, `m3`, `m3_tuned`, `m4`) và viết báo cáo `documents/m4_report.md`. `m4` dẫn đầu toàn cục với Macro-F1 `0.831 [0.783, 0.877]`, chênh lệch `val → test` chỉ `0.006`, `0` lỗi đối cực và đạt `93.3%` độ chính xác trên nhóm `Late_Bloomer`. Xem Mục 10.
- **2026-12-26 14:08:** Bổ sung 2 báo cáo đối sánh tổng hợp (`documents/benchmark_comparison_report.md`, `documents/benchmark_comparison_simple.md`) và chính thức ghi nhận quyết định chọn `m4` (`m4_tabllm_lora`) làm mô hình chính để cải tiến tiếp cùng lộ trình ablation theo từng giai đoạn (`A1–A3`, `B1–B4`, `C1–C4`) — mới dừng ở mức lưu tài liệu, chưa thay đổi code. Xem Mục 11.
- **2026-12-26 14:10:** Chuyển toàn bộ các mục tiếng Anh (Mục 7–11 và các dòng Changelog từ 2026-12-25) trong `DECISION_HISTORY.md` sang tiếng Việt để đồng nhất ngôn ngữ toàn file theo yêu cầu người dùng.
- **2026-12-26 14:38:** Chốt quy trình thực nghiệm **Flow 2 (2 Pha niêm phong tập `test`)** để chống rò rỉ/overfit tập `test`. Rà soát độc lập trên `train` + `val` (`N=116`), loại bỏ các hạng mục nhiễm `test` / ngoài phạm vi (`A1`, `A3`/`A3_raw`, `B3`, `C4`, chi tiết `"Unfortunately"` trong `B2`), tách `B4` sang tính năng Demo, và chuẩn hóa lộ trình cải tiến sạch `M4-V1` → `M4-V5` trong `DECISION_HISTORY.md` và `documents/m4_report.md`. Xem Mục 11.
- **2026-12-26 15:00:** Triển khai & đánh giá Pha 1 **`M4-V1`** (`class_prior_calibration`, `l2_reg=0.002`) hoàn toàn trên `val` (niêm phong `test`). Thêm adapter `class_prior_calibration.py`, đăng ký vào `model_registry.py` và cấu hình `m4_v1` trong `configs/benchmark.yaml`. Kết quả `val`: `weights=[2.6, 1.2, 1.0]`, Macro-F1 `0.837 → 0.846` (5-fold CV `0.848`), NLL `0.390 → 0.367` (CV `0.370`), Brier `0.230 → 0.221`, ECE `0.056 → 0.055`, tăng F1 cả 3 lớp (`[0.879, 0.769, 0.889]`). Quyết định: **Giữ**; cập nhật `documents/m4_report.md` Mục 5.2, 5.3, 5.5. Xem Mục 11.
- **2026-12-26 15:14:** Cài đặt **`M4-V2`** (`include_feature_hints=true`, tương thích ngược mặc định `False`) trong `m4_tabllm_lora.py`, thêm cấu hình `m4_v2` vào `configs/colab.yaml`, slot comment vào `configs/benchmark.yaml`, và cập nhật `notebooks/train_m4_colab.ipynb` theo đúng Flow 2 (`MODEL_NAME="m4_v2"`, chỉ chấm `--split val` và xuất thầm `m4_v2_test.csv` không tính điểm `test`). Sẵn sàng chạy trên Colab GPU. Xem Mục 11.
- **2026-12-26 15:27:** Tách `M4-V5` thành **`M4-V5a`** (Attention-only LoRA `q/k/v/o_proj`, `r=8`, `alpha=16`, giữ nguyên prompt gốc `include_feature_hints=false`) và **`M4-V5b`** (Multi-Seed 3 seed cuối Pha 1). Đưa `m4_v5a` lên chạy trước `m4_v2` để kiểm chứng tốc độ và chất lượng `val`; cập nhật `configs/colab.yaml`, `configs/benchmark.yaml`, `notebooks/train_m4_colab.ipynb`, `documents/m4_report.md` và `DECISION_HISTORY.md`. Xem Mục 11.
- **2026-12-26 16:05:** Đánh giá Pha 1 **`M4-V5a`** trên Colab T4 (`3.69M` tham số, `1401.1s` ≈ `23.4` phút, `~339s/epoch`, nhanh hơn `~22%`): best epoch 3 đạt `val` MF1 `0.7262`, sau `load()` là `0.688` (Acc `0.698`) → **Loại bỏ (`[-]`)** do underfit nặng khi bỏ các lớp MLP (`gate/up/down_proj`). Đồng thời vá lỗi lệch `dtype` khi `load()` trong `m4_tabllm_lora.py` (`use_cache=False` + `prepare_model_for_kbit_training(..., use_gradient_checkpointing=False)` trên CUDA 4-bit) để khớp 100% với `fit()`. Đổi `MODEL_NAME = "m4_v2"` trong `notebooks/train_m4_colab.ipynb` (nền `7` lớp `r=16`) và cập nhật `documents/m4_report.md`. Xem Mục 11.
- **2026-12-26 17:01:** Đánh giá Pha 1 **`M4-V2`** (`include_feature_hints=true`, nền `7` lớp `r=16`) hoàn toàn trên `val` (`N=116`, niêm phong `m4_v2_test.csv`): Acc `0.836 → 0.862`, Macro-F1 `0.837 → 0.862` (`[0.796, 0.923]`), `F1=[0.899, 0.795, 0.892]`, NLL `0.390 → 0.352`, Brier `0.230 → 0.204`, ECE `0.056 → 0.045`, `Discrepant` MF1 `0.921`, `Late_Bloomer` `4/4`, `0` lỗi đối cực. Quyết định: **Giữ (`[x]`)** làm mốc nền mới cho `M4-V3` và `M4-V4`; cập nhật `documents/m4_report.md` Mục 5.2, 5.3, 5.5. Xem Mục 11.
- **2026-12-26 17:29:** Cài đặt **`M4-V3`** (`include_rubric=true` xây trên nền `M4-V2`, tương thích ngược mặc định `False`) trong `m4_tabllm_lora.py`, thêm cấu hình `m4_v3` vào `configs/colab.yaml` (nâng `max_length=448` do prompt dài nhất `~297` từ / ước `~400` token để không cắt mất đuôi verbalizer), mở comment `m4_v2` & thêm slot `m4_v3` vào `configs/benchmark.yaml`, đổi `MODEL_NAME="m4_v3"` trong `notebooks/train_m4_colab.ipynb` và cập nhật `documents/m4_report.md`. Sẵn sàng chạy trên Colab GPU. Xem Mục 11.
- **2026-12-26 21:51:** Đánh giá Pha 1 **`M4-V3`** (`include_rubric=true` trên nền `M4-V2`) hoàn toàn trên `val` (`N=116`, niêm phong `m4_v3_test.csv`): Acc `0.862 → 0.836`, Macro-F1 `0.862 → 0.831`, NLL `0.352 → 0.476` (`+0.124`), Brier `0.204 → 0.263`, ECE `0.045 → 0.079`, `Discrepant` MF1 `0.921 → 0.882`, `Late_Bloomer` `4/4 → 3/4`, phát sinh `1` lỗi đối cực (`CAND_0311`: `2 → 0`). Quyết định: **Loại bỏ (`[-]`)**, giữ **`M4-V2`** làm nền cho `M4-V4`; cập nhật `documents/m4_report.md` Mục 5.2, 5.3, 5.5. Xem Mục 11.
- **2026-12-26 22:06:** Cài đặt **`M4-V4`** (`focal_gamma=1.5` trên nền `M4-V2`, tương thích ngược mặc định `0.0`) trong `m4_tabllm_lora.py`, thêm cấu hình `m4_v4` vào `configs/colab.yaml`, slot comment vào `configs/benchmark.yaml`, đổi `MODEL_NAME="m4_v4"` và chuyển ô xuất `test` âm thầm sang subprocess trong `notebooks/train_m4_colab.ipynb`. Sẵn sàng chạy trên Colab GPU. Xem Mục 11.
- **2026-12-27 14:19:** Đánh giá Pha 1 **`M4-V4`** (`focal_gamma=1.5` trên nền `M4-V2`) hoàn toàn trên `val` (`N=116`, niêm phong `m4_v4_test.csv`): Acc `0.862 → 0.836`, Macro-F1 `0.862 → 0.837`, NLL `0.352 → 0.359`, Brier `0.204 → 0.221`, ECE `0.045 → 0.024` (thấp nhất Pha 1), `Discrepant` MF1 `0.921 → 0.882`, `Late_Bloomer` `4/4 → 3/4`, `0` lỗi đối cực. Quyết định: **Loại bỏ (`[-]`)**, giữ **`M4-V2`** làm cấu hình thắng Pha 1; cập nhật `documents/m4_report.md` Mục 5.2, 5.3, 5.5. Xem Mục 11.
- **2026-12-27 21:45:** Chuẩn bị **`M4-V5b`** (Multi-Seed Ensemble 3 seed trên nền `M4-V2`): thêm adapter `probability_ensemble.py`, đăng ký vào `model_registry.py`, thêm `m4_v2_s123` (`seed=123`) và `m4_v2_s2026` (`seed=2026`) vào `configs/colab.yaml`, slot comment vào `configs/benchmark.yaml`, và cập nhật `notebooks/train_m4_colab.ipynb` chạy vòng lặp cả 2 seed (Flow 2, xuất gói `m4_v5b_exports.zip`). Sẵn sàng chạy trên Colab GPU. Xem Mục 11.
- **2026-12-28 23:59:** Đánh giá Pha 1 **`M4-V5b`** (`3` seed `42, 123, 2026` trên nền `M4-V2`) hoàn toàn trên `val` (`N=116`, niêm phong toàn bộ `*_test.csv`): từng seed đạt MF1 `0.862 / 0.869 / 0.861` (**`mean ± std = 0.8641 ± 0.0042`**, Acc `0.8649 ± 0.0050`, `0` lỗi đối cực) — chứng minh mức tăng của `M4-V2` so với `m4` (`0.837`) rất vững chắc. Ensemble đều 3 seed (`m4_v5b`): Acc `0.853`, MF1 `0.852`, **NLL `0.3521`**, Brier `0.2045`, **ECE `0.0432`** (tốt nhất toàn Pha 1 cho `M4-V2`). Quyết định: **Giữ (`[x]`)**; cập nhật `documents/m4_report.md` Mục 5.2, 5.3, 5.5. Sẵn sàng khóa sổ Pha 1 & mở khóa Pha 2. Xem Mục 11.
- **2026-12-29 00:50:** Khóa sổ Pha 1 và hoàn tất **Pha 2 (mở khóa `--split test` đúng 1 lần duy nhất)** cho toàn bộ 8 cấu hình `m4, m4_v1, m4_v2, m4_v2_s123, m4_v2_s2026, m4_v3, m4_v4, m4_v5b` (`N=221`, cam kết không quay lại chỉnh theo `test`). Kết quả trung thực: `m4` gốc giữ #1 tổng thể (`MF1=0.831 [0.783, 0.877]`, `0` lỗi đối cực, `Late_Bloomer=14/15`), không khác biệt thống kê với `m4_v1` (`0.825`, `p=1.000`, **NLL `0.404` & Brier `0.242` tốt nhất**), `m4_v5b` (`0.824`, `p=1.000`, **`Consistent=0.845` tốt nhất, `Leniency=0.761`, sửa `3/9` ca lỗi chung gồm `CAND_0113`**) hay `m4_v2` (`0.820`, `p=0.824`). `m4_v4` đạt **ECE `0.042` tốt nhất**; `m4_v3` bị loại đúng từ Pha 1 (`0.798`). Phát hiện chính: đánh đổi `Feature Hints` (tăng mạnh `Consistent`/`Leniency`/ngưỡng cứng) vs nhóm thiểu số `Late_Bloomer` (chiếm `6.8%` `test` vs `3.4%` `val`). Cập nhật trọn vẹn Bảng 5.4 và phân tích trong `documents/m4_report.md`. Xem Mục 11.
- **2026-12-31 01:02:** Tạo nhánh git `feat/hybrid-monthly-schema` và chuẩn hóa 3 cột `_3m` sang bộ **Hybrid bất biến thời gian** (`tasks_per_month`, `sick_day_rate_pct`, `training_time_ratio_pct`) trong `src/build_dataset.py`, `feature_schema.py`, `candidate.py`, `m4_tabllm_lora.py` (bỏ cụm `"end-of-internship"` trong prompt) và `DATASET_CARD.md`. Kiểm định 991 dòng khớp 1-1 với bản cũ (`lineage_and_audit.csv` giữ 3 cột `_3m` gốc để đối chiếu). Kiểm chứng trên `val` (`N=116`): `m1` `0.7302 → 0.7517` (`+0.0215`), `m2` `0.8975 → 0.8846` (`-0.0128`). Chờ chạy lại `M4` (và `M3` nếu cần) trên Colab GPU. Xem Mục 12.
- **2026-12-31 01:17:** Loại bỏ hoàn toàn bước chuẩn hóa kép qua `*_3m` trong `src/build_dataset.py`: tính thẳng `tasks_per_month = Projects_Handled / 12.0`, `sick_day_rate_pct = 100 * Sick_Days / 260.0`, `training_time_ratio_pct = 100 * Training_Hours / (intern_hrs * 52.0)`; chuyển bộ lọc sang `raw_sick_days >= 6 / <= 12`, `readiness_score` dùng `0.0875 * raw_training_hours` (max diff `0.0200`), và lưu 3 cột nguồn `raw_*` vào `lineage_and_audit.csv`. Kiểm chứng không còn tham chiếu `*_3m` trong `src/`, `configs/`, `notebooks/`; 991 cặp ghép khớp 100% với `HEAD`. Kết quả `val` (`N=116`): `m1` `0.7455`, `m2` `0.8791`. Xem Mục 12.
