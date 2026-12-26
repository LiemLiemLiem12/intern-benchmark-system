# Tổng kết So sánh 4 Mô hình Benchmark (Phiên bản dễ hiểu cho dân Software)

Tài liệu này giải thích kết quả so sánh 4 mô hình đánh giá thực tập sinh (`m1` – `m4`, kèm bản chỉnh sửa `m3_tuned`) theo cách dễ đọc cho sinh viên Software Engineering — không nặng toán học, tập trung vào **cách hoạt động, kết quả, điểm yếu và bài học khi đưa vào sản phẩm thật**.

*(Nếu cần bản đầy đủ số liệu kiểm định học thuật để dán vào chương Thực nghiệm KLTN, xem [`benchmark_comparison_report.md`](benchmark_comparison_report.md).)*

---

## 1. Hiểu nhanh bài toán & 4 mô hình

**Input:** Mỗi thực tập sinh có **14 cột số/chữ** (giờ làm, KPI, chuyên cần, điểm mentor, phòng ban, ...) + **1 đoạn nhận xét tiếng Anh của mentor**.  
**Output:** Phân loại vào 1 trong 3 quyết định:
- `End_No_Offer` (**0**): Dừng thực tập
- `Extend_Internship` (**1**): Gia hạn thực tập *(lớp khó nhất vì nằm ở "vùng xám")*
- `Convert_Fulltime` (**2**): Nhận làm chính thức

**Dữ liệu:** `654` hồ sơ để học (`train`), `116` hồ sơ để chọn mốc dừng (`val`), `221` hồ sơ để thi cuối kỳ (`test` — chấm điểm công bằng ở đây).

| Mã | Tên gọi dễ hiểu | Kiểu hoạt động (liên tưởng tới Software) |
| :--- | :--- | :--- |
| **`m1`** | **Cổ điển** (`TF-IDF + SVM`) | Đếm từ khóa xuất hiện trong nhận xét + ghép với 14 cột số, vẽ mặt phẳng thẳng để tách 3 nhóm. Rất nhanh, đơn giản. |
| **`m2`** | **Lai 2 bước** (`BERT + CatBoost`) | Bước 1 dùng BERT đọc hiểu câu chữ thành 768 con số (giống gọi API tạo embedding). Bước 2 dùng cây quyết định (`CatBoost`, giống một loạt `if/else` tối ưu) kết hợp embedding + 14 cột số. |
| **`m3`** | **Học sâu đầu-cuối** (`DeBERTa + FT + GMU`) | Train cùng lúc cả bộ đọc chữ (`DeBERTa-v3`), bộ đọc bảng (`FT-Transformer`) và "cổng trộn" (`GMU` tự quyết định tin chữ hay tin số nhiều hơn). Bản **`m3_tuned`** là bản đã siết quy tắc chống học vẹt. |
| **`m4`** | **LLM** (`Qwen2.5-3B + QLoRA`) | Biến toàn bộ 14 cột bảng + nhận xét thành **1 đoạn văn tiếng Anh** (giống format prompt), rồi fine-tune nhẹ một LLM 3 tỷ tham số để nó chọn đáp án `A`, `B` hoặc `C`. |

---

## 2. Từ điển mini các chỉ số (đọc bảng là hiểu ngay)

- **Accuracy (Độ chính xác):** Đoán đúng bao nhiêu % trong tổng `221` người.
- **Macro-F1:** Trung bình điểm cân bằng (đoán đúng lẫn không bỏ sót) của cả 3 lớp. Dùng để tránh trường hợp model đoán tốt 2 lớp dễ nhưng "tạch" lớp ở giữa (`Extend_Internship`).
- **95% CI (Khoảng tin cậy):** Vì tập `test` chỉ có `221` người, điểm số có thể dao động may rủi khoảng ±5%. Hai khoảng mà chồng lên nhau nhiều thì chưa dám khẳng định chắc chắn A thắng B.
- **Calibration / ECE (Độ "thật thà" của % tự tin):** Model nói chắc `80%` thì thực tế nó nên đúng khoảng `80%`. **ECE càng nhỏ càng tốt.**
  - *Overconfident (tự tin ảo):* Đoán sai vẫn báo chắc `99.9%`.
  - *Underconfident (rụt rè):* Đoán đúng `81%` mà cứ báo tự tin có `62%`.
- **Overfitting (Học vẹt):** Điểm làm bài nháp (`val`) rất cao, nhưng thi thật (`test`) tụt mạnh.
- **Lỗi đối cực (`0 ↔ 2`):** Lỗi nghiêm trọng nhất — người cần dừng (`End_No_Offer`) lại bị nhận thẳng chính thức (`Convert_Fulltime`), hoặc ngược lại.
- **Các nhóm hồ sơ khó (`pairing_profile`):**
  - `Consistent`: Điểm số và câu chữ khớp nhau (dễ).
  - `Leniency_Bias`: Mentor dễ tính, chấm điểm/khen cao hơn thực lực.
  - `Strict_Bias`: Mentor khó tính, chấm điểm thấp dù làm tốt.
  - `Late_Bloomer`: Khởi đầu chậm / điểm số chưa đều nhưng có tiềm năng tiến bộ (cần gia hạn để theo dõi thêm).

---

## 3. Câu hỏi 1: Model nào hoạt động tốt nhất?

### Bảng điểm thi thật (`test`, `221` người)

| Model | Đoán đúng | Macro-F1 (95% CI) | Học vẹt? (`val → test`) | Độ tự tin thật thà (`ECE` ↓) | Lỗi nặng `0↔2` | Bắt nhóm `Late_Bloomer` (15 ca) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`m4` (LLM QLoRA)** | **`82.8%`** (183/221) | **`0.831`** `[0.783, 0.877]` | **Không** (`0.837 → 0.831`) | **Rất tốt** (`0.049`) | **0** | **14/15 (`93.3%`)** |
| `m2` (BERT + CatBoost) | `81.4%` (180/221) | `0.817` `[0.766, 0.864]` | Khá rõ (`0.897 → 0.817`) | Rụt rè (`0.199`) | **0** | 10/15 (`66.7%`) |
| `m1` (TF-IDF + SVM) | `81.4%` (180/221) | `0.808` `[0.751, 0.858]` | Không (`0.730 → 0.808`) | Rụt rè (`0.178`) | **0** | 6/15 (`40.0%`) |
| `m3` (DeBERTa + FT + GMU) | `74.2%` (164/221) | `0.745` `[0.689, 0.801]` | **Nặng** (`0.837 → 0.745`) | Tự tin ảo (`0.203`) | 2 | 9/15 (`60.0%`) |
| `m3_tuned` (chỉnh chống vẹt) | `71.9%` (159/221) | `0.725` `[0.672, 0.782]` | Ít (`0.755 → 0.725`) | Tốt (`0.084`) | 1 | 8/15 (`53.3%`) |

### Kết luận ngắn gọn
- **Về tổng thể, `m4` (LLM) là model tốt nhất:** cao điểm nhất ở mọi chỉ số chính (`Accuracy`, `Macro-F1`), không học vẹt, % tự tin rất thật thà (`ECE = 0.049`), không mắc lỗi đối cực, và xử lý nhóm khó **`Late_Bloomer` cực tốt (14/15 ca đúng)**.
- **Lưu ý thực tế (nói chuyện thẳng như kiểm thử thống kê):**
  - `m4` thắng **chắc chắn** so với `m3` và `m3_tuned` (p-value < `0.01`).
  - Nhưng so với `m2` (`+1.4%` F1) và `m1` (`+2.3%` F1), vì tập test mới có `221` người nên **chưa đủ bằng chứng thống kê tuyệt đối** (`p > 0.7`).
  - Nói cách khác: **`m4` đang nhỉnh hơn và "đáng tin" hơn về xác suất, còn `m2` và `m1` vẫn rất cạnh tranh nếu ưu tiên tốc độ/CPU.**

---

## 4. Câu hỏi 2: Từng model đang gặp "bug" / hạn chế gì?

| Model | Hạn chế chính | Ví dụ dễ hiểu |
| :--- | :--- | :--- |
| **`m1`** (`TF-IDF + SVM`) | Không hiểu ngữ cảnh sâu, yếu ở lớp ở giữa (`Extend_Internship` chỉ bắt được `59.2%`) và nhóm `Late_Bloomer` (`40%`). | Đọc theo từ khóa nên hay phân cực sang `Dừng` hoặc `Nhận`, dễ bỏ sót người cần gia hạn. |
| **`m2`** (`BERT + CatBoost`) | Bộ đọc chữ (`BERT`) bị đóng băng nên không học sâu cách nói HR; chạy CPU khá chậm (`~36s` cho 221 người); hay rụt rè về xác suất (`mean_p = 61.6%` dù đúng `81.4%`). | Giống gọi 1 service NLP có sẵn không cho chỉnh prompt/từ vựng — tốt, ổn định, nhưng có trần giới hạn. |
| **`m3` / `m3_tuned`** (`DeBERTa + FT + GMU`) | **Dữ liệu `654` người quá ít** so với mạng nơ-ron sâu hàng trăm triệu tham số. Bản gốc bị **học vẹt + tin chữ hơn tin số**: có 2 ca KPI rất thấp (`40.2`, `60.3`) nhưng review viết mềm mỏng vẫn đoán thành `Convert_Fulltime` với độ tự tin `62.9%` ca `>99%`. Bản `m3_tuned` chữa được lỗi tự tin ảo và đạt **`Leniency_Bias` cao nhất (`0.719`)**, nhưng vì siết chặt quá nên học kém đi ở nhóm dễ. | Kiểu over-engineering: kiến trúc phức tạp như hệ thống microservices lớn nhưng traffic mới chỉ có 654 mẫu → khó train ngon. |
| **`m4`** (`TabLLM + QLoRA`) | **Train nặng** (mất ~`7.2` phút/epoch trên GPU T4 Colab, tắt `gradient_checkpointing` là tràn VRAM 16 GB); **khó giải thích** kiểu "cột KPI kéo lên +10%, chuyên cần kéo xuống -5%". Ngoài ra hơi "dịu tay": `19/77` ca `End_No_Offer` bị nới nhẹ thành `Extend_Internship`. | Giống sếp nhân sự có kinh nghiệm nhưng hơi nương tay với trường hợp sát biên, và khó viết unit test giải thích từng dòng điểm. |

---

## 5. Câu hỏi 3: Có vấn đề gì mà cả 4 model đều chưa giải quyết tốt?

Có **`9 / 221` ca (`4.1%`)** mà cả `m1, m2, m3, m4` **đều đoán sai cùng lúc**. Nhìn vào 9 ca này lộ ra **4 vấn đề cốt lõi**:

1. **Không đảm bảo tuyệt đối luật cứng (Hard Business Rule):**
   - Ví dụ thật: **`CAND_0113`** có `attendance_rate = 59.74%` (dưới ngưỡng kỷ luật `60%` đúng `0.26%`, bắt buộc `End_No_Offer`). Vì điểm KPI/nhận xét vẫn khá tốt nên **cả 4 model đều đoán `Extend_Internship`**.
   - *Bài học Software:* Đừng bắt ML tự thuộc lòng `if (attendance < 60) return END_NO_OFFER;` — hãy tách luật nghiệp vụ bắt buộc ra tầng validation riêng!

2. **Vùng xám "làm ổn + khen lịch sự" (`Category 5` — Core Player):**
   - Chiếm **6/9 ca sai chung**. Mentor hay viết nhận xét xã giao tích cực (*"good worker"*, *"team player"*, *"consistent"*) hoặc chấm nương tay (`Leniency_Bias`, vd `CAND_0099`, `CAND_0108`). Cả 4 model đều bị lời khen đánh lừa và đoán quá lên thành `Convert_Fulltime`.

3. **Các ca trái chiều tinh tế hoặc thiếu lịch sử thời gian:**
   - Có ca làm việc ổn nhưng thiếu tiềm năng (`CAND_0043`), ca điểm bảng rất cao (`kpi=92`, `att=96%`) nhưng nhận xét có chữ `"Unfortunately..."` nên cả 4 hạ xuống `Extend_Internship` (`CAND_0127`), hoặc ca điểm hiện tại thấp nhưng tiềm năng cao (`CAND_0159`).
   - Dữ liệu hiện tại chỉ là **1 ảnh chụp cuối kỳ** — không có tiến độ giữa kỳ → cuối kỳ nên rất khó bắt các ca chuyển biến.

4. **Giới hạn của dữ liệu & quy mô test:**
   - Dữ liệu ghép từ nhiều nguồn tiếng Anh mở (chưa phải dữ liệu thật tiếng Việt của 1 công ty cụ thể).
   - Tập `val` (`116` ca) và `test` (`221` ca) còn nhỏ → tỷ lệ `Late_Bloomer` ở `test` (`6.8%`) gần gấp đôi `train`/`val` (`3.4–3.8%`), và khó tách bạch ý nghĩa thống kê giữa `m1`, `m2`, `m4`.
   - Độ chính xác có khác nhẹ theo phòng ban (dễ: `IT`, `HR`, `Sales` ~`84–96%`; khó hơn: `Customer Support`, `Finance`, `Engineering`, `Legal` ~`67–80%`).

---

## 6. Góc nhìn Tech Lead: Nếu build sản phẩm thật thì chọn gì?

| Mục tiêu sản phẩm | Nên chọn | Lý do thực tế |
| :--- | :--- | :--- |
| **Chính xác & xử lý `Late_Bloomer` tốt nhất** | **`m4` (LLM QLoRA)** | Điểm cao nhất (`0.831`), % tự tin thật thà nhất (`ECE = 0.049`), nhưng cần server có GPU. |
| **Chạy máy thường (CPU) + giải thích được cho HR** | **`m2` (BERT + CatBoost)** | Kém `m4` chỉ `1.4%` F1, không cần GPU, gắn thêm **SHAP** vẽ biểu đồ "vì sao hệ thống gợi ý gia hạn" rất dễ. |
| **Cần tốc độ cực nhanh / MVP siêu nhẹ** | **`m1` (TF-IDF + SVM)** | Chạy `<0.2s`, chi phí gần bằng `0`. |
| **Hướng nâng cấp ngon nhất đã thử nhanh** | **`m2 + m4` (50/50)** + **Rule Guard** | Thử gộp trung bình xác suất `m2` và `m4` (hậu kiểm, *exploratory*) lên tới **`0.837` Acc / `0.840` Macro-F1 / `0` lỗi `0↔2`** (trần lý thuyết *Oracle* của 4 model là **`95.9%`**). Cộng thêm 1 lớp `if (attendance < 60%)` sẽ chặn ngay lỗi kiểu `CAND_0113`! |

### 4 việc nên làm tiếp nếu phát triển thành sản phẩm hoàn chỉnh
1. **Thêm Rule Guard** trước/sau model cho các quy định cứng (như chuyên cần `< 60%`).
2. **Gắn giải thích (XAI):** dùng SHAP cho `m2`, hoặc cảnh báo tự động khi điểm mentor lệch với nhận xét chữ.
3. **Mở rộng dữ liệu thật** (tiếng Việt + có mốc giữa kỳ và cuối kỳ) và đánh giá bằng **K-fold CV** thay vì chỉ 1 tập `val` nhỏ `116` người.
4. **Thử nghiệm Ensemble `m2 + m4`** (hiệu chỉnh độ tự tin của `m2` trước khi trộn với `m4`).
