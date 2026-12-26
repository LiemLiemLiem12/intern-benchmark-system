# Báo cáo So sánh Tổng hợp 4 Baseline Đa phương thức (`M1` – `M4`)

- **Tập đánh giá chính:** `datasets/processed/test.csv` (`N = 221`, ghép 1-1 từ tập `test` gốc)
- **Thứ tự nhãn chuẩn (`Decision`):** `0` = `End_No_Offer` (`77`), `1` = `Extend_Internship` (`76`), `2` = `Convert_Fulltime` (`68`)
- **Báo cáo thành phần:** [`m1_report.md`](m1_report.md), [`m2_report.md`](m2_report.md), [`m3_report.md`](m3_report.md), [`m4_report.md`](m4_report.md)
- **Nguồn số liệu:** [`benchmark_test.md`](../runs/reports/benchmark_test.md), [`experiments.jsonl`](../runs/experiments.jsonl), `runs/predictions/{m1,m2,m3,m3_tuned,m4}_test.csv`

---

## Tóm tắt trả lời nhanh 3 câu hỏi chính

1. **Model nào hoạt động tốt nhất?**
   - **`m4` (`TabLLM + QLoRA`, `Qwen2.5-3B-Instruct`)** dẫn đầu toàn cục: Accuracy **`0.828`**, Macro-F1 **`0.831` `[0.783, 0.877]`**, Weighted-F1 **`0.829`**, `0` lỗi đối cực (`0 ↔ 2`), **calibration tốt nhất** (`ECE = 0.049`, `Brier = 0.257`, `NLL = 0.435`), gap `val → test` nhỏ nhất (`0.006`), và vượt trội ở **`Late_Bloomer` (`14/15 = 93.3%`)**.
   - **Thận trọng thống kê:** `m4` thắng **có ý nghĩa thống kê** trước `m3` (`p = 0.0054`) và `m3_tuned` (`p = 0.0007`), nhưng **chưa đạt ý nghĩa thống kê** trước `m2` (`p = 0.7283`, `ΔMF1 = +0.014`) và `m1` (`p = 0.7877`, `ΔMF1 = +0.023`) trên cỡ mẫu `N = 221`.
   - **Tùy bài toán triển khai:** `m2` (`0.817`) là phương án thực dụng nhất trên **CPU + SHAP**; `m1` (`0.808`) nhanh nhất (`<0.2s`).
2. **Các mô hình đang gặp hạn chế gì?**
   - `m1`: yếu ở lớp giữa `Extend_Internship` (`Recall = 59.2%`), lệch pha `Discrepant` (`0.642`), `Late_Bloomer` (`40.0%`), và **underconfident** (`mean_p = 0.637`).
   - `m2`: `val → test` lạc quan (`0.897 → 0.817`), **underconfident** (`mean_p = 0.616`, `ECE = 0.199`), suy luận CPU chậm (`~36s/221` mẫu khi không timeout mạng).
   - `m3` / `m3_tuned`: **overfitting & Text Dominance** (`m3`: `62.9%` mẫu `p_max > 0.99`, `ECE = 0.203`, `2` lỗi đối cực); khi siết regularization mạnh (`m3_tuned`) lại **underfit** ở `Consistent` (`0.717`) và `Late_Bloomer` (`0.232`).
   - `m4`: chi phí huấn luyện GPU lớn (`~7.2` phút/epoch trên T4, bắt buộc `gradient_checkpointing=True`), và hơi "dịu tay" ở biên `End_No_Offer ↔ Extend_Internship` (`Leniency_Bias` `0.583`, `Strict_Bias` `0.570`).
3. **Có vấn đề gì mà cả 4 baseline chưa giải quyết tốt?**
   - **Ngưỡng kỷ luật cứng sát biên** (`attendance_rate < 60%`, ví dụ `CAND_0113` với `59.74%`).
   - **Vùng xám `Category 5` (*Core Player*) kết hợp nhận xét khen / `Leniency_Bias`:** chiếm **6/9** ca cả 4 mô hình chính cùng đoán sai.
   - **Xung đột sắc thái tinh tế** giữa dữ liệu bảng và văn bản (`CAND_0043`, `CAND_0127`, `CAND_0159`).
   - **Cỡ mẫu đánh giá nhỏ (`val = 116`, `test = 221`)** và lệch tỷ lệ `Late_Bloomer` (`3.8%` `train` / `3.4%` `val` vs `6.8%` `test`), làm khó tách biệt thống kê giữa `m1`, `m2`, `m4`.
   - **Khoảng trống giải thích (XAI) & quy trình chọn checkpoint** (chưa có K-fold CV và chưa có rule-guard cho vi phạm kỷ luật cứng).

---

## 1. Bảng so sánh tổng hợp 4 trường phái (+ ablation `m3_tuned`)

### 1.1. Hiệu năng tổng thể & Calibration (`test`, `N = 221`)

| Mô hình | Trường phái | `val` MF1 | `test` Acc | `test` Macro-F1 (95% CI) | `test` WF1 | Gap (`val−test`) | `ECE` ↓ | `Brier` ↓ | `NLL` ↓ | `mean_p` | `p>0.99` | Lỗi `0↔2` |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m1` | Cổ điển (`TF-IDF + SVM`) | `0.730` | `0.814` | `0.808` `[0.751, 0.858]` | `0.806` | `-0.078` | `0.178` | `0.311` | `0.529` | `0.637` | `0.0%` | **0** |
| `m2` | Nền tảng (`BERT + CatBoost`) | **`0.897`** | `0.814` | `0.817` `[0.766, 0.864]` | `0.815` | `+0.081` | `0.199` | `0.331` | `0.594` | `0.616` | `0.0%` | **0** |
| `m3` | Deep (`DeBERTa + FT + GMU`) | `0.837` | `0.742` | `0.745` `[0.689, 0.801]` | `0.742` | `+0.092` | `0.203` | `0.437` | `0.988` | `0.945` | `62.9%` | 2 |
| `m3_tuned` | Deep (Ablation chống overfit) | `0.755` | `0.719` | `0.725` `[0.672, 0.782]` | `0.723` | `+0.030` | `0.084` | `0.382` | `0.615` | `0.800` | `0.0%` | 1 |
| **`m4`** | **LLM (`TabLLM + QLoRA`)** | `0.837` | **`0.828`** | **`0.831`** `[0.783, 0.877]` | **`0.829`** | **`+0.006`** | **`0.049`** | **`0.257`** | **`0.435`** | `0.862` | **`0.0%`** | **0** |

*Ghi chú về độ tin cậy xác suất:*
- **`m4` là mô hình duy nhất vừa chính xác nhất vừa hiệu chỉnh xác suất tốt** (`ECE = 0.049`, thấp hơn `3.6×` so với `m1` và `4.1×` so với `m2`/`m3`).
- `m1` và `m2` đều bị **underconfident** (`mean_p ≈ 0.62–0.64` trong khi độ chính xác thật là `0.814`), do Platt scaling (`m1`) và dừng sớm sớm ở `best_iteration = 50` (`m2`).
- `m3` bị **overconfident** nặng (`mean_p = 0.945` so với độ chính xác thật `0.742`, `NLL = 0.988`).

### 1.2. F1 theo từng lớp & theo lát cắt `pairing_profile` (`test`)

| Mô hình | `F1` End (`0`) | `F1` Extend (`1`) | `F1` Convert (`2`) | `Consistent` (`n=182`) | `Discrepant` (`n=39`) | `Leniency` (`n=16`) | `Strict` (`n=8`) | `Late_Bloomer` (`n=15`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m1` | **`0.862`** | `0.687` | `0.875` | **`0.830`** | `0.642` | `0.581` | **`0.667`** | `0.190` *(Acc 40.0%)* |
| `m2` | `0.846` | `0.735` | `0.870` | `0.819` | **`0.757`** | `0.663` | **`0.667`** | `0.356` *(Acc 66.7%)* |
| `m3` | `0.755` | `0.650` | `0.831` | `0.759` | `0.622` | `0.523` | `0.636` | `0.354` *(Acc 60.0%)* |
| `m3_tuned` | `0.743` | `0.630` | `0.803` | `0.717` | `0.708` | **`0.719`** | **`0.667`** | `0.232` *(Acc 53.3%)* |
| **`m4`** | `0.835` | **`0.765`** | **`0.894`** | **`0.830`** | `0.748` *(Acc 79.5%)* | `0.583` | `0.570` | **`0.543`** *(Acc **93.3%**)* |

*(\*Lưu ý: `Strict_Bias` không có lớp `0`, `Late_Bloomer` không có lớp `2`, nên Macro-F1 của 2 lát cắt này bị kéo xuống bởi quy ước `F1 = 0.0` cho lớp rỗng; cần đọc kèm Accuracy.)*

### 1.3. Độ chính xác theo 9 phòng ban (`test`, `n = 24–25`/ngành)

| Phòng ban | `N` | `m1` Acc | `m2` Acc | `m4` Acc | Nhận xét |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `IT` | 25 | `0.88` | **`0.96`** | `0.92` | Nhóm dễ nhất (từ khóa kỹ thuật rõ) |
| `HR` | 25 | `0.88` | `0.88` | **`0.92`** | Ổn định cao ở cả 3 mô hình |
| `Sales` | 25 | **`0.92`** | `0.84` | **`0.92`** | Tín hiệu hiệu suất & doanh số rõ |
| `Operations` | 24 | **`0.92`** | `0.79` | `0.88` | `m1`, `m4` ổn định hơn `m2` |
| `Legal` | 24 | **`0.83`** | `0.75` | `0.75` | `m2`, `m4` thấp hơn `m1` |
| `Engineering` | 25 | **`0.80`** | `0.76` | `0.76` | Khó hơn `IT` dù gần domain |
| `Marketing` | 24 | `0.67` | **`0.83`** | **`0.83`** | Embedding/LLM hơn rõ TF-IDF |
| `Finance` | 24 | `0.67` | **`0.79`** | `0.75` | Có ca sát ngưỡng (`CAND_0113`) |
| `Customer Support` | 25 | **`0.76`** | `0.72` | `0.72` | Thấp nhất nhìn chung across models |

*(Lưu ý: mỗi phòng ban chỉ có `24–25` mẫu ở tập `test`, nên chỉ nên xem đây là xu hướng định tính.)*

---

## 2. Kiểm định thống kê ghép cặp (Trả lời câu hỏi "Model nào tốt nhất?")

Dùng **Exact McNemar's test** (so số mẫu chỉ một trong hai mô hình đoán đúng) và **Paired Bootstrap** (`B = 5,000`, `seed = 42`) cho hiệu `Δ Macro-F1` trên cùng `221` mẫu `test`:

| Cặp so sánh (`A` vs `B`) | `A` đúng / `B` sai | `B` đúng / `A` sai | `p` (McNemar) | `Δ Macro-F1` (95% Paired CI) | `P(Δ ≤ 0)` | Kết luận (`α = 0.05`) |
| :--- | :---: | :---: | ---: | :--- | ---: | :--- |
| **`m4` vs `m3`** | 31 | 12 | **`0.0054`** | **`+0.086` `[+0.032, +0.143]`** | `0.001` | **Có ý nghĩa thống kê** |
| **`m4` vs `m3_tuned`** | 36 | 12 | **`0.0007`** | **`+0.106` `[+0.049, +0.166]`** | `0.000` | **Có ý nghĩa thống kê** |
| `m4` vs `m2` | 18 | 15 | `0.7283` | `+0.014` `[-0.035, +0.065]` | `0.285` | Chưa có ý nghĩa thống kê |
| `m4` vs `m1` | 29 | 26 | `0.7877` | `+0.023` `[-0.040, +0.091]` | `0.235` | Chưa có ý nghĩa thống kê |
| `m2` vs `m1` | 27 | 27 | `1.0000` | `+0.009` `[-0.055, +0.075]` | `0.388` | Chưa có ý nghĩa thống kê |
| `m3` vs `m3_tuned` | 21 | 16 | `0.5114` | `+0.020` `[-0.034, +0.072]` | `0.236` | Chưa có ý nghĩa thống kê |

**Kết luận khách quan:**
- **Xếp hạng điểm tổng thể:** `m4` (`0.831`) > `m2` (`0.817`) > `m1` (`0.808`) > `m3` (`0.745`) > `m3_tuned` (`0.725`).
- **`m4` là mô hình toàn diện nhất** nếu xét đồng thời độ chính xác, `Macro-F1`, `calibration` (`ECE = 0.049`), ổn định `val → test` (`0.006`), khả năng bắt `Late_Bloomer` (`93.3%`) và `0` lỗi đối cực.
- Tuy nhiên, trên cỡ mẫu `N = 221`, **sự khác biệt giữa nhóm dẫn đầu (`m1`, `m2`, `m4`) chưa đạt ý nghĩa thống kê**. Điểm đáng giá nhất là **`m4` và `m2` có tới `33` mẫu dự đoán bất đồng (`18` chỉ `m4` đúng, `15` chỉ `m2` đúng)** — chứng minh hai trường phái bổ trợ rất tốt cho nhau.

---

## 3. Hạn chế đặc thù của từng mô hình

| Mô hình | Điểm mạnh cốt lõi | Hạn chế chính | Chi phí & Khả năng giải thích (XAI) |
| :--- | :--- | :--- | :--- |
| **`m1`** (`TF-IDF + Linear SVM`) | Chính xác cao ở `Consistent` (`0.830`) & `End_No_Offer` (`0.862`), `0` lỗi đối cực | Bỏ lỡ vùng xám `Extend_Internship` (`Recall = 59.2%`), kém ở `Discrepant` (`0.642`) và `Late_Bloomer` (`40.0%`), `ECE = 0.178` (underconfident) | Huấn luyện `7.8s`, suy luận `<0.2s` CPU; giải thích trực tiếp bằng hệ số tuyến tính |
| **`m2`** (`BERT + CatBoost`) | Cân bằng tốt, `Discrepant` Macro-F1 cao nhất (`0.757`), rất hợp dữ liệu bảng có ngưỡng cứng | Encoder đóng băng không thích nghi từ vựng HR; gap `val → test` lớn (`+0.081`); `ECE = 0.199` (underconfident) | Train `159.5s`, predict `~36s` CPU (khi offline cache không retry); rất thuận lợi cho **SHAP** |
| **`m3` / `m3_tuned`** (`DeBERTa-v3 + FT + GMU`) | `m3_tuned` chứng minh cổng GMU chống bias hiệu quả (`Leniency_Bias` cao nhất **`0.719`**, `Strict_Bias` **`1.000`** Acc) | Quá nhiều tham số so với `654` mẫu train → `m3` overfit nặng & **Text Dominance** (`62.9%` `p>0.99`, `2` lỗi `0↔2`); `m3_tuned` siết quá mạnh nên underfit ở `Consistent` & `Late_Bloomer` | Cần GPU train trên Colab; giải thích qua `val_mean_text_gate` (ít trực quan hơn SHAP từng đặc trưng) |
| **`m4`** (`TabLLM + QLoRA`) | Tốt nhất toàn cục (`0.831`), `ECE = 0.049`, gap `val→test` `0.006`, **`Late_Bloomer` `93.3%`**, `Extend_Internship` `0.765`, `Convert_Fulltime` `0.894`, `0` lỗi `0↔2` | Hơi "dịu tay" với ca `End_No_Offer` biên (`19/77` đẩy sang `Extend_Internship`), `Leniency_Bias` (`0.583`) & `Strict_Bias` (`0.570`) thua `m2`/`m3_tuned` | Train nặng trên GPU T4 (`~7.2` phút/epoch, bắt buộc `gradient_checkpointing=True`); khó giải thích cục bộ kiểu SHAP bằng cây |

---

## 4. Các vấn đề cả 4 baseline chưa giải quyết tốt

### 4.1. Phân tích 9 ca sai đồng loạt của cả 4 mô hình chính (`m1, m2, m3, m4`)
Có **`9 / 221` ca (`4.1%`)** mà cả `m1, m2, m3, m4` cùng dự đoán sai (kể cả thêm `m3_tuned` vẫn còn **`7 / 221`** ca sai đồng loạt):

| `candidate_id` | Nhãn thật | `pairing_profile` / 9-Box | `att` (%) | `kpi` | `rating` | Tất cả 4 model đoán | Nguyên nhân lỗi cốt lõi |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **`CAND_0113`** | `End_No_Offer` | `Consistent` / Cat 5 | **`59.74`** | `62.76` | `3.72` | `Extend_Internship` | **Sát ngưỡng cứng `attendance < 60%`** (chỉ thiếu `0.26%`), điểm bảng & văn bản đều tốt |
| `CAND_0099` | `Extend_Internship` | `Leniency_Bias` / Cat 5 | `92.87` | `69.22` | `3.76` | `Convert_Fulltime` | Mentor chấm nương tay + review khen *"good asset"* |
| `CAND_0108` | `Extend_Internship` | `Leniency_Bias` / Cat 5 | `76.24` | `73.87` | `4.25` | `Convert_Fulltime` | Mentor chấm rất cao (`4.25`) dù KPI mức trung bình |
| `CAND_0101` | `Extend_Internship` | `Consistent` / Cat 5 | `87.34` | `66.65` | `2.79` | `Convert_Fulltime` | Review nhắc *"good worker... leader one day"* dễ hiểu nhầm sang `Convert` |
| `CAND_0106` | `Extend_Internship` | `Consistent` / Cat 5 | `81.50` | `68.54` | `3.52` | `Convert_Fulltime` | Review nhấn mạnh teamwork tích cực nhưng thiếu hiệu suất bứt phá |
| `CAND_0117` | `Extend_Internship` | `Consistent` / Cat 5 | `86.11` | `70.72` | `2.87` | `Convert_Fulltime` | Review khen *"consistent, thoughtful"* che lấp mức tiềm năng trung bình |
| `CAND_0043` | `End_No_Offer` | `Consistent` / Cat 2 | `88.13` | `73.41` | `2.87` | `Extend_Internship` | Review khen *"solid / relied upon"* dù `potential = Low` (Cat 2) |
| `CAND_0127` | `Convert_Fulltime` | `Consistent` / Cat 6 | `96.32` | `92.04` | `4.37` | `Extend_Internship` | Điểm bảng rất cao nhưng câu chữ chứa *"Unfortunately..."* kéo xuống |
| `CAND_0159` | `Extend_Internship` | `Consistent` / Cat 7 | `63.86` | `56.90` | `2.60` | `End_No_Offer` | *Potential Gem* (hiệu suất thấp nhưng tiềm năng cao) — mô hình bị kéo bởi điểm số thấp |

**4 nút thắt mang tính hệ thống:**
1. **Không tuân thủ tuyệt đối ngưỡng nghiệp vụ cứng (`attendance_rate < 60%`):** cả 4 mô hình học máy thuần đều có thể đoán sai ca sát biên như `CAND_0113` (`59.74%`). Trong hệ thống HR thực tế, các quy tắc kỷ luật bắt buộc nên được xử lý bằng tầng kiểm tra chính sách (*policy/rule guard*) minh bạch thay vì chỉ dựa vào xác suất mô hình.
2. **Mơ hồ tại ranh giới `Category 5` (*Core Player*) ↔ `Convert_Fulltime`:** chiếm **6/9** ca sai chung (trong đó có `2` ca `Leniency_Bias`). Nguyên nhân sâu xa một phần đến từ nhiễu vốn có của nhận xét văn bản gốc (viết lịch sự, dùng cụm từ khen chung chung kiểu *"good worker / team player"* ngay cả với thực tập sinh mức trung bình).
3. **Bất đối xứng tiềm năng vs hiệu suất ở các nhãn ít gặp (`Category 2`, `Category 7`):** các ca như `CAND_0043` (làm ổn định nhưng thiếu tiềm năng) và `CAND_0159` (hiệu suất yếu nhưng tiềm năng cao) khó suy luận chỉ từ 1 lần nhận xét cuối kỳ mà không có **chuỗi thời gian tiến bộ** (giữa kỳ → cuối kỳ).
4. **Hạn chế phương pháp đánh giá & dữ liệu:**
   - **Cỡ mẫu nhỏ** (`train = 654`, `val = 116`, `test = 221`) khiến 95% CI rộng (~`±5%`), dễ có phương sai khi dùng early stopping trên `val = 116`, và chênh lệch tỷ lệ `Late_Bloomer` (`3.8%` `train` / `3.4%` `val` vs `6.8%` `test`).
   - **Dữ liệu ghép nối đa nguồn (synthetic pairing)** từ 4 bộ dữ liệu mở tiếng Anh nên chưa phản ánh đầy đủ tương quan tự nhiên của một doanh nghiệp thực (hoặc nhận xét tiếng Việt).
   - **Chưa giải thích được lý do quyết định end-to-end cho `m4`** ở giao diện người dùng cuối.

---

## 5. Dư địa cải tiến & Hướng phát triển tiếp theo

### 5.1. Bằng chứng về khả năng kết hợp (`Oracle` & `Exploratory Ensemble`)
- **Oracle upper bound (`m1, m2, m3, m4`):** **`212 / 221 = 95.9%`** (chứng tỏ mỗi trường phái bắt được những ca rất khác nhau).
- **Thử nghiệm hậu kiểm (exploratory, chưa đăng ký thành baseline chính thức)** — trung bình xác suất 50/50 giữa `m2` và `m4`:

| Cấu hình | Accuracy | Macro-F1 | Weighted-F1 | `F1 [0, 1, 2]` | `Consistent` | `Discrepant` | `Late_Bloomer` | Lỗi `0↔2` |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `m2` (đơn lẻ) | `0.814` | `0.817` | `0.815` | `[0.846, 0.735, 0.870]` | `0.819` | **`0.757`** | `0.356` *(66.7%)* | **0** |
| `m4` (đơn lẻ) | `0.828` | `0.831` | `0.829` | `[0.835, 0.765, 0.894]` | `0.830` | `0.748` | **`0.543`** *(93.3%)* | **0** |
| **`m2 + m4` (50/50, *exploratory*)** | **`0.837`** | **`0.840`** | **`0.838`** | **`[0.859, 0.772, 0.887]`** | **`0.840`** | `0.748` | **`0.543`** *(93.3%)* | **0** |

### 5.2. 4 đề xuất ưu tiên cho phần Hướng phát triển & Sản phẩm Demo KLTN
1. **Tầng Rule-Guard minh bạch cho ngưỡng chính sách cứng** (vd: cảnh báo/gắn cờ bắt buộc khi `attendance_rate < 60%`) — giải quyết triệt để ca biên như `CAND_0113` mà không làm phức tạp mô hình.
2. **Kiến trúc Hybrid / Ensemble `m2 + m4`** (hoặc hiệu chỉnh nhiệt độ / temperature scaling cho `m2` trước khi trộn để giảm độ chênh `ECE` `0.199` vs `0.049`).
3. **K-fold Cross-Validation & mở rộng dữ liệu thực** (ưu tiên dữ liệu doanh nghiệp nội bộ, tiếng Việt, kèm mốc đánh giá giữa kỳ để bắt tốt `Late_Bloomer` và `Potential Gem`).
4. **Demo có khả năng giải thích (XAI):** dùng `m2` + **SHAP** nếu demo chạy CPU để chỉ ra rõ đặc trưng bảng nào kéo điểm lên/xuống (và hiển thị cảnh báo bất đồng khi `mentor_rating` lệch với nội dung nhận xét), hoặc kết hợp `m4` nếu có GPU.
