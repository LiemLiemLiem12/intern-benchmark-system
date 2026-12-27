# Báo cáo Mô hình M4 — TabLLM: Table-to-Text Serialization + 4-bit QLoRA (`Qwen2.5-3B-Instruct`)

- **Mã mô hình:** `m4` (`m4_tabllm_lora`)
- **Nhóm thế hệ:** SOTA #2 (*LLM Paradigm — Hướng 2B: TabLLM*)
- **File cài đặt:** [`m4_tabllm_lora.py`](../src/benchmark_candidate/adapters/driven/models/m4_tabllm_lora.py)
- **File cấu hình:** [`colab.yaml`](../configs/colab.yaml) (huấn luyện GPU), [`benchmark.yaml`](../configs/benchmark.yaml) (đánh giá `precomputed`)
- **Notebook huấn luyện:** [`train_m4_colab.ipynb`](../notebooks/train_m4_colab.ipynb)
- **Schema đặc trưng:** [`feature_schema.py`](../src/benchmark_candidate/domain/model/feature_schema.py)
- **So sánh tham chiếu:** [`m1_report.md`](m1_report.md), [`m2_report.md`](m2_report.md), [`m3_report.md`](m3_report.md)

---

## 1. Cơ sở lý thuyết

M4 đại diện cho trường phái **TabLLM (Hegselmann et al., AISTATS 2023)**: thay vì chiếu các cột bảng thành vector số học rời rạc rồi ghép nối với embedding văn bản (M1–M3), M4 **ngôn ngữ hóa toàn bộ 14 thuộc tính bảng cùng nhận xét của Mentor** thành một văn bản thống nhất để tận dụng tri thức suy luận ngữ nghĩa và quy tắc sẵn có của mô hình ngôn ngữ lớn (LLM) tiền huấn luyện trong chế độ dữ liệu ít (`n_train = 654`).

### 1.1. Table-to-Text Serialization
Hàm `serialize_candidate()` trong adapter (không đặt trong `domain/`) chuyển từng `Candidate` thành prompt tiếng Anh chuẩn hóa gồm mô tả 3 lựa chọn (`A`, `B`, `C`), 14 thuộc tính hồ sơ thực tập sinh và nguyên văn `mentor_review_text`:
- Không đưa `candidate_id`, `decision_label`, `readiness_score`, `nine_box_category` hay `pairing_profile` vào prompt (chống rò rỉ nhãn).
- Không nhồi quy tắc nghiệp vụ cứng vào prompt để đảm bảo so sánh công bằng với M1–M3 (tất cả đều học từ cùng tập `train.csv`).
- Kết thúc prompt bằng dòng `Decision (answer with a single letter A, B, or C):` (không có dấu cách thừa ở cuối).

### 1.2. Phân loại bằng Verbalizer Logits (1 forward pass / ứng viên)
Thay vì sinh chuỗi tự do rồi parse text (dễ phát sinh nhãn không hợp lệ và chậm), M4 ánh xạ 3 lớp `Decision` sang 3 token đơn duy nhất `(" A", " B", " C")` (fallback `("A", "B", "C")` nếu tokenizer không hỗ trợ). Ở vị trí token không padding cuối cùng (`last_pos`), adapter lấy logits tại 3 token ID này:

$$p_k = \frac{\exp(\text{logit}_{t_k})}{\sum_{j \in \{0,1,2\}} \exp(\text{logit}_{t_j})}, \quad k \in \{0, 1, 2\}$$

- Luôn sinh xác suất hợp lệ theo đúng thứ tự chuẩn `Decision` (`0`: `End_No_Offer`, `1`: `Extend_Internship`, `2`: `Convert_Fulltime`).
- Tối ưu hóa bằng class-weighted `CrossEntropyLoss` kèm `label_smoothing = 0.05` (kế thừa bài học chống overconfidence từ ablation `m3_tuned`).

### 1.3. Fine-tuning hiệu quả tham số bằng 4-bit QLoRA
- **Backbone:** `Qwen/Qwen2.5-3B-Instruct` (open-weight, không cần HF gated token).
- **Lượng tử hóa:** 4-bit NF4 (`bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.float16`, `device_map={"": 0}`), giữ nguyên trọng số LoRA ở `float32` và không dùng `GradScaler` (tránh lỗi unscale với QLoRA).
- **LoRA:** gắn lên cả 7 ma trận chiếu tuyến tính của attention và MLP (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), với `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.1` (`29,933,568` tham số huấn luyện được).

### 1.4. Các tối ưu kỹ thuật cho Google Colab T4 (16 GB VRAM)
1. **Last-token-only `lm_head`:** `Qwen2.5` có vocabulary `151,936` token; adapter gọi trực tiếp `backbone(...)` rồi chiếu `lm_head` **chỉ tại đúng 1 vị trí `last_pos`** thay vì toàn bộ chuỗi prompt (~350 token), giúp giảm mạnh compute và bộ nhớ output logits.
2. **Dynamic per-batch padding:** chỉ pad mỗi mini-batch đến độ dài lớn nhất trong chính batch đó (`collate_fn`) thay vì pad toàn bộ tập dữ liệu lên `max_length`.
3. **`gradient_checkpointing = True`:** bắt buộc bật trên GPU T4 16 GB (khi tắt với `batch_size = 4`, activations của 36 lớp `Qwen2.5-3B` gây tràn VRAM/OOM).
4. **Log tiến độ trực tiếp (`flush=True`):** in cấu hình khởi chạy, tiến độ mỗi `25` batch ở epoch 1 và tổng kết sau mỗi epoch.

---

## 2. Cấu hình & Quy mô dữ liệu

- **Môi trường train:** Google Colab GPU T4 (16 GB VRAM), cấu hình tại [`configs/colab.yaml`](../configs/colab.yaml).
- **Quy mô dữ liệu:** `train = 654`, `val = 116`, `test = 221` (giống hoàn toàn M1–M3).
- **Độ dài prompt thực tế (`serialize_candidate`):**
  - `train`: min `118` / median `154` / p95 `195` / max `210` từ.
  - `val`: min `121` / median `157` / p95 `192` / max `202` từ.
  - `test`: min `108` / median `148` / p95 `190` / max `225` từ.

### Siêu tham số chính (`configs/colab.yaml`)

| Tham số | Giá trị | Ý nghĩa |
| :--- | :--- | :--- |
| `llm_model_name` | `Qwen/Qwen2.5-3B-Instruct` | LLM nền tảng open-weight |
| `max_length` | `384` | Giới hạn token tối đa (đủ cho toàn bộ profile + review) |
| `batch_size` / `grad_accum_steps` | `4` / `4` | Effective batch size = `16` (`164` batch/epoch) |
| `epochs` / `patience` | `4` / `2` | Dừng sớm theo `val` Macro-F1 |
| `lr` / `weight_decay` | `1.5e-4` / `0.01` | AdamW cho tham số LoRA |
| `warmup_ratio` / `max_grad_norm` | `0.1` / `1.0` | Cosine schedule & gradient clipping |
| `label_smoothing` | `0.05` | Chống đẩy logits cực đoan |
| `lora_r` / `lora_alpha` / `lora_dropout` | `16` / `32` / `0.1` | Cấu hình LoRA (`29.9M` trainable params) |
| `use_4bit` / `gradient_checkpointing` | `true` / `true` | Chạy ổn định trong 16 GB VRAM trên T4 |
| `seed` | `42` | Seed tái lập |

*Ghi nhận tốc độ thực tế trên T4:* epoch 1 hoàn tất trong `431.9s` (~`7.2` phút/epoch: `410.6s` train + `21.3s` validation), loss giảm từ `1.0311` (batch 25) → `0.7946` (batch 164), đạt `val_macro_f1 = 0.7547` ngay ở epoch 1.

---

## 3. Output & Phân tích kết quả thực nghiệm

Nguồn dữ liệu: [`benchmark_test.md`](../runs/reports/benchmark_test.md), [`experiments.jsonl`](../runs/experiments.jsonl), [`m4_val.csv`](../runs/predictions/m4_val.csv), [`m4_test.csv`](../runs/predictions/m4_test.csv).

### 3.1. Calibration & Khả năng tổng quát hóa (`val` → `test`)

| Split | `N` | Accuracy | Macro-F1 | Weighted-F1 | `mean_max_p` | Tỷ lệ `p_max > 0.99` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `val` | 116 | `0.836` | `0.837` | `0.838` | `0.867` | `1.7%` |
| `test` | 221 | **`0.828`** | **`0.831`** | **`0.829`** | `0.862` | **`0.0%`** |

- **Khoảng cách `val − test` cực nhỏ: chỉ `0.006` (`0.6` điểm Macro-F1)** — tốt hơn vượt trội so với `m2` (`0.081`) và `m3` (`0.092`), cho thấy mô hình tổng quát hóa rất vững.
- **Calibration tốt:** xác suất cực đại trung bình `0.862` trên `test` và `0.0%` dự đoán bị đẩy quá `0.99` (so với `62.9%` ở `m3`).

### 3.2. Chi tiết theo từng lớp & Ma trận nhầm lẫn (`test`, `N = 221`)

```text
                  Pred 0   Pred 1   Pred 2   | Support
True 0 (End)        58       19        0     |   77
True 1 (Extend)      4       62       10     |   76
True 2 (Convert)     0        5       63     |   68
---------------------------------------------+--------
Tổng dự đoán        62       86       73     |  221
```

| Lớp | Support | Precision | Recall | F1 | Ghi chú so với M1–M3 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `0` — `End_No_Offer` | 77 | **`0.935`** (58/62) | `0.753` (58/77) | `0.835` | Precision cao nhất; 19 ca nới nhẹ sang `Extend_Internship` |
| `1` — `Extend_Internship` | 76 | `0.721` (62/86) | **`0.816`** (62/76) | **`0.765`** | Recall & F1 cao nhất toàn benchmark |
| `2` — `Convert_Fulltime` | 68 | **`0.863`** (63/73) | **`0.926`** (63/68) | **`0.894`** | Cao nhất toàn benchmark |

**3 điểm nổi bật từ ma trận nhầm lẫn:**
1. **`0` lỗi đối cực (`0 ↔ 2`):** giữ vững độ an toàn quyết định như M1 và M2.
2. **Xử lý xuất sắc lớp giữa `Extend_Internship`:** bắt đúng `62/76` (`81.6%` Recall, `F1 = 0.765`), chỉ còn `4` ca bị đẩy xuống `End_No_Offer` (giảm mạnh từ `18` ở M1 và `9` ở M2).
3. **Kiểm chứng 2 ca khó từng làm M3 đoán sai cực đoan (`End_No_Offer → Convert_Fulltime`):**
   - `CAND_0085`: `m4` dự đoán `Extend_Internship` (`p_0 = 0.021`, `p_1 = 0.782`, `p_2 = 0.198`).
   - `CAND_0091`: `m4` dự đoán `Extend_Internship` (`p_0 = 0.031`, `p_1 = 0.896`, `p_2 = 0.074`).
   *(Cả hai đều không còn nhảy sang `Convert_Fulltime` như `m3`.)*

### 3.3. Phân tích theo lát cắt `pairing_profile` (`test`)

| Lát cắt | `N` | Accuracy | Weighted-F1 | Macro-F1 | F1 `[0, 1, 2]` | Confusion matrix |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **`Consistent`** | 182 | `0.835` | `0.838` | **`0.830`** | `[0.850, 0.732, 0.909]` | `[[51,15,0], [3,41,7], [0,5,60]]` |
| **`Discrepant`** | 39 | **`0.795`** | **`0.798`** | `0.748` | `[0.737, 0.840, 0.667]` | `[[7,4,0], [1,21,3], [0,0,3]]` |
| `Leniency_Bias` | 16 | `0.625` | `0.656` | `0.583` | `[0.750, 0.500, 0.500]` | `[[6,4,0], [0,3,2], [0,0,1]]` |
| `Strict_Bias` | 8 | `0.875` | `0.882` | `0.570`* | `[0.000*, 0.909, 0.800]` | `[[0,0,0], [0,5,1], [0,0,2]]` |
| **`Late_Bloomer`** | 15 | **`0.933`** | **`0.943`** | **`0.543`**\* | `[0.667, 0.963, 0.000*]` | `[[1,0,0], [1,13,0], [0,0,0]]` |

*(\*Lưu ý: `Strict_Bias` không có mẫu thật/dự đoán lớp `0`, `Late_Bloomer` không có mẫu thật/dự đoán lớp `2`, nên `compute_metrics` gán `F1 = 0.0` cho lớp rỗng rồi chia trung bình 3 lớp. Cần đọc kèm Accuracy, Weighted-F1 và ma trận nhầm lẫn.)*

**Nhận xét từng lát cắt:**
- **`Late_Bloomer` (`n=15`) — đột phá lớn nhất của toàn dự án:** **`14/15` đúng (`Accuracy = 93.3%`, `Weighted-F1 = 0.943`, `F1[1] = 0.963`)**, nhận đúng `1/1` ca `End_No_Offer` và `13/14` ca `Extend_Internship` (so với `6/15` ở M1 và `10/15` ở M2).
- **`Discrepant` (`n=39`):** đạt **Accuracy cao nhất toàn benchmark (`31/39 = 79.5%`, `Weighted-F1 = 0.798`)**; Macro-F1 `0.748` gần sát `m2` (`0.757`).
- **`Consistent` (`n=182`):** đạt `Macro-F1 = 0.830`, ngang hạng #1 cùng `m1`.
- **Điểm yếu còn lại:** `m4` có xu hướng hơi "dịu tay" ở vùng biên `End_No_Offer ↔ Extend_Internship` (`4/10` ca `Leniency_Bias` lớp `0` bị nới sang lớp `1`), và có `1/6` ca `Strict_Bias` lớp `1` bị kéo lên lớp `2`.

### 3.4. Bảng tổng hợp toàn bộ 4 trường phái (`test`, `N = 221`)

| Mô hình | Trường phái | Accuracy | Macro-F1 (95% CI) | Weighted-F1 | Consistent (`n=182`) | Discrepant (`n=39`) | Leniency (`n=16`) | Strict (`n=8`) | Late Bloomer (`n=15`) | Lỗi `0 ↔ 2` |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m1` | Cổ điển (`TF-IDF + SVM`) | 0.814 | 0.808 `[0.751, 0.858]` | 0.806 | **0.830** | 0.642 | 0.581 | **0.667** | 0.190 | **0** |
| `m2` | Nền tảng (`BERT + CatBoost`) | 0.814 | 0.817 `[0.766, 0.864]` | 0.815 | 0.819 | **0.757** | 0.663 | **0.667** | 0.356 | **0** |
| `m3` | SOTA #1 (`DeBERTa + FT + GMU`) | 0.742 | 0.745 `[0.689, 0.801]` | 0.742 | 0.759 | 0.622 | 0.523 | 0.636 | 0.354 | 2 |
| `m3_tuned` | SOTA #1 (Ablation) | 0.719 | 0.725 `[0.672, 0.782]` | 0.723 | 0.717 | 0.708 | **0.719** | **0.667** | 0.232 | 1 |
| **`m4`** | **SOTA #2 (`TabLLM + QLoRA`)** | **0.828** | **0.831** `[0.783, 0.877]` | **0.829** | **0.830** | 0.748 | 0.583 | 0.570 | **0.543** | **0** |

---

## 4. Kết luận tổng kết Benchmark & Lưu ý triển khai

1. **`m4` dẫn đầu toàn cục:** đạt **Accuracy (`0.828`), Macro-F1 (`0.831`), Weighted-F1 (`0.829`) cao nhất**, giữ **`0` lỗi đối cực**, calibration sạch (`0.0%` > `0.99`), khoảng cách `val − test` nhỏ nhất (`0.006`), và vượt trội hoàn toàn ở **`Extend_Internship` (`F1 = 0.765`)**, **`Convert_Fulltime` (`F1 = 0.894`)** lẫn **`Late_Bloomer` (`Accuracy = 93.3%`)**.
2. **Thận trọng thống kê:** do tập `test` chỉ có `N = 221`, khoảng tin cậy 95% của `m1` (`[0.751, 0.858]`), `m2` (`[0.766, 0.864]`) và `m4` (`[0.783, 0.877]`) vẫn chồng lấp một phần. Khi viết báo cáo KLTN, cần nêu rõ ưu thế thực tiễn và sự ổn định nhất quán của `m4` song song với giới hạn cỡ mẫu.
3. **Đánh đổi chi phí triển khai (gợi ý cho Demo khóa luận):**
   - **`m4` (`Qwen2.5-3B` QLoRA):** chính xác nhất và đọc hiểu `Late_Bloomer` xuất sắc, nhưng cần GPU để huấn luyện/suy luận nhanh (~`21s` cho 116 mẫu `val` trên T4).
   - **`m2` (`BERT + CatBoost`):** á quân rất sát (`0.817`), chạy hoàn toàn trên CPU, dễ giải thích từng đặc trưng bảng bằng **SHAP** — rất phù hợp nếu demo chạy trên máy không có GPU.
   - **`m1` (`TF-IDF + SVM`):** siêu nhanh (`<0.2s`), làm baseline đối chiếu.
4. **Điểm mở rộng có giá trị cho KLTN:** có thể cân nhắc phân tích **kết hợp (ensemble / gating) `m2` + `m4`** ở phần thảo luận hướng phát triển để vừa giữ Precision `End_No_Offer` / `Leniency_Bias` / `Strict_Bias` chặt của `m2`, vừa tận dụng khả năng nhận diện `Late_Bloomer` (`93.3%`) của `m4`.

---

## 5. Lộ trình Cải tiến M4 Sạch & Theo dõi Ablation *(Flow 2 — Niêm phong Tập `test`)*

`m4` được chọn làm mô hình chính để tiếp tục cải tiến theo quy trình **2 Pha chuẩn nghiên cứu (Flow 2)** nhằm chống tuyệt đối hiện tượng *human-in-the-loop overfitting* lên tập `test`:

> **Quy tắc bắt buộc của Flow 2:**
> 1. **Pha 1 — Thử nghiệm & chọn lọc (chỉ mở `train` & `val`, niêm phong `test`):** mọi giả thuyết cải tiến chỉ được rút từ quy tắc nghiệp vụ gốc và phân tích lỗi trên `train`/`val` (`N = 116`). Mỗi lượt **chỉ thay đổi đúng 1 nhóm yếu tố**. Mọi quyết định `[x] Giữ` / `[-] Loại bỏ` **chỉ dựa trên tập `val`** (`Macro-F1` kèm `NLL`, `Brier`, `ECE` và confusion matrix). Notebook Colab vẫn có thể xuất sẵn file `*_test.csv` để khỏi chạy lại GPU, nhưng **tuyệt đối không chấm `--split test`** trong Pha 1.
> 2. **Pha 2 — Mở khóa `test` đúng 1 lần duy nhất:** chỉ sau khi Pha 1 khóa sổ cấu hình cuối cùng (cam kết không quay lại sửa prompt/siêu tham số), mới chạy một lệnh `bc benchmark --models m4,m4_v1,... --split test` để điền trọn vẹn Bảng `5.4` cho báo cáo KLTN.
> 3. **Không rò rỉ nhãn:** tuyệt đối không đọc `pairing_profile` hay `nine_box_category` khi huấn luyện hoặc hậu xử lý.

### 5.1. Kiểm toán nguồn gốc & Các hạng mục đã loại bỏ do nhiễm `test`

Đối chiếu độc lập chỉ trên `train.csv` và `val.csv` (`m4_val.csv`, không đọc `test.csv`):

| Mã cũ | Hạng mục | Lý do loại bỏ / tách riêng | Trạng thái |
| :--- | :--- | :--- | :---: |
| `A1` | Policy / Rule Guard (`att < 60%`, `60–75%`) | Trên `val`, `m4` đã tuân thủ đúng quy chế `47/47` mẫu (`10` mẫu `< 60%`, `37` mẫu `60–75%`, `0` lỗi). Đề xuất cũ xuất phát từ ca `CAND_0113` ở `test`. *(Chỉ giữ làm kiểm tra nghiệp vụ ở tầng UI/App khi Demo.)* | Loại khỏi Ablation ML |
| `A3` | Calibrated Ensemble `m2 + m4` *(kèm nháp `A3_raw`)* | Xuất phát từ phép trộn hậu kiểm `50/50` trên `test` và giả định `m4` yếu ở `Strict_Bias` (trên `val`, `m4` đúng `8/8`). Ngoài ra `m2` đã early-stop trên `val` (`0.8975` vs `0.837`) và nằm ngoài phạm vi cải tiến bản thân `m4`. | Loại bỏ |
| `B3` | Few-Shot Anchor Examples | Rủi ro cherry-picking theo lỗi `test` và dễ vượt `max_length = 384` trên GPU T4. | Loại bỏ |
| *(trong `B2`)* | Nhắc từ đơn lẻ `"Unfortunately"` | Xuất phát từ `CAND_0127` ở `test`; không xuất hiện trong `19` ca lỗi `val` của `m4`. | Đã xóa chi tiết |
| `C4` | Scale-up `Qwen2.5-7B-Instruct` | Động cơ cũ dựa trên `p-value` của tập `test` và vượt 16 GB VRAM T4. *(Chuyển sang Hướng phát triển.)* | Loại khỏi lộ trình |
| `B4` | Self-Explanation XAI | Không thay đổi xác suất/điểm benchmark. | Tách sang Demo |

**3 quy luật lỗi thật sự trên tập `val` (`N = 116`, `CM = [[39, 7, 0], [4, 30, 4], [0, 4, 28]]`, `19` ca sai):**
1. **`7/7` lỗi của lớp `0`** đều là nới tay `True 0 → Pred 1` (dù `tasks_completed_3m` chỉ `1–6`, `job_involvement = 1–2`).
2. **`4/4` lỗi `True 1 → Pred 2`** có `KPI` mức trung bình (`61.5–68.2`) kèm nhận xét làm tròn vai thường quy; cộng thêm `2` lỗi `Leniency_Bias` (`CAND_0280`, `CAND_0286`) có `mentor_rating = 4.96–5.0` lệch hẳn với `KPI ≈ 70–72` và `attendance ≈ 65–67%`.
3. **`19/19` lỗi** đều rơi vào biên lân cận (`0 ↔ 1` hoặc `1 ↔ 2`), `0` lỗi đối cực `0 ↔ 2`.

### 5.2. Lộ trình Ablation Sạch (`M4-V1` → `M4-V5`, 100% từ `train` + `val`)

*Ký hiệu trạng thái:* `[ ] Chưa chạy` · `[~] Đang thử nghiệm` · `[x] Đã áp dụng (Giữ)` · `[-] Đã thử (Loại bỏ)`

| Mã | Tên Ablation | Trạng thái | Môi trường | Mô tả thay đổi duy nhất | Vấn đề giải quyết *(từ `train`/`val`)* | Kỳ vọng *(tiêu chí đánh giá `val`)* |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **`M4-V1`** | **Regularized Class-Prior / Threshold Tuning** | `[x] Đã áp dụng (Giữ)` | Local CPU | Dò hệ số nhân xác suất `[w0, w1, w2]` có chính quy hóa (shrinkage về `[1, 1, 1]`) trên `m4_val.csv`; chỉ giữ nếu tăng `val Macro-F1` mà **không làm tăng `val NLL`**. | **Quy luật `val` #1:** nới tay ở biên lớp `0 → 1` (`7/7` lỗi lớp `0`). | Giảm lỗi `0 → 1` trên `val`, tăng `val` Macro-F1 nhẹ mà không làm tăng `val` NLL (`≤ 0.390`). |
| **`M4-V5a`** | **Attention-Only LoRA (`q/k/v/o_proj`, `r = 8`)** | `[-] Đã thử (Loại bỏ)` | Colab GPU | Giữ nguyên prompt & siêu tham số của `m4` gốc (`include_feature_hints: false`), chỉ gắn LoRA lên 4 lớp attention với `r = 8, alpha = 16` (`3.69M` tham số). | Chi phí train T4 nặng (`~7.2` phút/epoch, `29.9M` tham số). | Rút ngắn thời gian train/epoch trên T4 (`~5–6` phút) mà giữ `val` MF1/NLL tương đương `m4` (`0.837` / `0.390`). |
| **`M4-V2`** | **Quantitative Feature Hints *(fit trên `train`)*** | `[x] Đã áp dụng (Giữ)` | Colab GPU | Thống kê mean/std chỉ trên `train.csv` (0 rò rỉ nhãn) để chèn vào `serialize_candidate()` bậc chuyên cần theo quy chế gốc (`<60 / 60–75 / >=75`) và độ lệch chuẩn hóa `mentor_rating` vs `kpi_execution_score`. *(Dùng nền `m4` gốc `7` lớp `r=16`.)* | **Quy luật `val` #1 & #2:** `Leniency_Bias` (`mentor_rating` lệch KPI) & đọc ngưỡng số thực chuyên cần. | Cải thiện nhóm `Leniency_Bias` (`9/11` → `10–11/11` trên `val`), hạ `val` NLL và giữ `0` lỗi đối cực. |
| **`M4-V3`** | **Rubric Prompt tổng quát *(nền `M4-V2`, đã khử `test`)*** | `[-] Đã thử (Loại bỏ)` | Colab GPU | Giữ nguyên `M4-V2` (`include_feature_hints: true`, `7` lớp `r=16`), bổ sung `include_rubric: true` (3 dòng hướng dẫn đánh giá khách quan theo 2 trục Hiệu suất × Tiềm năng, không gán nhãn 9-Box, không nhắc từ khóa riêng lẻ). | **Quy luật `val` #2:** `14/16` ca sai của `M4-V2` chưa cân bằng 2 trục (`Cat 2/3/5/8`). | Giảm lỗi `1 → 2` trên `val` (`4` → `≤ 2` ca), tăng `F1` lớp `1` (`> 0.795`) và hạ `val` NLL (`< 0.352`). |
| **`M4-V4`** | **Focal Loss (`γ = 1.5`, nền `M4-V2`)** | `[-] Đã thử (Loại bỏ)` | Colab GPU | Giữ nguyên `M4-V2` (`include_feature_hints: true`, `include_rubric: false`, `max_length: 384`, `7` lớp `r=16`), thay `CrossEntropyLoss` bằng class-weighted Focal Loss (`focal_gamma: 1.5`, tính $p_t$ trực tiếp từ `log_softmax`). | **Quy luật `val` #3:** toàn bộ `19/19` lỗi gốc & `16/16` lỗi `M4-V2` đều nằm ở biên lân cận. | Học rõ hơn ranh giới `0 ↔ 1` và `1 ↔ 2`, tăng `val` MF1 (`> 0.862`) và giữ calibration tốt (`ECE ≤ 0.08`). |
| **`M4-V5b`** | **Multi-Seed Ensemble (`3 seeds`, nền `M4-V2`)** | `[~] Sẵn sàng chạy Colab` | Colab GPU | Giữ nguyên `M4-V2` (`seed=42` đã có), huấn luyện thêm `m4_v2_s123` (`seed=123`) và `m4_v2_s2026` (`seed=2026`), lấy trung bình xác suất đều qua adapter `probability_ensemble`. | Phương sai cao trên tập nhỏ (`val = 116`). | Đo độ ổn định `mean ± std` qua 3 seed, giảm phương sai và giữ/tăng `val` MF1 (`≥ 0.862`) & NLL (`≤ 0.352`). |

**Thứ tự ưu tiên Pha 1 *(đã cập nhật đưa `M4-V5a` lên trước)*:** `M4-V1` (Local CPU) → **`M4-V5a`** (Colab — chốt nền nhanh) → `M4-V2` (Colab) → `M4-V3` (Colab) → `M4-V4` (Colab) → `M4-V5b` (Colab — cuối Pha 1) → **Pha 2: mở `test` đúng 1 lượt**.

---

### 5.3. Bảng theo dõi Pha 1 — Phát triển & Chọn lọc *(Chỉ ghi chỉ số `val`, `N = 116`)*

| Lượt | Mã cấu hình | Vấn đề giải quyết | Kỳ vọng | Trạng thái | `val` Acc | `val` Macro-F1 | `val` `F1 [0, 1, 2]` | `val` NLL ↓ | `val` Brier ↓ | `val` ECE ↓ | `val` CM `[0 / 1 / 2]` | Quyết định trên `val` |
| :---: | :--- | :--- | :--- | :---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- | :---: |
| `0` | **`m4` (Baseline gốc)** | Mốc đối chiếu chuẩn | — | `[x] Mốc chuẩn` | `0.836` | `0.837` | `[0.876, 0.759, 0.875]` | `0.390` | `0.230` | `0.056` | `[[39,7,0],[4,30,4],[0,4,28]]` | **Mốc gốc** |
| `1` | **`M4-V1` (Class-Prior Tuned)** | Nới tay lớp `0 → 1` (`7/7` lỗi lớp `0`) | Giảm `0 → 1`, tăng MF1, `NLL ≤ 0.390` | `[x] Giữ` | `0.845` | **`0.846`** | `[0.879, 0.769, 0.889]` | **`0.367`** | **`0.221`** | **`0.055`** | `[[40,6,0],[5,30,3],[0,4,28]]` | **Giữ** *(CV `0.848`)* |
| `2` | `M4-V5a` (Attn LoRA `r=8`) | Train chậm trên T4 (`~7.2` phút/ep) | Nhanh hơn, giữ MF1/NLL ≈ `m4` | `[-] Loại bỏ` | `0.698` | `0.688` *(train `0.726`)* | — | — | — | — | — | **Loại bỏ** *(underfit mạnh)* |
| `3` | **`M4-V2` (Feature Hints Prompt)** | `Leniency_Bias` & ngưỡng chuyên cần | `Leniency` `10–11/11`, hạ NLL | `[x] Giữ` | **`0.862`** | **`0.862`** | **`[0.899, 0.795, 0.892]`** | **`0.352`** | **`0.204`** | **`0.045`** | `[[40,6,0],[3,31,4],[0,3,29]]` | **Giữ** *(mốc mới)* |
| `4` | `M4-V3` (Rubric Prompt sạch) | Chưa cân bằng 2 trục (`14/16` lỗi `V2`) | Giảm `1 → 2` (`≤ 2`), `F1[1] > 0.795`, `NLL < 0.352` | `[-] Loại bỏ` | `0.836` | `0.831` | `[0.884, 0.743, 0.866]` | `0.476` | `0.263` | `0.079` | `[[42,4,0],[6,26,6],[1,2,29]]` | **Loại bỏ** *(phát sinh `1` lỗi `0↔2`, NLL tăng `+0.124`)* |
| `5` | `M4-V4` (Focal Loss `γ=1.5`) | Lỗi tập trung ở biên lân cận (`16/16`) | `MF1 > 0.862`, `ECE ≤ 0.08` | `[-] Loại bỏ` | `0.836` | `0.837` | `[0.867, 0.753, 0.892]` | `0.359` | `0.221` | **`0.024`** | `[[39,7,0],[5,29,4],[0,3,29]]` | **Loại bỏ** *(ECE tốt nhất, nhưng MF1/NLL thua `V2`)* |
| `6` | `M4-V5b` (3-Seed `M4-V2`) | Phương sai trên tập nhỏ (`val=116`) | Đo `mean ± std`, ổn định NLL/MF1 | `[~] Chờ Colab` | — | — | — | — | — | — | — | — |

---

### 5.4. Bảng kết quả Pha 2 — Mở khóa Tập `test` Đúng 1 Lần *(Niêm phong — chưa chạy)*

> **Trạng thái niêm phong:** *Chỉ điền bảng này **sau khi đã khóa sổ toàn bộ Pha 1**. Tuyệt đối không dùng số liệu ở đây để quay lại sửa mô hình.*

| Mã cấu hình | Vấn đề giải quyết | Kỳ vọng | `test` Acc | `test` Macro-F1 (95% CI) | `Δ test MF1` | `ECE` ↓ | `NLL` ↓ | `Consistent` | `Discrepant` | `Late_Bloomer` (Acc) | Lỗi `0↔2` |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **`m4` (Baseline gốc)** | Mốc đối chiếu chuẩn | — | `0.828` | `0.831` `[0.783, 0.877]` | `0.000` | `0.049` | `0.435` | `0.830` | `0.748` | `0.543` (`93.3%`) | `0` |
| `M4-V1` | Nới tay lớp `0 → 1` (`7/7` lỗi lớp `0`) | Giảm `0 → 1`, tăng MF1, giữ NLL | *(niêm phong)* | *(niêm phong)* | — | — | — | — | — | — | — |
| `M4-V5a` | Train chậm trên T4 (`~7.2` phút/ep) | Nhanh hơn, giữ chất lượng ≈ `m4` | *(niêm phong)* | *(niêm phong)* | — | — | — | — | — | — | — |
| `M4-V2` | `Leniency_Bias` & ngưỡng chuyên cần | Cải thiện lệch pha, hạ NLL | *(niêm phong)* | *(niêm phong)* | — | — | — | — | — | — | — |
| `M4-V3` | Nhầm tròn vai → vượt chuẩn (`1 → 2`) | Giảm `1 → 2`, tăng `F1[1]` | *(niêm phong)* | *(niêm phong)* | — | — | — | — | — | — | — |
| `M4-V4` | Lỗi tập trung ở biên lân cận (`19/19`) | Tăng MF1 biên, giữ calibration | *(niêm phong)* | *(niêm phong)* | — | — | — | — | — | — | — |
| `M4-V5b` | Phương sai trên tập nhỏ (`val=116`) | Giảm phương sai | *(niêm phong)* | *(niêm phong)* | — | — | — | — | — | — | — |

---

### 5.5. Nhật ký chi tiết từng Ablation *(Pha 1)*

#### `[Baseline]` `m4` — TabLLM + 4-bit QLoRA gốc *(Mốc chuẩn — 2026-12-26)*
- **Cấu hình:** `Qwen/Qwen2.5-3B-Instruct`, 4-bit NF4, LoRA `r=16, alpha=32` trên 7 lớp (`q/k/v/o/gate/up/down_proj`), `max_length=384`, `epochs=4`, `patience=2`, `label_smoothing=0.05`, `gradient_checkpointing=true`, prompt tuần tự hóa 14 cột thô + review.
- **Kết quả `val` (`N = 116`):** Acc = `0.836`, Macro-F1 = **`0.837`**, `F1` = `[0.876, 0.759, 0.875]`, NLL = `0.390`, Brier = `0.230`, ECE = `0.056`, CM = `[[39, 7, 0], [4, 30, 4], [0, 4, 28]]`.
- **Phân tích lát cắt trên `val`:** `Consistent` = `77/93`, `Leniency_Bias` = `9/11`, `Strict_Bias` = `8/8`, `Late_Bloomer` = `3/4`.
- **Kết luận:** Dùng làm mốc đối chiếu chuẩn (`Baseline #0`) cho toàn bộ Pha 1.

#### `[M4-V1]` Regularized Class-Prior Calibration *(2026-12-26 — Trạng thái trên `val`: Giữ)*
- **Thay đổi duy nhất so với `m4` gốc:** thêm adapter `class_prior_calibration` ([`class_prior_calibration.py`](../src/benchmark_candidate/adapters/driven/models/class_prior_calibration.py)) nhân xác suất gốc với `[w0, w1, 1.0]` rồi chuẩn hóa lại tổng bằng `1.0` (đăng ký `m4_v1` trong [`configs/benchmark.yaml`](../configs/benchmark.yaml)).
- **Nguyên nhân gốc phát hiện trên `train` + `val`:** phân phối nhãn thật là `train = [0.391, 0.313, 0.295]`, `val = [0.397, 0.328, 0.276]`, nhưng xác suất trung bình `m4` trên `val` chỉ đạt `[0.346, 0.358, 0.296]` (hụt `~5.1%` ở lớp `0`) do `m4` train bằng trọng số ngược tần suất.
- **Tham số chọn trên `val` (`l2_reg = 0.002`):** `weights = [2.6, 1.2, 1.0]` (5-fold CV ổn định trên cả 5 fold: `[2.1, 1.1]`, `[2.8, 1.3]`, `[2.5, 1.2]`, `[3.1, 1.2]`, `[2.5, 1.1]`). Tham chiếu không tune trên `val` (`inv_train_weights = [1.326, 1.062, 1.0]`) cũng giảm `val` NLL `0.390 → 0.379` và Brier `0.230 → 0.226`.
- **Kết quả `val` (`N = 116`):** Acc = **`0.845`** (`+0.009`), Macro-F1 = **`0.846`** (`[0.782, 0.907]`, **`+0.009`**), `F1` = `[0.879, 0.769, 0.889]` *(tăng cả 3 lớp)*, NLL = **`0.367`** (`-0.023`), Brier = **`0.221`** (`-0.009`), ECE = **`0.055`** (`-0.001`), CM = `[[40, 6, 0], [5, 30, 3], [0, 4, 28]]`. Kiểm chứng **5-fold CV trong `val`**: Acc = `0.845`, Macro-F1 = **`0.848`**, NLL = **`0.370`**, Brier = **`0.223`**.
- **Thay đổi trên 3 quy luật lỗi & lát cắt `val`:** lỗi `0 → 1` giảm `7 → 6`, lỗi `1 → 2` giảm `4 → 3`, `0` lỗi đối cực `0 ↔ 2`, xác suất trung bình căn khớp `[0.392, 0.329, 0.279]` so với `[0.397, 0.328, 0.276]`. Lát cắt: `Consistent` `77/93 → 78/93`, `Leniency_Bias` `9/11`, `Strict_Bias` `8/8`, `Late_Bloomer` `3/4`.
- **Quyết định (chỉ dựa trên `val`, `test` vẫn niêm phong):** **Giữ (`[x]`)** — đạt trọn vẹn kỳ vọng, cải thiện đồng thời cả Macro-F1, NLL, Brier và ECE, ổn định qua 5-fold CV nội bộ.

#### `[M4-V5a]` Attention-Only LoRA (`q/k/v/o_proj`, `r = 8`) *(2026-12-26 — Trạng thái trên `val`: Loại bỏ)*
- **Thay đổi duy nhất so với `m4` gốc:** gắn LoRA chỉ lên 4 lớp attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) với `r = 8`, `lora_alpha = 16` (`3,686,400` tham số huấn luyện so với `29,933,568` của `m4`), giữ nguyên prompt gốc (`include_feature_hints = false`).
- **Tiến trình train Colab T4 (`1401.1s` ≈ `23.4` phút, `~339s/epoch`, nhanh hơn `~22%`):**
  - Ep 1: `train_loss = 0.9198`, `val_macro_f1 = 0.6188` (`336.9s`)
  - Ep 2: `train_loss = 0.7356`, `val_macro_f1 = 0.6198` (`341.0s`)
  - Ep 3: `train_loss = 0.6313`, `val_macro_f1 = 0.7262` *best* (`340.7s`)
  - Ep 4: `train_loss = 0.5456`, `val_macro_f1 = 0.7150` (`339.7s`)
- **Kết quả `val` sau `load()` (`bc benchmark --split val`):** Acc = `0.698`, Macro-F1 = **`0.688`** (`[0.597, 0.764]`, giảm **`-0.149`** so với `m4` gốc `0.837`).
- **Phát hiện kỹ thuật đi kèm:** độ lệch `val_macro_f1` giữa lúc `fit()` (`0.7262`) và sau `save() → load()` (`0.688`, `-0.038`) do `load()` trước đó không gọi `prepare_model_for_kbit_training(..., use_gradient_checkpointing=False)` và chưa đặt `use_cache = False` (khiến `RMSNorm`/`lm_head` giữ `float16` thay vì `float32`). Đã vá đồng bộ `dtype` trong `m4_tabllm_lora.py`.
- **Quyết định (chỉ dựa trên `val`, `test` vẫn niêm phong):** **Loại bỏ (`[-]`)** — giảm ~22% thời gian nhưng tụt quá nặng `-0.111` MF1 ngay tại epoch tốt nhất do thiếu năng lực MLP (`gate/up/down_proj`). Quay lại nền **`m4` gốc (`7` lớp LoRA, `r = 16, alpha = 32`)** cho `M4-V2`.

#### `[M4-V2]` Quantitative Feature Hints *(2026-12-26 — Trạng thái trên `val`: Giữ)*
- **Thay đổi duy nhất so với `m4` gốc:** bật `include_feature_hints = true` (giữ nguyên nền `7` lớp LoRA `r = 16, alpha = 32`, kèm bản vá đồng bộ `dtype` trong `load()`). Thống kê `z_gap` fit hoàn toàn trên `train.csv` và chèn 2 dòng `Attendance tier` + `Rating vs KPI gap (z-score)` vào prompt.
- **Kết quả `val` (`N = 116`, predict time `22.24s`):** Acc = **`0.862`** (`+0.026` vs `m4`), Macro-F1 = **`0.862`** (`[0.796, 0.923]`, **`+0.025`** vs `m4`, **`+0.016`** vs `m4_v1`), `F1` = **`[0.899, 0.795, 0.892]`** *(tăng mạnh cả 3 lớp)*, NLL = **`0.352`** (`-0.038`), Brier = **`0.204`** (`-0.026`), ECE = **`0.045`** (`-0.011`), `mean_max_p = 0.907`, `p_max > 0.99 = 2.6%`, CM = `[[40, 6, 0], [3, 31, 4], [0, 3, 29]]` (`0` lỗi đối cực `0 ↔ 2`).
- **Thay đổi trên lát cắt & quy luật lỗi `val`:**
  - `Discrepant` MF1 đạt **`0.921`** (`n=23`); `Late_Bloomer` đạt **`4/4` (`100%`)** (tăng từ `3/4`); `Consistent` tăng `77/93 → 79/93`; `Strict_Bias` giữ `8/8`.
  - `Leniency_Bias` giữ `9/11` ca đúng theo argmax nhưng xác suất đúng cho lớp `1` trên 2 ca khó tăng rõ rệt (`CAND_0280`: `0.239 → 0.462`; `CAND_0286`: `0.218 → 0.310`).
  - Xác suất trung bình là `[0.360, 0.350, 0.290]` (vẫn hơi hụt ở lớp `0` so với `[0.397, 0.328, 0.276]`, mở dư địa kết hợp thêm `M4-V1` sau khi chốt xong Pha 1).
- **Quyết định (chỉ dựa trên `val`, `m4_v2_test.csv` đã lưu thầm và vẫn niêm phong):** **Giữ (`[x]`)** làm **mốc nền mới** cho `M4-V3` và `M4-V4`.

#### `[M4-V3]` Rubric Prompt tổng quát trên nền `M4-V2` *(2026-12-26 — Trạng thái trên `val`: Loại bỏ)*
- **Thay đổi duy nhất so với `M4-V2`:** bật `include_rubric = true` (3 dòng hướng dẫn đánh giá theo 2 trục Hiệu suất × Tiềm năng, `max_length = 448`).
- **Kết quả `val` (`N = 116`):** Acc = `0.836` (`-0.026` vs `m4_v2`), Macro-F1 = **`0.831`** (`-0.031`), `F1` = `[0.884, 0.743, 0.866]` *(tụt cả 3 lớp, đặc biệt lớp `1` `-0.052`)*, NLL = **`0.476`** (`+0.124`), Brier = `0.263` (`+0.059`), ECE = `0.079` (`+0.034`), CM = `[[42, 4, 0], [6, 26, 6], [1, 2, 29]]` (**phát sinh `1` lỗi đối cực `CAND_0311`: `2 → 0`**).
- **Thay đổi trên lát cắt & so sánh ca lỗi với `M4-V2`:**
  - `Discrepant` MF1 tụt `0.921 → 0.882`; `Late_Bloomer` tụt `4/4 → 3/4` (`CAND_0307`: `1 → 0`, `p=[0.87, 0.10, 0.02]`); `Consistent` tụt `79/93 → 77/93`.
  - Sửa được `5` ca (`CAND_0239`, `0244`, `0280`, `0285`, `0302`) nhưng trượt lại **`8` ca** (`CAND_0256`, `0257`, `0258`, `0290`, `0291`, `0307`, `0310`, `0318`).
- **Phân tích nguyên nhân:** câu rubric *"Choose A when performance or potential is insufficient"* khiến LLM phạt quá tay về lớp `0` và bóp nghẹt lớp giữa `1` (`mean_prob` lệch thành `[0.414, 0.289, 0.297]` so với `[0.360, 0.350, 0.290]` của `M4-V2`), làm tăng mạnh NLL và phát sinh lỗi đối cực.
- **Quyết định (chỉ dựa trên `val`, `m4_v3_test.csv` vẫn niêm phong):** **Loại bỏ (`[-]`)** — giữ **`M4-V2`** làm mốc nền cho `M4-V4` (Focal Loss).

#### `[M4-V4]` Focal Loss (`γ = 1.5`) trên nền `M4-V2` *(2026-12-27 — Trạng thái trên `val`: Loại bỏ)*
- **Thay đổi duy nhất so với `M4-V2`:** bật `focal_gamma = 1.5` (giữ nguyên `include_feature_hints = true`, `include_rubric = false`, `max_length = 384`, `7` lớp `r = 16`).
- **Kết quả `val` (`N = 116`):** Acc = `0.836` (`-0.026` vs `m4_v2`), Macro-F1 = **`0.837`** (`-0.025`), `F1` = `[0.867, 0.753, 0.892]`, NLL = `0.359` (`+0.007`), Brier = `0.221` (`+0.017`), **ECE = `0.024`** *(thấp nhất toàn bộ Pha 1, `-0.021` vs `m4_v2`)*, `mean_max_p = 0.843`, `p_max > 0.99 = 5.2%`, CM = `[[39, 7, 0], [5, 29, 4], [0, 3, 29]]` (`0` lỗi đối cực `0 ↔ 2`).
- **Thay đổi trên lát cắt & so sánh ca lỗi với `M4-V2`:**
  - `Discrepant` MF1 tụt `0.921 → 0.882`; `Late_Bloomer` tụt `4/4 → 3/4` (`CAND_0307`: `1 → 0`); `Consistent` tụt `79/93 → 77/93`; `Leniency_Bias` `9/11`; `Strict_Bias` `8/8`.
  - Sửa được `2` ca (`CAND_0239`, `0285`) nhưng trượt lại **`5` ca sát biên** (`CAND_0258 [0.51, 0.48]`, `CAND_0269 [0.41, 0.58]`, `CAND_0270 [0.47, 0.52]`, `CAND_0307`, `CAND_0310`).
- **Phân tích nguyên nhân:** Focal Loss cải thiện mạnh độ hiệu chỉnh xác suất (`ECE = 0.024`, xác suất trung bình `[0.377, 0.343, 0.280]`), nhưng trên tập dữ liệu ít (`n_train = 654`) có nhiễu biên MTurk, việc giảm trọng số các mẫu dễ làm gradient dồn vào vùng biên mơ hồ, gây dao động quanh ngưỡng `0.5` và kéo tụt `Macro-F1`/`NLL`/`Brier` so với `M4-V2`.
- **Quyết định (chỉ dựa trên `val`, `m4_v4_test.csv` vẫn niêm phong):** **Loại bỏ (`[-]`)** — giữ **`M4-V2`** làm cấu hình thắng Pha 1.

<!-- Mẫu ghi báo cáo cho lượt Ablation Pha 1 tiếp theo:
#### `[M4-Vx]` Tên ngắn gọn *(Ngày chạy — Trạng thái trên `val`: Giữ / Loại bỏ)*
- **Thay đổi duy nhất so với mốc trước:** ...
- **Tham số chọn trên `train`/`val`:** ...
- **Kết quả `val` (`N=116`):** Acc = `...`, MF1 = `...` (`Δ = ...`), NLL = `...`, Brier = `...`, ECE = `...`, CM = `...`
- **Thay đổi trên 3 quy luật lỗi `val`:** ...
- **Quyết định (chỉ dựa trên `val`):** Giữ làm mốc mới / Loại bỏ vì ...
-->
