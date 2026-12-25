# Báo cáo Mô hình M3 — Deep Cross-Modal: DeBERTa-v3 + FT-Transformer + Gated Multimodal Unit (GMU)

- **Mã mô hình:** `m3` (baseline) & `m3_tuned` (ablation) — adapter `m3_deberta_gmu`
- **Nhóm thế hệ:** SOTA #1 (*Deep Cross-Modal Gated Network*)
- **File cài đặt:** [`m3_deberta_gmu.py`](../src/benchmark_candidate/adapters/driven/models/m3_deberta_gmu.py)
- **File cấu hình:** [`colab.yaml`](../configs/colab.yaml) (huấn luyện GPU), [`benchmark.yaml`](../configs/benchmark.yaml) (đánh giá `precomputed`)
- **Notebook huấn luyện:** [`train_m3_colab.ipynb`](../notebooks/train_m3_colab.ipynb)
- **Schema đặc trưng:** [`feature_schema.py`](../src/benchmark_candidate/domain/model/feature_schema.py)
- **So sánh tham chiếu:** [`m1_report.md`](m1_report.md), [`m2_report.md`](m2_report.md)

---

## 1. Cơ sở lý thuyết

M3 đại diện cho trường phái **học sâu giao thoa đa phương thức đầu-cuối (End-to-End Deep Cross-Modal)**: thay vì ghép phẳng đặc trưng (M1) hay tách 2 giai đoạn với encoder đóng băng (M2), M3 học đồng thời hai nhánh biểu diễn rồi trộn chúng bằng **cổng điều tiết phi tuyến GMU** nhằm xử lý mâu thuẫn giữa điểm số và nhận xét văn bản.

### 1.1. Nhánh văn bản — `microsoft/deberta-v3-base`
- Dùng bộ mã hóa **DeBERTa-v3** (`hidden_size = 768`, 12 lớp, disentangled attention, SentencePiece vocabulary ~128k).
- Văn bản được tokenize với `padding=True`, `truncation=True`, `max_length=256`, sau đó áp dụng **masked mean pooling** trên `last_hidden_state` để thu được $h_{\text{text}} \in \mathbb{R}^{768}$.
- Trọng số `text_encoder` luôn được ép về **`torch.float32`** sau khi nạp (`.float()`) để tránh lỗi tràn số `NaN` khi checkpoint Hub/Colab mặc định trả về `torch.float16`.
- Hỗ trợ đóng băng $k$ lớp dưới (`freeze_layers`) nhằm giảm overfitting trên tập dữ liệu nhỏ.

### 1.2. Nhánh dữ liệu bảng — Pre-norm FT-Transformer
- Tiền xử lý `_TabularPreprocessor` chỉ fit trên tập `train`:
  - **11 biến số:** chuẩn hóa z-score `(x - mean) / std` (chặn `std <= 1e-6` về `1.0`).
  - **3 biến phân loại:** ánh xạ từ vựng sang ID nguyên bắt đầu từ `1` (index `0` dành cho giá trị chưa từng gặp).
- Mỗi biến số được chiếu tuyến tính thành token ($x_i W_i + b_i$), mỗi biến phân loại đi qua `nn.Embedding`, ghép thêm token `[CLS]` rồi đi qua `nn.TransformerEncoder` (pre-norm, GELU, `enable_nested_tensor=False`) để thu vector $h_{\text{tab}} \in \mathbb{R}^{d_{\text{token}}}$.

### 1.3. Cơ chế hợp nhất — Gated Multimodal Unit (GMU) & Ablation chống Text Dominance
Sau khi chuẩn hóa hai nhánh bằng `LayerNorm`:

$$t = \tanh(W_t\,\text{Drop}(\text{LN}(h_{\text{text}}))), \quad v = \tanh(W_v\,\text{Drop}(\text{LN}(h_{\text{tab}})))$$

$$z = \sigma\!\left(W_g\,[\text{LN}(h_{\text{text}}) \;\|\; \text{LN}(h_{\text{tab}})]\right), \quad h_{\text{fused}} = z \odot t + (1 - z) \odot v$$

Đầu ra `h_fused` đi qua `LayerNorm → Dropout → Linear(d_fusion, 3)` để sinh logits 3 lớp theo đúng thứ tự `Decision`.

Ở bản ablation **`m3_tuned`**, adapter bật thêm 3 cơ chế chống overfitting và **Text Dominance**:
1. **`label_smoothing`:** làm mềm mục tiêu trong `CrossEntropyLoss` để tránh đẩy logits cực đoan.
2. **`aux_tab_loss_weight`:** thêm đầu phân loại phụ (`tab_aux_head`) trên `h_tab` để ép `FT-Transformer` học tín hiệu bảng độc lập:
   $$\mathcal{L} = \mathcal{L}_{\text{CE}}(\text{logits}, y) + \lambda_{\text{tab}}\,\mathcal{L}_{\text{CE}}(\text{tab\_logits}, y)$$
3. **`text_modality_dropout`:** trong lúc `train()`, ngẫu nhiên zero-out $h_{\text{text}}$ theo xác suất $p$ trên từng mẫu để ngăn mô hình phụ thuộc một chiều vào văn bản.

---

## 2. Cấu hình & Môi trường thực nghiệm

- **Môi trường train:** Google Colab (GPU), cấu hình tại [`configs/colab.yaml`](../configs/colab.yaml).
- **Quy mô dữ liệu:** `train = 654`, `val = 116`, `test = 221` (14 cột tabular + 1 cột text, giống M1–M2).
- **Xử lý phụ thuộc trên Colab:** khóa `protobuf>=7.36.1` trong extra `deep` của [`pyproject.toml`](../pyproject.toml) để khớp gencode của `sentencepiece` (tránh lỗi mismatch với `protobuf 6.33.6` sẵn có trên Colab).
- **Tối ưu hóa:** class-weighted `CrossEntropyLoss`, `AdamW(eps=1e-6)` với differential LR (nhánh `text_encoder` thấp hơn nhánh bảng/GMU/head), cosine schedule (`warmup_ratio = 0.1`), gradient clipping (`max_grad_norm = 1.0`), `amp = "off"`, dừng sớm theo `val` Macro-F1.

### So sánh siêu tham số `m3` (baseline) vs `m3_tuned` (ablation)

| Tham số | `m3` | `m3_tuned` | Mục đích thay đổi |
| :--- | :---: | :---: | :--- |
| `freeze_layers` | `0` | `9` | Đóng băng embeddings + 9/12 layer dưới |
| `text_lr` / `head_lr` | `2e-5` / `3e-4` | `1e-5` / `1.5e-4` | Giảm tốc độ ghi nhớ sớm |
| `ft_d_token` / `ft_n_layers` | `64` / `2` | `32` / `1` | Thu gọn nhánh bảng cho `654` mẫu |
| `d_fusion` | `128` | `64` | Giảm tham số GMU & head |
| `dropout` / `weight_decay` | `0.2` / `0.01` | `0.35` / `0.05` | Tăng regularization |
| `label_smoothing` | `0.0` | `0.08` | Giảm overconfidence |
| `aux_tab_loss_weight` | `0.0` | `0.4` | Chống Text Dominance |
| `text_modality_dropout` | `0.0` | `0.2` | Ép mô hình dùng tín hiệu bảng |
| `epochs` / `patience` | `10` / `4` | `15` / `5` | Đủ thời gian hội tụ khi regularization mạnh |
| `batch_size` / `seed` | `16` / `42` | `16` / `42` | Giữ cố định để so sánh công bằng |

---

## 3. Output & Phân tích kết quả thực nghiệm

Nguồn dữ liệu: [`benchmark_test.md`](../runs/reports/benchmark_test.md), [`experiments.jsonl`](../runs/experiments.jsonl), `runs/predictions/{m3,m3_tuned}_{val,test}.csv`.

### 3.1. Calibration & Khoảng cách `val` → `test`

| Mô hình | `val` Acc | `val` Macro-F1 | `test` Acc | `test` Macro-F1 | Gap (`val − test`) | `mean_max_p` (`test`) | Tỷ lệ `p_max > 0.99` (`test`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m3` | `0.836` | `0.837` | `0.742` | `0.745` | **`0.092`** | `0.945` | **`62.9%`** |
| `m3_tuned` | `0.759` | `0.755` | `0.719` | `0.725` | **`0.030`** | `0.800` | **`0.0%`** |

- **`m3` gốc bị overfitting và overconfidence nặng:** xác suất cực đại trung bình `0.945` (`59.5%` mẫu `val` và `62.9%` mẫu `test` có `p_max > 0.99`), Macro-F1 rớt `9.2` điểm từ `val` sang `test`.
- **`m3_tuned` chữa triệt để cả hai hiện tượng:** gap `val − test` giảm **3 lần** (`0.092 → 0.030`), và `0.0%` mẫu `test` bị đẩy quá `0.99`.

*(Ghi chú dữ liệu: phân bố `Late_Bloomer` ở `test` là **6.8%** (`15/221`), gần gấp đôi `train` (**3.8%**, `25/654`) và `val` (**3.4%**, `4/116`), làm gia tăng chênh lệch `val − test` trên cả M2 lẫn M3.)*

### 3.2. Kết quả chi tiết theo lớp & Ma trận nhầm lẫn (`test`, `N = 221`)

**`m3` (baseline):**

```text
                  Pred 0   Pred 1   Pred 2   | Support
True 0 (End)        54       21        2     |   77
True 1 (Extend)     12       51       13     |   76
True 2 (Convert)     0        9       59     |   68
---------------------------------------------+--------
Tổng dự đoán        66       81       74     |  221
```

| Lớp | Support | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| `0` — `End_No_Offer` | 77 | `0.818` (54/66) | `0.701` (54/77) | `0.755` |
| `1` — `Extend_Internship` | 76 | `0.630` (51/81) | `0.671` (51/76) | `0.650` |
| `2` — `Convert_Fulltime` | 68 | `0.797` (59/74) | `0.868` (59/68) | `0.831` |

**`m3_tuned` (ablation):**

```text
                  Pred 0   Pred 1   Pred 2   | Support
True 0 (End)        52       24        1     |   77
True 1 (Extend)     11       52       13     |   76
True 2 (Convert)     0       13       55     |   68
---------------------------------------------+--------
Tổng dự đoán        63       89       69     |  221
```

| Lớp | Support | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| `0` — `End_No_Offer` | 77 | `0.825` (52/63) | `0.675` (52/77) | `0.743` |
| `1` — `Extend_Internship` | 76 | `0.584` (52/89) | `0.684` (52/76) | `0.630` |
| `2` — `Convert_Fulltime` | 68 | `0.797` (55/69) | `0.809` (55/68) | `0.803` |

### 3.3. Phân tích ca lỗi đối cực & hiện tượng Text Dominance
Khác với M1 và M2 (`0` lỗi đối cực `0 ↔ 2`), `m3` có **2 ca `End_No_Offer` bị đoán thẳng sang `Convert_Fulltime`**:

| `candidate_id` | Dữ liệu bảng nổi bật | Nhận xét (rút gọn) | Dự đoán `m3` | Dự đoán `m3_tuned` |
| :--- | :--- | :--- | :--- | :--- |
| `CAND_0085` | `att=78.08`, `kpi=40.22`, `rating=1.0` | *"...fairly new... ramping up..."* | `Convert_Fulltime` (`p=0.478`, `p_0=0.149`) | `Extend_Internship` (`p=0.541`, `p_2=0.162`, `p_0=0.297`) |
| `CAND_0091` | `att=88.42`, `kpi=60.34`, `rating=1.8` | *"...having some trouble... Let me tell you..."* | `Convert_Fulltime` (`p=0.698`, `p_0=0.002`) | `Extend_Internship` (`p=0.732`, `p_2=0.222`) |

Khi chưa có `aux_tab_loss_weight` và `text_modality_dropout`, `DeBERTa-v3` hội tụ nhanh và lấn át `FT-Transformer` mới khởi tạo ngẫu nhiên, khiến mô hình bỏ qua điểm `KPI`/`mentor_rating` thấp để bám vào cụm từ tích cực/mềm mỏng trong nhận xét. Sau khi thêm cơ chế chống dominance ở `m3_tuned`, xác suất gán nhầm `Convert_Fulltime` giảm mạnh ở cả 2 ca.

### 3.4. Phân tích theo lát cắt `pairing_profile` (`test`)

**`m3` (baseline):**

| Lát cắt | `N` | Accuracy | Weighted-F1 | Macro-F1 | F1 `[0, 1, 2]` | Confusion matrix |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `Consistent` | 182 | `0.764` | `0.768` | `0.759` | `[0.790, 0.637, 0.848]` | `[[47,17,2], [6,36,9], [0,9,56]]` |
| `Discrepant` | 39 | `0.641` | `0.648` | `0.622` | `[0.583, 0.682, 0.600]` | `[[7,4,0], [6,15,4], [0,0,3]]` |
| `Leniency_Bias` | 16 | `0.562` | `0.586` | `0.523` | `[0.706, 0.364, 0.500]` | `[[6,4,0], [1,2,2], [0,0,1]]` |
| `Strict_Bias` | 8 | `0.875` | `0.932` | `0.636`* | `[0.000*, 0.909, 1.000]` | `[[0,0,0], [1,5,0], [0,0,2]]` |
| `Late_Bloomer` | 15 | `0.600` | `0.701` | `0.354`* | `[0.333, 0.727, 0.000*]` | `[[1,0,0], [4,8,2], [0,0,0]]` |

**`m3_tuned` (ablation):**

| Lát cắt | `N` | Accuracy | Weighted-F1 | Macro-F1 | F1 `[0, 1, 2]` | Confusion matrix |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `Consistent` | 182 | `0.720` | `0.728` | `0.717` | `[0.769, 0.576, 0.806]` | `[[45,20,1], [6,34,11], [0,13,52]]` |
| **`Discrepant`** | 39 | **`0.718`** | **`0.720`** | **`0.708`** | `[0.609, 0.766, 0.750]` | `[[7,4,0], [5,18,2], [0,0,3]]` |
| **`Leniency_Bias`** | 16 | **`0.750`** | **`0.765`** | **`0.719`** | `[0.824, 0.667, 0.667]` | `[[7,3,0], [0,4,1], [0,0,1]]` |
| **`Strict_Bias`** | 8 | **`1.000`** | **`1.000`** | **`0.667`**\* | `[0.000*, 1.000, 1.000]` | `[[0,0,0], [0,6,0], [0,0,2]]` |
| `Late_Bloomer` | 15 | `0.533` | `0.649` | `0.232`* | `[0.000, 0.696, 0.000*]` | `[[0,1,0], [5,8,1], [0,0,0]]` |

*(\*Lưu ý: `Strict_Bias` không có mẫu thật/dự đoán lớp `0`, `Late_Bloomer` không có mẫu thật/dự đoán lớp `2`, nên `compute_metrics` gán `F1 = 0.0` cho lớp rỗng rồi chia trung bình 3 lớp.)*

### 3.5. Bảng so sánh tổng hợp M1 vs M2 vs M3 vs M3-Tuned (`test`, `N = 221`)

| Mô hình | Accuracy | Macro-F1 (95% CI) | Weighted-F1 | Consistent (`n=182`) | Discrepant (`n=39`) | Leniency (`n=16`) | Strict (`n=8`) | Late Bloomer (`n=15`) | Lỗi `0 ↔ 2` |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m1` (`tfidf_svm`) | 0.814 | 0.808 `[0.751, 0.858]` | 0.806 | **0.830** | 0.642 | 0.581 | **0.667** | 0.190 | **0** |
| **`m2` (`bert_catboost`)** | **0.814** | **0.817** `[0.766, 0.864]` | **0.815** | 0.819 | **0.757** | 0.663 | **0.667** | **0.356** | **0** |
| `m3` (`deberta_gmu`) | 0.742 | 0.745 `[0.689, 0.801]` | 0.742 | 0.759 | 0.622 | 0.523 | 0.636 | 0.354 | 2 |
| `m3_tuned` (Ablation) | 0.719 | 0.725 `[0.672, 0.782]` | 0.723 | 0.717 | 0.708 | **0.719** | **0.667** | 0.232 | 1 |

---

## 4. Kết luận & Hàm ý cho M4 (`TabLLM + LoRA`)

1. **Giới hạn của Deep End-to-End ở quy mô nhỏ (`n_train = 654`):** cả `m3` (`0.745`) lẫn `m3_tuned` (`0.725`) đều thấp hơn rõ so với `m2` (`0.817`) và `m1` (`0.808`). Kết quả này nhất quán với nhận định học thuật rằng các mạng nơ-ron đa phương thức học từ đầu (`FT-Transformer` + fine-tuned `DeBERTa-v3`) cần lượng dữ liệu lớn hơn đáng kể để vượt qua mô hình tuyến tính và `Transformer + GBDT` trên dữ liệu bảng có ngưỡng cứng.
2. **Bằng chứng tích cực cho cơ chế GMU chống bias:** khi bổ sung `aux_tab_loss_weight`, `text_modality_dropout` và `label_smoothing`, `m3_tuned` đưa **`Leniency_Bias` lên `0.719` (cao nhất cả 4 mô hình)**, tăng `Discrepant` **+0.086** (`0.622 → 0.708`), đưa `Strict_Bias` lên **`1.000` Accuracy**, đồng thời chữa triệt để overconfidence (`62.9% → 0.0%` mẫu có `p_max > 0.99`) và rút gap `val − test` từ `9.2` → `3.0` điểm.
3. **Đánh đổi:** việc siết mạnh quá nhiều regularization cùng lúc gây *underfitting* nhẹ ở nhóm `Consistent` (`0.759 → 0.717`) và `Late_Bloomer` (`0.354 → 0.232`). Không tiếp tục dò nhiều vòng trên cùng tập `test` (`n = 221`) để bảo toàn tính khách quan của benchmark.
4. **Định hướng sang M4 (`TabLLM + LoRA`):** mô hình ngôn ngữ lớn tiền huấn luyện (như `Qwen2.5-3B-Instruct` hoặc `Llama-3.2-3B-Instruct` với QLoRA/LoRA) mang sẵn tri thức suy luận ngôn ngữ và quy tắc tốt hơn nhiều trong chế độ dữ liệu ít (`654` mẫu), là ứng viên chính để kiểm chứng khả năng vượt mốc `0.817` của `m2`.
