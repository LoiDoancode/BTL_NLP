# 📋 Theo dõi Tiến độ Nhiệm vụ Hàng tuần — BTL NLP

> **Đề tài:** Xây dựng Đồ thị Tri thức từ Văn bản (Text-to-Triples) trên tập dữ liệu WebNLG+ 2020 (`GEM/web_nlg`)  
> **Thời gian thực hiện:** 4 tuần (`16/11/2026` – `13/12/2026`)  
> **Tài liệu tham khảo:** [BTL_NLP_Proposal_Report.md](./BTL_NLP_Proposal_Report.md)

---

## 👥 Danh sách Thành viên & Vai trò

| STT | Họ và tên | MSSV | Vai trò chính (Lead) |
|:---:|-----------|------|----------------------|
| 1 | **Doãn Duy Lợi** | `24021549` | Data Pipeline & Training Strategy |
| 2 | **Hoàng Lâm Tùng** | `24021661` | Transformer From-Scratch Core |
| 3 | **Nguyễn Chí Phong** | `24020268` | Pretrained LLMs Fine-tuning |
| 4 | **Bùi Thị Bích Phượng** | `24021601` | Evaluation & KG Fusion |

---

## 🏷️ Quy ước Trạng thái

- ⬜ **Chưa bắt đầu** (`Not Started`)
- 🔄 **Đang thực hiện** (`In Progress`)
- ✅ **Hoàn thành** (`Done`)
- ⚠️ **Vướng mắc / Cần hỗ trợ** (`Blocked`)

---

## 📊 Tổng quan Tiến độ Theo Tuần

| Tuần | Thời gian | Giai đoạn | Mục tiêu chính | Trạng thái chung | Tiến độ (%) |
|:----:|-----------|-----------|----------------|:----------------:|:-----------:|
| **Tuần 1** | `16/11` – `22/11` | Setup & From-Scratch | Tiền xử lý WebNLG+ 2020, BPE Tokenizer, dựng lõi Transformer Scratch & Baseline | ✅ Hoàn thành | 100% |
| **Tuần 2** | `23/11` – `29/11` | SFT 2 LLMs & Cải tiến | Pipeline QLoRA (`Qwen3-4B`, `Llama-3.1-Nemotron-Nano-4B`), Pre-LN, Weight Tying, CoT Prompting | ✅ Hoàn thành | 100% |
| **Tuần 3** | `30/11` – `06/12` | Đánh giá & KG Fusion | Đo Micro/Macro P/R/F1, Exact-Set, lọc ảo giác, hợp nhất KG, Error Analysis | ✅ Hoàn thành | 100% |
| **Tuần 4** | `07/12` – `13/12` | Báo cáo & Thuyết trình | Hoàn thiện báo cáo IEEE 6 trang (EN), Slide bảo vệ, chuẩn hóa GitHub repo | 🔄 Đang thực hiện | 95% |

---

## 📅 Tuần 1 (`16/11` – `22/11`): Setup & Transformer From-Scratch

**Đầu ra cần đạt (Deliverables):** Checkpoint Baseline Transformer, Log loss huấn luyện, Tokenizer artifact, Khung repo GitHub.

### 1. Doãn Duy Lợi (`24021549`) — *Data Pipeline & Training Strategy*
- [x] Khởi tạo cấu trúc mã nguồn chuẩn trên GitHub repo & cập nhật `README.md`.
- [x] Tải, làm sạch và chuẩn hóa tập dữ liệu WebNLG+ 2020 (`GEM/web_nlg`).
- [x] Huấn luyện Custom BPE Tokenizer (chỉ sử dụng tập `train` split) và lưu artifact.
- [x] Xây dựng khung vòng lặp huấn luyện (`train_scratch.py`): Teacher Forcing, Cross-Entropy Loss, AdamW + Warmup Scheduler.

### 2. Hoàng Lâm Tùng (`24021661`) — *Transformer From-Scratch Core*
- [x] Cài đặt `ScaledDotProductAttention` & `MultiHeadAttention` bằng PyTorch thuần (không dùng `torch.nn.Transformer`).
- [x] Cài đặt `PositionalEncoding` (Sinusoidal) & `FeedForwardNetwork`.
- [x] Cài đặt `Padding Mask` và `Causal Mask`.
- [x] Ghép hoàn chỉnh `EncoderLayer`, `DecoderLayer`, `TransformerEncoder`, `TransformerDecoder` bản Baseline.

### 3. Nguyễn Chí Phong (`24020268`) — *Pretrained LLMs Fine-tuning*
- [x] Chuẩn bị môi trường chạy QLoRA 4-bit (RTX 4090 / Colab T4) & khảo sát VRAM cho `Qwen/Qwen3-4B-Instruct-2507` (4.02B) và `nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1` (4.51B).
- [x] Thiết kế định dạng Prompt chuẩn (Input text $\rightarrow$ Structured Triples) & kiểm tra tokenization trên 2 LLM.
- [x] Chạy thử nghiệm baseline inference (few-shot) để làm mốc đối chiếu trước SFT.

### 4. Bùi Thị Bích Phượng (`24021601`) — *Evaluation & KG Fusion*
- [x] Xây dựng bộ parser chuyển đổi chuỗi output sinh ra thành danh sách bộ ba `(subject, predicate, object)`.
- [x] Cài đặt bộ tính toán metric chuẩn: Full-Triple Micro/Macro Precision, Recall, F1 và Exact-Set Accuracy.
- [x] Kiểm thử unit test cho parser & evaluator trên các mẫu ground-truth của WebNLG+.

### 📝 Tổng kết Tuần 1
| Thành viên | Trạng thái | % Hoàn thành | Sản phẩm / Link Commit | Ghi chú / Vướng mắc |
|------------|:----------:|:------------:|------------------------|---------------------|
| Doãn Duy Lợi | ✅ | 100% | `data/prepare_webnlg.py`, `tokenizer/train_bpe.py`, `train_scratch.py`, `data/README.md` | Hoàn thành sớm trước hạn bàn giao 19/11 & 21/11 |
| Hoàng Lâm Tùng | ✅ | 100% | `models/scratch/*`, `tests/test_scratch_core.py` | Đã hoàn thiện core Transformer, Pre-LN, Weight Tying, unit tests & tương thích `train_scratch.py` |
| Nguyễn Chí Phong | ✅ | 100% | `configs/config.yaml`, `models/llm_under6b/*` (`50801c7`) | Chốt 2 LLM `< 6B` (`Qwen3-4B-Instruct-2507` & `Llama-3.1-Nemotron-Nano-4B-v1.1`), đo VRAM 4-bit trên RTX 4090 & chạy baseline few-shot (`Qwen3-4B` Micro F1 = 0.2706) |
| Bùi Thị Bích Phượng | ✅ | 100% | `eval/parser.py`, `eval/metrics.py`, `eval/hallucination_filter.py`, `tests/test_eval_parser.py`, `tests/test_metrics.py` (`267f79d`) | Đã hoàn thiện parser, metrics, hallucination filter & pass toàn bộ unit tests |

---

## 📅 Tuần 2 (`23/11` – `29/11`): SFT 2 LLMs & Cải tiến Kiến trúc

**Đầu ra cần đạt (Deliverables):** Adapters LoRA đã lưu (`Qwen2.5-3B` & `Llama-3.2-3B`), Checkpoint Transformer cải tiến, Bảng loss so sánh.

### 1. Doãn Duy Lợi (`24021549`) — *Data Pipeline & Training Strategy*
- [x] Hoàn thiện module giải mã tự hồi quy: Greedy Search và Beam Search ($B=4$).
- [x] Triển khai chiến lược Curriculum Learning (lập lịch huấn luyện theo độ phức tạp 1, 2, $\ge 3$ triples).
- [x] Chạy huấn luyện Transformer cải tiến & lưu log loss so sánh với bản Baseline.

### 2. Hoàng Lâm Tùng (`24021661`) — *Transformer From-Scratch Core*
- [x] Tích hợp cải tiến **Pre-LayerNorm (Pre-LN)** vào các khối Encoder/Decoder.
- [x] Tích hợp cải tiến **Weight Tying** giữa embedding và linear projection đầu ra.
- [x] Kiểm tra gradient flow, ổn định hội tụ và hỗ trợ debug huấn luyện cùng Data/Training Lead.

### 3. Nguyễn Chí Phong (`24020268`) — *Pretrained LLMs Fine-tuning*
- [x] Xây dựng pipeline SFT & QLoRA hoàn chỉnh cho `Qwen/Qwen3-4B-Instruct-2507` và `nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1`.
- [x] Triển khai kỹ thuật **Target-only Loss Masking** (chỉ tính loss trên phần output triples).
- [x] Thử nghiệm **Entity-Guided CoT Prompting** & tinh chỉnh siêu tham số LoRA ($r$, $\alpha$, lr, scheduler).
- [x] Lưu lại các LoRA adapters tốt nhất & ghi nhận chi phí phần cứng (Peak VRAM, thời gian train).

### 4. Bùi Thị Bích Phượng (`24021601`) — *Evaluation & KG Fusion*
- [x] Xây dựng **Entity Hallucination Filter** (bộ lọc loại bỏ bộ ba chứa thực thể/quan hệ bịa đặt).
- [x] Thiết kế và cài đặt module **Knowledge Graph Fusion** (hợp nhất bộ ba từ nhiều câu, loại bỏ trùng lặp).
- [x] Chạy đánh giá sơ bộ trên checkpoint Tuần 1 & các kết quả đầu ra đầu tiên của Tuần 2.

### 📝 Tổng kết Tuần 2
| Thành viên | Trạng thái | % Hoàn thành | Sản phẩm / Link Commit | Ghi chú / Vướng mắc |
|------------|:----------:|:------------:|------------------------|---------------------|
| Doãn Duy Lợi | ✅ | 100% | `decode.py`, `train_scratch.py`, `scripts/compare_scratch_runs.py`, `tests/test_decode_and_curriculum.py`, `outputs/checkpoints/scratch_comparison.json` | Đã hoàn thiện Greedy & Beam Search ($B=4$), Curriculum Learning 3 giai đoạn (1 → 1-2 → full), và chạy so sánh Baseline vs Improved (`val_loss` giảm `9.3493` → `8.8163`, `-5.70%`) |
| Hoàng Lâm Tùng | ✅ | 100% | `models/scratch/*`, `tests/test_scratch_core.py` | Đã hoàn thiện Pre-LN, Weight Tying (giảm `23.86%` tham số ở cấu hình chuẩn `512/6L`), kiểm tra gradient flow 6-layer & hội tụ ổn định với Label Smoothing |
| Nguyễn Chí Phong | ✅ | 100% | `scripts/sft_qlora.py`, `scripts/compare_llm_runs.py`, `outputs/checkpoints/llm_comparison.json` | Hoàn tất SFT QLoRA full `35,426` mẫu trên RTX 4090: `Qwen3-4B_cot` tốt nhất (`val_loss=0.01298`, Micro F1 `0.5683`, `13.45 GB` VRAM), `Qwen3-4B_std` (`0.5584`), `Qwen3-4B_r16` (`0.5536`), `Nemotron-4B_std` (`0.5411`) |
| Bùi Thị Bích Phượng | ✅ | 100% | `eval/hallucination_filter.py`, `kg_fusion/fusion.py`, `tests/test_hallucination_and_prompts.py`, `tests/test_kg_fusion.py` (`b8ada17`) | Hoàn thiện Entity Hallucination Filter, KG Fusion, bộ unit test & chạy đánh giá sơ bộ |

---

## 📅 Tuần 3 (`30/11` – `06/12`): Đánh giá Toàn diện & KG Fusion

**Đầu ra cần đạt (Deliverables):** Bảng số liệu thực nghiệm đầy đủ (3 mô hình), Biểu đồ KG trực quan (`.gexf`/`.json`), Báo cáo Error Analysis.

### 1. Doãn Duy Lợi (`24021549`) — *Data Pipeline & Training Strategy*
- [x] Chốt kết quả cuối cùng của mô hình Transformer From-Scratch (điều chỉnh Beam Search / Decoding nếu cần).
- [x] Tổng hợp đồ thị Training/Validation Loss của Transformer Scratch (Baseline vs. Pre-LN + Weight Tying + Curriculum).
- [x] Đóng băng code data pipeline & chuẩn bị script tái lập kết quả (`reproduce`).

### 2. Hoàng Lâm Tùng (`24021661`) — *Transformer From-Scratch Core*
- [x] Thực hiện ablation study nhỏ (nếu cần) cho các thành phần Pre-LN / Weight Tying.
- [x] Vẽ sơ đồ khối kiến trúc Transformer Pre-LN chuẩn để đưa vào báo cáo IEEE & Slide.
- [x] Review code lõi Transformer, bổ sung docstring và type hints rõ ràng.

### 3. Nguyễn Chí Phong (`24020268`) — *Pretrained LLMs Fine-tuning*
- [x] Sinh dự đoán trên toàn bộ tập test WebNLG+ 2020 cho `Qwen3-4B-Instruct-2507` và `Llama-3.1-Nemotron-Nano-4B-v1.1`.
- [x] Hoàn thiện bảng đo đạc tài nguyên phần cứng (Peak GPU VRAM, training time, inference latency).
- [x] Tổng hợp bảng siêu tham số tối ưu của 2 mô hình để đưa vào Mục IV.B & IV.C.

### 4. Bùi Thị Bích Phượng (`24021601`) — *Evaluation & KG Fusion*
- [x] Hoàn thiện module **Knowledge Graph Fusion** (`kg_fusion/fusion.py`, chuyển tiếp từ Tuần 2) & tích hợp với `eval/hallucination_filter.py`.
- [x] Chạy đánh giá tổng hợp 3 mô hình (From-Scratch vs. `Qwen3-4B` vs. `Nemotron-4B`): Micro/Macro P, R, F1, Exact-Set.
- [x] Thống kê phân tầng theo số lượng bộ ba (`1`, `2`, `>= 3` triples) và theo domain/category.
- [x] Xuất đồ thị tri thức hoàn chỉnh sang định dạng `.gexf` / `.json` và tạo hình ảnh trực quan hóa KG.
- [x] Thực hiện **Error Analysis** định tính (hallucination, lỗi cú pháp parse, thiếu quan hệ).

### 📝 Tổng kết Tuần 3
| Thành viên | Trạng thái | % Hoàn thành | Sản phẩm / Link Commit | Ghi chú / Vướng mắc |
|------------|:----------:|:------------:|------------------------|---------------------|
| Doãn Duy Lợi | ✅ | 100% | `scripts/plot_scratch_loss.py`, `scripts/reproduce_scratch.py`, `docs/images/scratch_loss_curves.png`, `outputs/predictions/scratch_beam_test.json` | Chốt kết quả Scratch 20-epoch (`val_loss`: `1.4652` → `1.3865`, `-5.37%`), xuất đủ `1,779` predictions tập test (Micro F1 `0.3092`), đồ thị Loss & script tái lập |
| Hoàng Lâm Tùng | ✅ | 100% | `docs/Report_NLP.tex` (Section IV.A), `docs/slides/BTL_NLP_Slides.pptx` (Slide 5–6), `docs/images/transformer_preln_architecture.{png,svg}` | Hoàn tất Section IV.A (công thức Attention/PE/Pre-LN, sơ đồ khối Pre-LN, số liệu Weight Tying & ablation) và rà soát hoàn thiện Slide 5–6 kèm speaker notes |
| Nguyễn Chí Phong | ✅ | 100% | `scripts/export_llm_test_predictions.py`, `scripts/plot_llm_loss.py`, `outputs/predictions/{qwen3_4b_cot,qwen3_4b_std,nemotron_4b_std}_test.json`, `outputs/checkpoints/llm_week3_report.json`, `docs/images/llm_loss_curves.png` | Xuất full `1,779` predictions tập test chuẩn schema bàn giao Phượng, đối chiếu `eval/*` chính thức (`Qwen3-4B_cot` F1 `0.5683`, `Nemotron-4B_std` F1 `0.5413`), xuất biểu đồ Loss & bảng phần cứng/siêu tham số |
| Bùi Thị Bích Phượng | ✅ | 100% | `eval/error_analysis.py`, `kg_fusion/visualize.py`, `scripts/run_webnlg_analysis.py`, `outputs/evaluation/error_analysis.json`, `outputs/kg/combined.{gexf,json,png}` (`b8ada17`) | Hoàn tất đánh giá 3 mô hình, thống kê phân tầng 1/2/$\ge 3$ triples & Seen/Unseen, xuất KG hợp nhất (`909` nút, `2,025` bộ ba) & Error Analysis |

---

## 📅 Tuần 4 (`07/12` – `13/12`): Báo cáo IEEE & Slide Thuyết trình

**Đầu ra cần đạt (Deliverables):** File PDF báo cáo IEEE (tiếng Anh, $\ge 6$ trang), Slide `.pptx`, GitHub repo chuẩn hóa có thể tái lập.

### 1. Doãn Duy Lợi (`24021549`) — *Data Pipeline & Training Strategy*
- [x] Viết **Section I (Abstract)**, **Section II (Introduction)**, **Section III (Related Work)** báo cáo IEEE.
- [x] Chuẩn hóa toàn bộ cấu trúc GitHub repo (seed cố định, `requirements.txt`, script chạy end-to-end, `README.md`).
- [x] Thiết kế Slide phần Giới thiệu bài toán & Dữ liệu.

### 2. Hoàng Lâm Tùng (`24021661`) — *Transformer From-Scratch Core*
- [x] Viết **Section IV.A (Methodology — From-Scratch Transformer)** với công thức toán học & sơ đồ khối Pre-LN.
- [x] Thiết kế Slide phần Kiến trúc Transformer Scratch.

### 3. Nguyễn Chí Phong (`24020268`) — *Pretrained LLMs Fine-tuning*
- [x] Viết **Section IV.B & IV.C (Pretrained LLMs, QLoRA, Loss Masking & Prompting)** kèm bảng siêu tham số & chi phí GPU.
- [x] Thiết kế Slide phần Fine-tuning Pretrained LLMs.

### 4. Bùi Thị Bích Phượng (`24021601`) — *Evaluation & KG Fusion*
- [x] Viết **Section V (Experiments & Results)**, **Section VI (Discussion & Error Analysis)**, **Section VII (Conclusion)**.
- [x] Thiết kế Slide phần Thực nghiệm, Phân tích lỗi & Demo KG.

### 🤝 Công việc chung cả nhóm (Tuần 4)
- [x] Rà soát chéo toàn bộ bài báo IEEE (format 2 cột, citation, hình ảnh, độ dài tối thiểu 6 trang).
- [x] Ghép và thống nhất giao diện Slide thuyết trình (`.pptx`).
- [ ] Tổng duyệt thuyết trình thử (dry-run) và kiểm tra demo.

### 📝 Tổng kết Tuần 4
| Thành viên | Trạng thái | % Hoàn thành | Sản phẩm / Link Commit | Ghi chú / Vướng mắc |
|------------|:----------:|:------------:|------------------------|---------------------|
| Doãn Duy Lợi | ✅ | 100% | `docs/Report_NLP.{tex,pdf}`, `README.md`, `scripts/run_pipeline.py`, `docs/slides/BTL_NLP_Slides.pptx` | Hoàn tất Section I–III, IV.A + compile PDF 7 trang, chuẩn hóa repo & `run_pipeline.py`, hoàn thành khung 16 slide chuẩn mẫu UET-VNU & nội dung phần Lợi (Slide 2–4, 11, 14) |
| Hoàng Lâm Tùng | ✅ | 100% | `docs/Report_NLP.tex` (Section IV.A), `docs/slides/BTL_NLP_Slides.pptx` (Slide 5–6), `docs/images/transformer_preln_architecture.{png,svg}` | Hoàn tất Section IV.A (công thức Attention/PE/Pre-LN, sơ đồ khối Pre-LN, số liệu Weight Tying & ablation) và rà soát hoàn thiện Slide 5–6 kèm speaker notes |
| Nguyễn Chí Phong | ✅ | 100% | `docs/Report_NLP.{tex,pdf}`, `docs/slides/BTL_NLP_Slides.pptx` | Hoàn tất Section IV.B–IV.C (Pretrained LLMs `< 6B`, QLoRA, Loss Masking, CoT, 2 bảng số liệu & `llm_loss_curves.png`) và hoàn thiện Slide phần LLMs (Slide 7–9, 11) |
| Bùi Thị Bích Phượng | ✅ | 100% | `docs/Report_NLP.{tex,pdf}` (`fd59600`, `5846061`), `docs/slides/BTL_NLP_Slides.pptx` | Hoàn tất Section V–VII (Experiments, Error Analysis, KG Fusion, Conclusion) và nội dung Slide 10–13, 15 |

---

## 🗒️ Nhật ký Họp nhóm & Vướng mắc (Blockers)

| Ngày | Nội dung trao đổi chính | Vướng mắc (Blockers) | Hướng xử lý / Người phụ trách |
|------|--------------------------|----------------------|-------------------------------|
| `15/11/2026` | Khởi tạo file theo dõi tiến độ tuần cho 4 thành viên | — | Cả nhóm cập nhật checklist sau mỗi mốc công việc |
| `16/12/2026` | Rà soát hoàn thiện cuối cùng: xóa 9 hộp `NOTE SỬA SLIDE`, điền nội dung Demo (Slide 8) & Hạn chế (Slide 15), xóa bản `docs/report.pdf` thừa, đồng bộ tiến độ Tuần 2–4 | Còn bước tổng duyệt thuyết trình (dry-run) & merge nhánh `Loi` vào `main` | Cả nhóm chạy dry-run và merge chốt nhánh `main` trước buổi bảo vệ |
