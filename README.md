# End-to-End Knowledge Graph Extraction from Unstructured Text (Text-to-Triples)

> **Học phần:** Xử lý Ngôn ngữ Tự nhiên (Natural Language Processing — UET-VNU)  
> **Đề tài:** Comparative Study of From-Scratch Transformers and Parameter-Efficient Fine-Tuning of Small LLMs on WebNLG+ 2020  
> **Thời gian:** 4 tuần (`16/11/2026` – `13/12/2026`)  
> **Nhóm thực hiện:**
> 1. **Doãn Duy Lợi (`24021549`)** — *Lead: Data Pipeline & Training Strategy*
> 2. **Hoàng Lâm Tùng (`24021661`)** — *Lead: Transformer From-Scratch Core*
> 3. **Nguyễn Chí Phong (`24020268`)** — *Lead: Pretrained LLMs (`< 6B`) Fine-tuning*
> 4. **Bùi Thị Bích Phượng (`24021601`)** — *Lead: Evaluation & KG Fusion*

---

## 📊 Tóm tắt Kết quả Thực nghiệm (WebNLG+ 2020 Test Set, $N = 1{,}779$)

| Mô hình | Params | Micro P | Micro R | Micro F1 | Macro F1 | Exact-Set | Unparseable |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transformer From-Scratch (Improved + Greedy)** | 51.4M | `0.2996` | `0.2953` | **`0.2974`** | `0.2466` | `0.1096` | `0.67%` (12/1,779) |
| **Transformer From-Scratch (Improved + Beam $B=4$)** | 51.4M | `0.3188` | `0.3002` | **`0.3092`** | `0.2528` | `0.1237` | `0.34%` (6/1,779) |
| **Llama-3.1-Nemotron-Nano-4B (QLoRA SFT, $r=64$)** | 4.51B | `0.5320` | `0.5506` | **`0.5411`** | `0.5306` | `0.3142` | `0.00%` (0/1,779) |
| **Qwen3-4B-Instruct-2507 (QLoRA SFT Std, $r=64$)** | 4.02B | `0.5473` | `0.5700` | **`0.5584`** | `0.5522` | `0.3558` | `0.00%` (0/1,779) |
| **Qwen3-4B-Instruct-2507 (QLoRA SFT CoT, $r=64$)** | 4.02B | `0.5633` | `0.5733` | **`0.5683`** | `0.5575` | `0.3485` | `0.06%` (1/1,779) |

- **Cải tiến From-Scratch (Pre-LN + Weight Tying + Curriculum Learning):** giảm `21.96%` tham số (`65.82M → 51.36M`) và giảm `5.37%` validation loss (`1.4652 → 1.3865`); trên 16 domain đã học (`Seen`, $n=966$) đạt **Micro F1 = `0.5239`**.
- **Knowledge Graph Fusion (`outputs/kg/`):** Hợp nhất đa văn bản sau lọc ảo giác thu được **909 nút (entities)** và **2,025 bộ ba (triples)** không trùng lặp (`combined.gexf`, `combined.json`, `combined.png`).

---

## 📌 Cấu trúc Dự án

```text
BTL_NLP/
├── configs/
│   └── config.yaml                     # Cấu hình tập trung (seed=42, paths, model & SFT hyperparameters)
├── data/
│   ├── prepare_webnlg.py               # Tải & tiền xử lý WebNLG+ 2020 (35,426 train / 1,667 val / 1,779 test)
│   ├── dataset.py                      # WebNLGDataset, dynamic padding & Curriculum sampler
│   ├── README.md                       # Hướng dẫn nạp dữ liệu & thống kê splits
│   └── processed/                      # {train, val, test}.{json, csv}
├── tokenizer/
│   ├── train_bpe.py                    # Huấn luyện Custom Byte-Level BPE (14,105 tokens, chỉ trên train split)
│   └── artifacts/                      # tokenizer.json, vocab.json, tokenizer_config.json
├── models/
│   ├── scratch/                        # Nhánh 1: Transformer PyTorch thuần (6 enc/6 dec, Pre-LN, Weight Tying)
│   └── llm_under6b/                    # Nhánh 2: Model survey, prompts, QLoRA SFT & inference cho LLMs < 6B
├── eval/
│   ├── parser.py                       # Triplet Parser & chuẩn hóa định dạng (s | p | o)
│   ├── metrics.py                      # Full-Triple Micro/Macro P/R/F1, Exact-Set, Unparseable Rate
│   ├── hallucination_filter.py         # Heuristic entity grounding & hallucination filtering
│   ├── prediction_io.py                # Chuẩn hóa I/O dự đoán từ các mô hình
│   └── error_analysis.py               # Đánh giá phân tầng (1/2/≥3 triples, domain) & phân tích lỗi
├── kg_fusion/
│   ├── fusion.py                       # Hợp nhất đa văn bản, loại trùng & xuất Knowledge Graph
│   └── visualize.py                    # Trực quan hóa đồ thị tri thức (.gexf / .json / .png)
├── scripts/
│   ├── run_pipeline.py                 # Script điều phối end-to-end (seed cố định, hỗ trợ --stages / --dry-run)
│   ├── reproduce_scratch.py            # Tái lập so sánh Baseline vs Improved Scratch
│   ├── ablation_scratch.py             # Ablation 4 biến thể Pre-LN / Weight Tying
│   ├── sft_qlora.py                    # Huấn luyện QLoRA 4-bit cho Qwen3-4B & Nemotron-4B
│   ├── export_llm_test_predictions.py  # Xuất 1,779 dự đoán tập test chuẩn schema
│   ├── run_webnlg_analysis.py          # Chạy đánh giá tổng hợp, Error Analysis & KG Fusion
│   └── plot_*.py                       # Vẽ biểu đồ Loss curves & sơ đồ khối kiến trúc Pre-LN
├── train_scratch.py                    # Vòng lặp huấn luyện Scratch (Teacher Forcing, Curriculum, AdamW)
├── decode.py                           # Giải mã tự hồi quy Greedy Search & Beam Search (B=4)
├── docs/
│   ├── Report_NLP.tex / Report_NLP.pdf # Báo cáo chuẩn IEEE (tiếng Anh)
│   ├── slides/                         # Slide thuyết trình (.pptx)
│   ├── images/                         # Loss curves, sơ đồ pipeline & sơ đồ Pre-LN
│   ├── BTL_NLP_Proposal_Report.md      # Đề cương kỹ thuật
│   └── WEEKLY_PROGRESS.md              # Bảng theo dõi tiến độ 4 tuần
├── outputs/
│   ├── checkpoints/                    # Training logs, comparison & ablation JSONs
│   ├── predictions/                    # Dự đoán tập test (1,779 mẫu) của Scratch & LLMs
│   ├── evaluation/                     # error_analysis.json
│   └── kg/                             # combined.gexf, combined.json, combined.png
└── tests/                              # Bộ unit tests tự động (pytest)
```

---

## 🚀 Hướng dẫn Cài đặt & Tái lập End-to-End

### 1. Cài đặt Môi trường (Python $\ge$ 3.10)
```bash
pip install -r requirements.txt
```

### 2. Chạy End-to-End qua Script điều phối (`seed=42`)
```bash
# Kiểm tra nhanh các lệnh sẽ thực thi (không chạy nặng)
python scripts/run_pipeline.py --check-only --seed 42

# Chạy smoke-test toàn bộ pipeline (chế độ dry-run)
python scripts/run_pipeline.py --dry-run --seed 42

# Chạy lại phần đánh giá tổng hợp & KG Fusion từ các file predictions đã xuất
python scripts/run_pipeline.py --stages eval --seed 42
```

### 3. Chạy từng bước độc lập
```bash
# Bước 1: Tiền xử lý WebNLG+ 2020 (GEM/web_nlg)
python data/prepare_webnlg.py

# Bước 2: Huấn luyện Custom Byte-Level BPE Tokenizer (CHỈ trên train split)
python tokenizer/train_bpe.py --vocab_size 16000

# Bước 3: Huấn luyện & Giải mã Transformer From-Scratch
python train_scratch.py --config configs/config.yaml --seed 42
python decode.py --checkpoint outputs/checkpoints/scratch_improved/best_model.pt \
    --split test --method beam --beam-size 4 --output outputs/predictions/scratch_beam_test.json

# Bước 4: Fine-tuning & Xuất dự đoán Pretrained LLMs (< 6B, QLoRA 4-bit)
python scripts/sft_qlora.py --config configs/config.yaml
python scripts/export_llm_test_predictions.py

# Bước 5: Đánh giá tổng hợp, Error Analysis & Hợp nhất Knowledge Graph
python scripts/run_webnlg_analysis.py
```

### 4. Kiểm thử Tự động & Kiểm tra Chất lượng Mã nguồn
```bash
python -m pytest -v tests/
python -m ruff check .
python -m ruff format --check .
```

---

## 📄 Chuẩn Giao diện Dữ liệu (Interface Contract)
Mọi mô hình (Transformer From-Scratch & 02 Pretrained LLMs `< 6B`) đều tuân thủ định dạng đầu ra thống nhất:
```text
(Subject1 | Predicate1 | Object1) | (Subject2 | Predicate2 | Object2)
```
Mỗi bộ ba nằm trong cặp ngoặc đơn `(Subject | Predicate | Object)` và phân tách bằng ` | ` hoặc dòng mới, đảm bảo tương thích 100% với `eval/parser.py`, `eval/metrics.py`, `eval/hallucination_filter.py` và `kg_fusion/fusion.py`.
