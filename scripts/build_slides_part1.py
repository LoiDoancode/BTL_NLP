"""Generate Part 1 presentation slides (Problem Introduction & Data Pipeline) for Doan Duy Loi.

Output: docs/slides/Slides_Part1_Intro_Data_Loi.pptx
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = PROJECT_ROOT / "docs/slides/Slides_Part1_Intro_Data_Loi.pptx"

# Academic Navy / Slate / Teal Palette
NAVY = RGBColor(15, 37, 68)
TEAL = RGBColor(13, 148, 136)
SLATE_DARK = RGBColor(30, 41, 59)
SLATE_MUTED = RGBColor(100, 116, 139)
BG_LIGHT = RGBColor(248, 250, 252)
CARD_BG = RGBColor(255, 255, 255)
BORDER_LIGHT = RGBColor(203, 213, 225)
ACCENT_BLUE = RGBColor(37, 99, 235)
WHITE = RGBColor(255, 255, 255)
ROW_ALT = RGBColor(241, 245, 249)


def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, page_num: int) -> None:
    # Top navy bar
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.1)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Accent teal stripe
    stripe = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.1), Inches(13.333), Inches(0.06)
    )
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = TEAL
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.14), Inches(11.5), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Segoe UI"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    sub = slide.shapes.add_textbox(Inches(0.6), Inches(0.66), Inches(11.5), Inches(0.35))
    stf = sub.text_frame
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.name = "Segoe UI"
    sp.font.size = Pt(12)
    sp.font.color.rgb = RGBColor(203, 213, 225)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(10.0), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fp.text = "BTL NLP (UET-VNU) | End-to-End Knowledge Graph Extraction on WebNLG+ 2020 — Phần 1: Giới thiệu & Dữ liệu"
    fp.font.name = "Segoe UI"
    fp.font.size = Pt(10)
    fp.font.color.rgb = SLATE_MUTED

    pg = slide.shapes.add_textbox(Inches(11.9), Inches(7.08), Inches(0.85), Inches(0.3))
    pp = pg.text_frame.paragraphs[0]
    pp.text = f"{page_num} / 6"
    pp.alignment = PP_ALIGN.RIGHT
    pp.font.name = "Segoe UI"
    pp.font.size = Pt(10)
    pp.font.bold = True
    pp.font.color.rgb = NAVY


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    accent: RGBColor = TEAL,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = BORDER_LIGHT
    card.line.width = Pt(1)
    card.adjustments[0] = 0.04

    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + 0.2), Inches(top + 0.18), Inches(width - 0.4), Inches(height - 0.28)
    )
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = "Segoe UI"
    p0.font.size = Pt(16)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(8)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = "Segoe UI"
        p.font.size = Pt(13)
        p.font.color.rgb = SLATE_DARK
        p.space_after = Pt(6)


def style_table_cell(
    cell,
    text: str,
    font_size: int = 12,
    bold: bool = False,
    color: RGBColor = SLATE_DARK,
    bg: RGBColor | None = None,
    align=PP_ALIGN.CENTER,
) -> None:
    cell.text = ""
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    if bg is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
    p = cell.text_frame.paragraphs[0]
    p.text = text
    p.alignment = align
    p.font.name = "Segoe UI"
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # Slide 1: Cover / Title
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, NAVY)

    accent_band = s1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.85), Inches(13.333), Inches(0.08)
    )
    accent_band.fill.solid()
    accent_band.fill.fore_color.rgb = TEAL
    accent_band.line.fill.background()

    kicker = s1.shapes.add_textbox(Inches(0.8), Inches(0.9), Inches(11.7), Inches(0.4))
    kp = kicker.text_frame.paragraphs[0]
    kp.text = "HỌC PHẦN XỬ LÝ NGÔN NGỮ TỰ NHIÊN (NLP) — UET-VNU"
    kp.font.name = "Segoe UI"
    kp.font.size = Pt(14)
    kp.font.bold = True
    kp.font.color.rgb = TEAL

    title_box = s1.shapes.add_textbox(Inches(0.8), Inches(1.55), Inches(11.7), Inches(2.1))
    ttf = title_box.text_frame
    ttf.word_wrap = True
    tp = ttf.paragraphs[0]
    tp.text = "End-to-End Knowledge Graph Extraction\nfrom Unstructured Text (Text-to-Triples)"
    tp.font.name = "Segoe UI"
    tp.font.size = Pt(38)
    tp.font.bold = True
    tp.font.color.rgb = WHITE

    sub_box = s1.shapes.add_textbox(Inches(0.8), Inches(3.8), Inches(11.7), Inches(1.1))
    stf = sub_box.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = "Comparative Study of From-Scratch Transformers and QLoRA Fine-Tuning of Small LLMs (< 6B) on WebNLG+ 2020"
    sp.font.name = "Segoe UI"
    sp.font.size = Pt(18)
    sp.font.color.rgb = RGBColor(203, 213, 225)

    part_box = s1.shapes.add_textbox(Inches(0.8), Inches(5.05), Inches(11.7), Inches(0.55))
    pp = part_box.text_frame.paragraphs[0]
    pp.text = "Phần 1: Giới thiệu Bài toán, Dữ liệu WebNLG+ 2020 & Chiến lược Huấn luyện  —  Doãn Duy Lợi (24021549)"
    pp.font.name = "Segoe UI"
    pp.font.size = Pt(15)
    pp.font.bold = True
    pp.font.color.rgb = RGBColor(125, 211, 252)

    team_box = s1.shapes.add_textbox(Inches(0.8), Inches(6.1), Inches(11.7), Inches(0.95))
    tmtf = team_box.text_frame
    tmtf.word_wrap = True
    tmp = tmtf.paragraphs[0]
    tmp.text = "Nhóm thực hiện: Doãn Duy Lợi (24021549) · Hoàng Lâm Tùng (24021661) · Nguyễn Chí Phong (24020268) · Bùi Thị Bích Phượng (24021601)"
    tmp.font.name = "Segoe UI"
    tmp.font.size = Pt(13)
    tmp.font.color.rgb = WHITE
    tmp2 = tmtf.add_paragraph()
    tmp2.text = "GitHub: https://github.com/LoiDoancode/BTL_NLP   |   12/2026"
    tmp2.font.name = "Segoe UI"
    tmp2.font.size = Pt(12)
    tmp2.font.color.rgb = RGBColor(148, 163, 184)

    # ------------------------------------------------------------------
    # Slide 2: Problem Statement & Challenges
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2, BG_LIGHT)
    add_header(
        s2,
        "1. Bài toán Text-to-Triples & Thách thức Chính",
        "Chuyển đổi văn bản phi cấu trúc thành bộ ba tri thức (Subject, Predicate, Object)",
        2,
    )

    add_card(
        s2,
        0.6,
        1.4,
        5.9,
        2.55,
        "Định nghĩa Bài toán",
        [
            "Đầu vào: Đoạn văn bản tiếng Anh tự nhiên mô tả một hoặc nhiều sự kiện/thực thể.",
            "Đầu ra: Tập bộ ba chuẩn hóa G = {(s_i, p_i, o_i)} tuân thủ ontology DBpedia.",
            "Hợp nhất đa văn bản: Loại bỏ trùng lặp & bộ ba bịa đặt để xây dựng Knowledge Graph hoàn chỉnh.",
        ],
        accent=NAVY,
    )

    add_card(
        s2,
        6.8,
        1.4,
        5.9,
        2.55,
        "Ví dụ Thực tế (WebNLG+ 2020)",
        [
            'Input: "ENAIRE is the operating organisation for Adolfo Suarez Madrid-Barajas airport, situated 610m above sea level in Alcobendas."',
            "Output Triples (3 bộ ba):",
            "(Adolfo Suárez Madrid–Barajas Airport | operatingOrganisation | ENAIRE)",
            "(Adolfo Suárez Madrid–Barajas Airport | location | Alcobendas)",
            "(Adolfo Suárez Madrid–Barajas Airport | elevationAboveTheSeaLevel | 610.0)",
        ],
        accent=TEAL,
    )

    add_card(
        s2,
        0.6,
        4.2,
        12.1,
        2.6,
        "4 Thách thức Cốt lõi cần Giải quyết",
        [
            "Quan hệ chồng lấn & đa bộ ba: 59.6% mẫu test có ≥ 3 bộ ba; thực thể dùng chung nhiều quan hệ (SEO/EPO).",
            "Chấm điểm Full-Triple khắt khe: Khớp đồng thời cả 3 thành phần (subject, camelCase predicate, object) — sai 1 ký tự cũng bị phạt cả Precision & Recall.",
            "Khái quát hóa Domain & Thực thể mới (Unseen): 45.7% tập test (813/1,779 mẫu) thuộc 3 domain chưa từng xuất hiện khi train.",
            "Ảo giác (Hallucination) & lỗi cú pháp: Mô hình sinh tự hồi quy dễ bịa thực thể hoặc sai định dạng ngoặc/phân cách.",
        ],
        accent=ACCENT_BLUE,
    )

    # ------------------------------------------------------------------
    # Slide 3: System Overview (Two Parallel Tracks)
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3, BG_LIGHT)
    add_header(
        s3,
        "2. Kiến trúc Nghiên cứu Song song (2 Nhánh Mô hình)",
        "So sánh đối chứng giữa Transformer học từ đầu và Fine-tuning Small LLMs (< 6B)",
        3,
    )

    add_card(
        s3,
        0.6,
        1.45,
        5.9,
        3.7,
        "Nhánh 1: Transformer From-Scratch (50%)",
        [
            "Tự cài đặt 100% bằng PyTorch thuần (không dùng nn.Transformer).",
            "Baseline: 6 Encoder / 6 Decoder layers, d_model=512, 8 heads, d_ff=2048 (65.82M params).",
            "Custom Byte-Level BPE Tokenizer (14,105 tokens) train duy nhất trên train split.",
            "Cải tiến: Pre-LN + Weight Tying (-21.96% params → 51.36M) + Label Smoothing + 3-stage Curriculum Learning + Beam Search (B=4).",
            "Kết quả test (1,779 mẫu): Micro F1 = 0.3092 (Seen: 0.5239).",
        ],
        accent=NAVY,
    )

    add_card(
        s3,
        6.8,
        1.45,
        5.9,
        3.7,
        "Nhánh 2: Pretrained LLMs < 6B — QLoRA SFT (50%)",
        [
            "Chọn 2 mô hình 4B khác họ: Qwen3-4B-Instruct-2507 (4.02B) & Llama-3.1-Nemotron-Nano-4B-v1.1 (4.51B).",
            "Lượng tử hóa 4-bit NF4 + LoRA (r=64, α=128) trên 7 linear projections (RTX 4090 24GB).",
            "Cải tiến: Target-Only Loss Masking, Canonical Subject-Order Sorting & Entity-First CoT Prompting.",
            "Ablation đầy đủ: 3-shot vs SFT, LoRA r=16 vs r=64, Std vs CoT.",
            "Kết quả test (1,779 mẫu): Qwen3-4B CoT đạt Micro F1 = 0.5683.",
        ],
        accent=TEAL,
    )

    add_card(
        s3,
        0.6,
        5.38,
        12.1,
        1.48,
        "Đầu ra Thống nhất: Đánh giá, Lọc Ảo giác & Knowledge Graph Fusion",
        [
            "Cùng 1 bộ Parser & Evaluator (Micro/Macro P/R/F1, Exact-Set, Unparseable, phân tầng 1/2/≥3 triples & 19 domains).",
            "Entity Hallucination Filter + Hợp nhất đa văn bản → Knowledge Graph hoàn chỉnh: 909 thực thể (nodes) và 2,025 bộ ba (triples) (.gexf / .json / .png).",
        ],
        accent=ACCENT_BLUE,
    )

    # ------------------------------------------------------------------
    # Slide 4: Dataset Statistics (WebNLG+ 2020)
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4, BG_LIGHT)
    add_header(
        s4,
        "3. Dữ liệu WebNLG+ 2020 (GEM/web_nlg) & Tiền xử lý",
        "Thống kê các tập dữ liệu và phân bố độ phức tạp sau khi làm sạch",
        4,
    )

    # Table 1: Split statistics
    rows, cols = 4, 5
    tbl_shape = s4.shapes.add_table(
        rows, cols, Inches(0.6), Inches(1.45), Inches(12.1), Inches(2.25)
    )
    tbl = tbl_shape.table
    headers = [
        "Tập dữ liệu",
        "Số cặp (Văn bản → Triples)",
        "Tổng số Triples",
        "Số Domain (Category)",
        "Đặc điểm chính",
    ]
    data_rows = [
        ["Train", "35,426", "104,799", "16 (Seen)", "Dùng train Scratch, BPE Tokenizer & SFT LLMs"],
        [
            "Validation",
            "1,667",
            "4,841",
            "16 (Seen)",
            "Chọn best checkpoint & tinh chỉnh siêu tham số",
        ],
        [
            "Test",
            "1,779",
            "5,639",
            "19 (16 Seen + 3 Unseen)",
            "Đánh giá cuối cùng (813 mẫu thuộc 3 domain mới)",
        ],
    ]
    for c, h in enumerate(headers):
        style_table_cell(tbl.cell(0, c), h, font_size=13, bold=True, color=WHITE, bg=NAVY)
    for r, row_vals in enumerate(data_rows, start=1):
        bg = CARD_BG if r % 2 == 1 else ROW_ALT
        for c, val in enumerate(row_vals):
            style_table_cell(
                tbl.cell(r, c),
                val,
                font_size=12,
                bold=(c == 0),
                color=SLATE_DARK,
                bg=bg,
                align=PP_ALIGN.LEFT if c == 4 else PP_ALIGN.CENTER,
            )

    add_card(
        s4,
        0.6,
        3.95,
        5.9,
        2.9,
        "Quy trình Tiền xử lý (data/prepare_webnlg.py)",
        [
            "Trải phẳng (Flattening): Mỗi cách diễn đạt (lex) của cùng tập RDF được tách thành 1 cặp (text, triples) độc lập.",
            "Chuẩn hóa thực thể: Chuyển dấu gạch dưới DBpedia (New_York_City → New York City), xóa ngoặc kép thừa, lọc mẫu rỗng.",
            "Lưu trữ song song .json và .csv kèm metadata (id, category, num_triples) để phục vụ đánh giá phân tầng.",
        ],
        accent=TEAL,
    )

    add_card(
        s4,
        6.8,
        3.95,
        5.9,
        2.9,
        "Phân bố Tập Test (1,779 mẫu)",
        [
            "Theo độ phức tạp: 1 triple (369 mẫu — 20.7%), 2 triples (349 mẫu — 19.6%), ≥ 3 triples (1,061 mẫu — 59.6%).",
            "Theo Domain: 966 mẫu thuộc 16 domain đã thấy (Seen) và 813 mẫu thuộc 3 domain mới hoàn toàn (Unseen: MusicalWork 290, Film 264, Scientist 259).",
            "Tỷ lệ Unseen ở nhóm 1 triple lên tới 65.3% — thách thức lớn cho khả năng khái quát hóa.",
        ],
        accent=ACCENT_BLUE,
    )

    # ------------------------------------------------------------------
    # Slide 5: Interface Contract & Leak-Free BPE Tokenizer
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5, BG_LIGHT)
    add_header(
        s5,
        "4. Chuẩn Hóa Đầu ra & Custom Byte-Level BPE Tokenizer",
        "Đảm bảo tính nhất quán giữa các mô hình và chống rò rỉ dữ liệu (zero leakage)",
        5,
    )

    add_card(
        s5,
        0.6,
        1.45,
        12.1,
        1.9,
        "Chuẩn Giao diện Dữ liệu (Unified Interface Contract)",
        [
            "Định dạng tuần tự hóa thống nhất:  (Subject1 | Predicate1 | Object1) | (Subject2 | Predicate2 | Object2)",
            "Áp dụng chung cho cả Transformer From-Scratch và 2 Pretrained LLMs (< 6B), giúp eval/parser.py & eval/metrics.py đánh giá công bằng, không phụ thuộc mô hình.",
        ],
        accent=NAVY,
    )

    add_card(
        s5,
        0.6,
        3.6,
        5.9,
        3.25,
        "Custom Byte-Level BPE (tokenizer/train_bpe.py)",
        [
            "Chống rò rỉ dữ liệu tuyệt đối: Huấn luyện CHỈ trên tập train split (35,426 cặp text + linearized triples).",
            "Kích thước từ vựng hội tụ: 14,105 subword tokens (ngưỡng mục tiêu 16,000).",
            "5 Special Tokens chuẩn hóa: [PAD]=0, [UNK]=1, [BOS]=2, [EOS]=3, [SEP]=4.",
            "Ưu điểm Byte-Level: Xử lý không lỗi OOV với tên riêng tiếng nước ngoài, số liệu và ký hiệu có dấu.",
        ],
        accent=TEAL,
    )

    add_card(
        s5,
        6.8,
        3.6,
        5.9,
        3.25,
        "DataLoader & Chuẩn hóa Repo Tái lập",
        [
            "Dynamic Padding (data/dataset.py): Đệm theo độ dài lớn nhất trong từng batch (max_length = 256), tiết kiệm VRAM & tăng tốc huấn luyện.",
            "Cố định seed toàn cục (seed = 42) trong configs/config.yaml & scripts/run_pipeline.py.",
            "Đóng gói đầy đủ unit tests (pytest) & CI lint/format (ruff) để mọi thành viên tái lập kết quả 100%.",
        ],
        accent=ACCENT_BLUE,
    )

    # ------------------------------------------------------------------
    # Slide 6: Training Strategy & Scratch Loss Curves
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6, BG_LIGHT)
    add_header(
        s6,
        "5. Chiến lược Huấn luyện & Giải mã cho From-Scratch Transformer",
        "Teacher Forcing, Curriculum Learning 3 giai đoạn và Beam Search (B=4)",
        6,
    )

    add_card(
        s6,
        0.6,
        1.45,
        5.5,
        5.35,
        "Chiến lược Huấn luyện & Giải mã",
        [
            "Vòng lặp chuẩn (train_scratch.py): Teacher Forcing, Cross-Entropy Loss với Label Smoothing (ε = 0.1), AdamW + Noam/Warmup Scheduler, Gradient Clipping.",
            "Curriculum Learning 3 giai đoạn (20 epochs trên Kaggle GPU):",
            "  - Stage 1 (Ep 1–5): Chỉ học câu 1 triple (cấu trúc cơ bản).",
            "  - Stage 2 (Ep 6–10): Mở rộng sang 1–2 triples.",
            "  - Stage 3 (Ep 11–20): Toàn bộ tập train (1–7 triples).",
            "Giải mã tự hồi quy (decode.py): Hỗ trợ Greedy Search và Beam Search (B=4, length_penalty=0.6).",
            "Kết quả: Best Val Loss giảm từ 1.4652 (Baseline) → 1.3865 (Improved, -5.37%), thời gian train giảm từ 100p → 57p.",
        ],
        accent=NAVY,
    )

    img_path = PROJECT_ROOT / "docs/images/scratch_loss_curves.png"
    if img_path.exists():
        img_frame = s6.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.35), Inches(1.45), Inches(6.38), Inches(5.35)
        )
        img_frame.fill.solid()
        img_frame.fill.fore_color.rgb = CARD_BG
        img_frame.line.color.rgb = BORDER_LIGHT
        img_frame.adjustments[0] = 0.03

        s6.shapes.add_picture(str(img_path), Inches(6.5), Inches(1.65), width=Inches(6.08))

        cap = s6.shapes.add_textbox(Inches(6.5), Inches(6.2), Inches(6.08), Inches(0.5))
        ctf = cap.text_frame
        ctf.word_wrap = True
        cp = ctf.paragraphs[0]
        cp.text = "Biểu đồ Training & Validation Loss (20 epochs): Improved (Pre-LN + Weight Tying + Curriculum) hội tụ thấp hơn Baseline (-5.37% val_loss)."
        cp.alignment = PP_ALIGN.CENTER
        cp.font.name = "Segoe UI"
        cp.font.size = Pt(11)
        cp.font.italic = True
        cp.font.color.rgb = SLATE_MUTED

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_PATH)
    print(f"[OK] Saved slides -> {OUT_PATH}")


if __name__ == "__main__":
    build_deck()
