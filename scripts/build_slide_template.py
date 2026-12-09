"""Generate the unified UET-VNU team slide deck template (16 slides) for BTL NLP.

Matches the clean UET-VNU academic slide layout (royal blue #0055A5, white canvas,
soft blue rounded cards, chapter kickers, structured tables, demo divider, team table,
conclusion, and thank-you slide) with clear skeleton placeholders so each member can
fill in their detailed content next week.

Output: docs/slides/BTL_NLP_Slide_Template.pptx
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = PROJECT_ROOT / "docs/slides/BTL_NLP_Slide_Template.pptx"

# UET-VNU Academic Palette (matching reference template)
UET_BLUE = RGBColor(0, 85, 165)
UET_DARK = RGBColor(10, 52, 108)
UET_LIGHT_BG = RGBColor(238, 246, 252)
UET_BORDER = RGBColor(0, 112, 192)
TEXT_DARK = RGBColor(30, 41, 59)
TEXT_MUTED = RGBColor(100, 116, 139)
WHITE = RGBColor(255, 255, 255)
ROW_ALT = RGBColor(244, 248, 252)
PLACEHOLDER_BG = RGBColor(248, 250, 252)
PLACEHOLDER_BORDER = RGBColor(148, 163, 184)
BADGE_BG = RGBColor(219, 234, 254)

TOTAL_SLIDES = 16


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_chapter_header(
    slide, chapter_kicker: str, title: str, page_num: int, owner: str | None = None
) -> None:
    """Standard white content-slide header matching the reference template."""
    # Top thin blue bar
    top_bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08)
    )
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = UET_BLUE
    top_bar.line.fill.background()

    # Kicker
    kb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(9.5), Inches(0.32))
    kp = kb.text_frame.paragraphs[0]
    kp.text = chapter_kicker
    kp.font.name = "Segoe UI"
    kp.font.size = Pt(11)
    kp.font.bold = True
    kp.font.color.rgb = UET_BLUE

    # Owner badge on top-right so teammates immediately see who owns this slide
    if owner:
        badge = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.95), Inches(0.22), Inches(2.85), Inches(0.36)
        )
        badge.fill.solid()
        badge.fill.fore_color.rgb = BADGE_BG
        badge.line.color.rgb = UET_BORDER
        badge.line.width = Pt(0.75)
        badge.adjustments[0] = 0.25
        bp = badge.text_frame.paragraphs[0]
        bp.text = f"Phụ trách: {owner}"
        bp.alignment = PP_ALIGN.CENTER
        bp.font.name = "Segoe UI"
        bp.font.size = Pt(10.5)
        bp.font.bold = True
        bp.font.color.rgb = UET_DARK

    # Main title
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.50), Inches(12.2), Inches(0.55))
    tp = tb.text_frame.paragraphs[0]
    tp.text = title
    tp.font.name = "Segoe UI"
    tp.font.size = Pt(24)
    tp.font.bold = True
    tp.font.color.rgb = TEXT_DARK

    # Subtle divider line under header
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.10), Inches(12.23), Inches(0.025)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = UET_BORDER
    line.line.fill.background()

    # Page number (bottom-right)
    pg = slide.shapes.add_textbox(Inches(12.1), Inches(7.05), Inches(0.7), Inches(0.3))
    pp = pg.text_frame.paragraphs[0]
    pp.text = str(page_num)
    pp.alignment = PP_ALIGN.RIGHT
    pp.font.name = "Segoe UI"
    pp.font.size = Pt(11)
    pp.font.bold = True
    pp.font.color.rgb = TEXT_MUTED


def add_blue_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str,
    items: list[str],
    fill_color: RGBColor = UET_LIGHT_BG,
    border_color: RGBColor = UET_BORDER,
    heading_size: int = 14,
    body_size: int = 12,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.fill.solid()
    box.fill.fore_color.rgb = fill_color
    box.line.color.rgb = border_color
    box.line.width = Pt(1.25)
    box.adjustments[0] = 0.04

    tb = slide.shapes.add_textbox(
        Inches(left + 0.18), Inches(top + 0.12), Inches(width - 0.36), Inches(height - 0.22)
    )
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.name = "Segoe UI"
    p0.font.size = Pt(heading_size)
    p0.font.bold = True
    p0.font.color.rgb = UET_BLUE
    p0.space_after = Pt(6)

    for item in items:
        p = tf.add_paragraph()
        p.text = item
        p.font.name = "Segoe UI"
        p.font.size = Pt(body_size)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(4)


def add_placeholder_box(
    slide, left: float, top: float, width: float, height: float, label: str
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.fill.solid()
    box.fill.fore_color.rgb = PLACEHOLDER_BG
    box.line.color.rgb = PLACEHOLDER_BORDER
    box.line.width = Pt(1.2)
    box.adjustments[0] = 0.04
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = label
    p.alignment = PP_ALIGN.CENTER
    p.font.name = "Segoe UI"
    p.font.size = Pt(12)
    p.font.italic = True
    p.font.color.rgb = TEXT_MUTED


def style_cell(
    cell,
    text: str,
    size: int = 11,
    bold: bool = False,
    color: RGBColor = TEXT_DARK,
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
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color


def add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_size: int = 11,
    left_align_cols: set[int] | None = None,
) -> None:
    left_align_cols = left_align_cols or set()
    shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)

    for c, h in enumerate(headers):
        style_cell(tbl.cell(0, c), h, size=font_size, bold=True, color=WHITE, bg=UET_BLUE)
    for r, row in enumerate(rows, start=1):
        bg = WHITE if r % 2 == 1 else ROW_ALT
        for c, val in enumerate(row):
            align = PP_ALIGN.LEFT if c in left_align_cols else PP_ALIGN.CENTER
            style_cell(
                tbl.cell(r, c),
                val,
                size=font_size,
                bold=(c == 0),
                color=TEXT_DARK,
                bg=bg,
                align=align,
            )


def build_template() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: COVER (Chuẩn UET-VNU y hệt mẫu)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, WHITE)

    # Top & bottom UET accent bars
    for y in (0.0, 7.36):
        bar = s1.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(0), Inches(y), Inches(13.333), Inches(0.14)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = UET_BLUE
        bar.line.fill.background()

    # Clean UET-VNU circular emblem (matching sample Slide 1) + University header
    outer_ring = s1.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(0.75), Inches(0.42), Inches(1.12), Inches(1.12)
    )
    outer_ring.fill.solid()
    outer_ring.fill.fore_color.rgb = UET_BLUE
    outer_ring.line.fill.background()

    inner_ring = s1.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(0.83), Inches(0.50), Inches(0.96), Inches(0.96)
    )
    inner_ring.fill.solid()
    inner_ring.fill.fore_color.rgb = WHITE
    inner_ring.line.color.rgb = UET_BLUE
    inner_ring.line.width = Pt(1.5)

    core_badge = s1.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(0.91), Inches(0.58), Inches(0.80), Inches(0.80)
    )
    core_badge.fill.solid()
    core_badge.fill.fore_color.rgb = UET_BLUE
    core_badge.line.fill.background()
    lp = core_badge.text_frame.paragraphs[0]
    lp.text = "UET\nVNU"
    lp.alignment = PP_ALIGN.CENTER
    lp.font.name = "Segoe UI"
    lp.font.size = Pt(11)
    lp.font.bold = True
    lp.font.color.rgb = WHITE

    uet_tb = s1.shapes.add_textbox(Inches(2.05), Inches(0.52), Inches(9.5), Inches(0.95))
    utf = uet_tb.text_frame
    p1 = utf.paragraphs[0]
    p1.text = "ĐẠI HỌC QUỐC GIA HÀ NỘI"
    p1.font.name = "Segoe UI"
    p1.font.size = Pt(18)
    p1.font.bold = True
    p1.font.color.rgb = UET_BLUE
    p2 = utf.add_paragraph()
    p2.text = "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ"
    p2.font.name = "Segoe UI"
    p2.font.size = Pt(20)
    p2.font.bold = True
    p2.font.color.rgb = UET_BLUE

    # Course line
    course_tb = s1.shapes.add_textbox(Inches(0.75), Inches(1.85), Inches(11.8), Inches(0.4))
    cp = course_tb.text_frame.paragraphs[0]
    cp.text = "MÔN HỌC: XỬ LÝ NGÔN NGỮ TỰ NHIÊN (NATURAL LANGUAGE PROCESSING)"
    cp.font.name = "Segoe UI"
    cp.font.size = Pt(13)
    cp.font.bold = True
    cp.font.color.rgb = TEXT_MUTED

    # Big topic title
    big_tb = s1.shapes.add_textbox(Inches(0.75), Inches(2.35), Inches(11.8), Inches(0.9))
    bp = big_tb.text_frame.paragraphs[0]
    bp.text = "TEXT-TO-TRIPLES & KNOWLEDGE GRAPH"
    bp.font.name = "Segoe UI"
    bp.font.size = Pt(34)
    bp.font.bold = True
    bp.font.color.rgb = UET_BLUE

    # Subtitle
    sub_tb = s1.shapes.add_textbox(Inches(0.75), Inches(3.25), Inches(11.8), Inches(1.0))
    stf = sub_tb.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.text = (
        "XÂY DỰNG ĐỒ THỊ TRI THỨC TỪ VĂN BẢN BẰNG TRANSFORMER HỌC TỪ ĐẦU\n"
        "VÀ FINE-TUNING PRETRAINED LLMs (< 6B) TRÊN TẬP DỮ LIỆU WEBNLG+ 2020"
    )
    sp.font.name = "Segoe UI"
    sp.font.size = Pt(18)
    sp.font.bold = True
    sp.font.color.rgb = TEXT_DARK

    # Metadata card (matching sample Slide 1 layout)
    add_blue_box(
        s1,
        0.75,
        4.48,
        11.8,
        2.15,
        "NHÓM THỰC HIỆN — BTL NLP (UET-VNU)",
        [
            "•  Nhóm trưởng: Doãn Duy Lợi (24021549)",
            "•  Thành viên: Hoàng Lâm Tùng (24021661), Nguyễn Chí Phong (24020268), Bùi Thị Bích Phượng (24021601)",
            "•  Dữ liệu chuẩn: WebNLG+ 2020 (GEM/web_nlg) — 35,426 train / 1,667 val / 1,779 test",
            "•  Sản phẩm: github.com/LoiDoancode/BTL_NLP",
        ],
        heading_size=13,
        body_size=12.5,
    )

    date_tb = s1.shapes.add_textbox(Inches(0.75), Inches(6.82), Inches(11.8), Inches(0.35))
    dp = date_tb.text_frame.paragraphs[0]
    dp.text = "HÀ NỘI, 12/2026"
    dp.alignment = PP_ALIGN.CENTER
    dp.font.name = "Segoe UI"
    dp.font.size = Pt(13)
    dp.font.bold = True
    dp.font.color.rgb = UET_BLUE

    # =========================================================================
    # SLIDE 2: CHƯƠNG 1 · Bài toán và mục tiêu (Lợi)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, WHITE)
    add_chapter_header(
        s2, "CHƯƠNG 1  ·  TỔNG QUAN VỀ DỰ ÁN", "Bài toán và mục tiêu", 2, owner="Doãn Duy Lợi"
    )
    add_blue_box(
        s2,
        0.55,
        1.32,
        5.95,
        5.55,
        "Bài toán",
        [
            "1. Bài toán Text-to-Triples là gì?",
            "   [Điền định nghĩa: đầu vào văn bản tiếng Anh → đầu ra tập bộ ba (s, p, o) tạo KG]",
            "",
            "2. Ứng dụng thực tế",
            "   [Điền ứng dụng: QA, Semantic Search, RAG, Fact Verification...]",
            "",
            "3. Khó khăn với cách giải thông thường",
            "   [Điền thách thức: đa bộ ba, quan hệ chồng lấn, unseen domain, hallucination...]",
        ],
    )
    add_blue_box(
        s2,
        6.82,
        1.32,
        5.95,
        5.55,
        "Mục tiêu",
        [
            "M1. Dữ liệu & Tokenizer: Tiền xử lý WebNLG+ 2020 & Custom Byte-Level BPE (train-only).",
            "M2. Transformer From-Scratch (50%): Tự cài đặt PyTorch thuần (6L/6L, d=512, 8H) + Pre-LN, Weight Tying, Curriculum, Beam Search.",
            "M3. Pretrained LLMs < 6B (50%): Fine-tuning QLoRA cho Qwen3-4B & Nemotron-4B với Target-Only Loss Masking & Entity-First CoT.",
            "M4. Đánh giá & KG Fusion: Đo Full-Triple Micro/Macro F1, Exact-Set, lọc ảo giác & hợp nhất KG (.gexf / .json).",
            "M5. Báo cáo & Tái lập: Báo cáo chuẩn IEEE ≥ 6 trang (EN) & GitHub repo chuẩn hóa.",
        ],
    )

    # =========================================================================
    # SLIDE 3: CHƯƠNG 1 · Dữ liệu WebNLG+ 2020 & Tokenizer (Lợi)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, WHITE)
    add_chapter_header(
        s3,
        "CHƯƠNG 1  ·  TỔNG QUAN VỀ DỰ ÁN",
        "Dữ liệu WebNLG+ 2020 & Tiền xử lý",
        3,
        owner="Doãn Duy Lợi",
    )
    add_table(
        s3,
        0.55,
        1.32,
        12.23,
        2.15,
        ["Tập dữ liệu", "Số mẫu (Pairs)", "Tổng Triples", "Số Category", "Ghi chú"],
        [
            ["Train", "35,426", "104,799", "16 (Seen)", "[Điền mô tả sử dụng tập Train]"],
            ["Validation", "1,667", "4,841", "16 (Seen)", "[Điền mô tả chọn best checkpoint]"],
            ["Test", "1,779", "5,639", "19 (16 Seen + 3 Unseen)", "[Điền phân bố 1/2/≥3 triples]"],
        ],
        col_widths=[1.8, 1.8, 1.8, 2.6, 4.23],
        left_align_cols={4},
    )
    add_blue_box(
        s3,
        0.55,
        3.72,
        5.95,
        3.15,
        "Tiền xử lý & Chuẩn Giao diện (Interface Contract)",
        [
            "•  Định dạng thống nhất: (Subject | Predicate | Object)",
            "•  [Lợi điền chi tiết làm sạch, bỏ gạch dưới DBpedia, flattening...]",
            "•  [Ví dụ minh họa 1 mẫu đầu vào → đầu ra]",
        ],
    )
    add_blue_box(
        s3,
        6.82,
        3.72,
        5.95,
        3.15,
        "Custom Byte-Level BPE Tokenizer",
        [
            "•  Huấn luyện CHỈ trên tập train split (chống data leakage).",
            "•  Từ vựng: 14,105 tokens; Special tokens: [PAD], [UNK], [BOS], [EOS], [SEP].",
            "•  [Lợi bổ sung lý do chọn Byte-Level BPE & dynamic padding max_len=256]",
        ],
    )

    # =========================================================================
    # SLIDE 4: CHƯƠNG 2 · Các bước triển khai trong dự án (Flowchart y hệt Slide 3 mẫu)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, WHITE)
    add_chapter_header(
        s4,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Các bước triển khai trong dự án",
        4,
        owner="Doãn Duy Lợi",
    )
    add_blue_box(
        s4,
        0.85,
        1.30,
        11.63,
        1.12,
        "1. NẠP DỮ LIỆU WEBNLG+ 2020 & TIỀN XỬ LÝ",
        [
            "Dataset GEM/web_nlg (35,426 train / 1,667 val / 1,779 test) · Chuẩn hóa (Subject | Predicate | Object) · Custom BPE Tokenizer (train-only)"
        ],
        heading_size=13,
        body_size=11.5,
    )
    add_blue_box(
        s4,
        0.85,
        2.62,
        11.63,
        1.12,
        "2. CHIẾN LƯỢC HUẤN LUYỆN & CHUẨN GIAO DIỆN ĐẦU RA",
        [
            "Seed cố định (42) · Unified Interface Contract · Dynamic Padding · Quản lý thí nghiệm qua configs/config.yaml & scripts/run_pipeline.py"
        ],
        heading_size=13,
        body_size=11.5,
    )
    add_blue_box(
        s4,
        0.85,
        3.94,
        5.65,
        1.55,
        "3A. TRANSFORMER FROM-SCRATCH (PyTorch thuần)",
        [
            "•  6 Enc / 6 Dec, d_model=512, 8 heads, d_ff=2048",
            "•  Cải tiến: Pre-LN + Weight Tying + Curriculum Learning",
            "•  Giải mã: Greedy & Beam Search (B=4)",
        ],
        heading_size=13,
        body_size=11.5,
    )
    add_blue_box(
        s4,
        6.83,
        3.94,
        5.65,
        1.55,
        "3B. PRETRAINED LLMs < 6B (QLoRA SFT)",
        [
            "•  Qwen3-4B-Instruct-2507 & Nemotron-Nano-4B-v1.1",
            "•  4-bit NF4 + LoRA (r=64, α=128) + Target-Only Loss Masking",
            "•  Canonical Sorting & Entity-First CoT Prompting",
        ],
        heading_size=13,
        body_size=11.5,
    )
    add_blue_box(
        s4,
        0.85,
        5.69,
        11.63,
        1.12,
        "4. ĐÁNH GIÁ FULL-TRIPLE, LỌC ẢO GIÁC & HỢP NHẤT KNOWLEDGE GRAPH",
        [
            "Full-Triple Micro/Macro F1 & Exact-Set · Entity Hallucination Filter · KG Fusion (909 nodes, 2,025 triples → .gexf/.json/.png) · Báo cáo IEEE"
        ],
        heading_size=13,
        body_size=11.5,
    )

    # Connector arrows between stages (matching Hình 1 in reference slides)
    arrow_specs = [
        (6.48, 2.42, 0.36, 0.20, MSO_SHAPE.DOWN_ARROW),
        (4.15, 3.74, 0.34, 0.20, MSO_SHAPE.DOWN_ARROW),
        (8.84, 3.74, 0.34, 0.20, MSO_SHAPE.DOWN_ARROW),
        (4.15, 5.49, 0.34, 0.20, MSO_SHAPE.DOWN_ARROW),
        (8.84, 5.49, 0.34, 0.20, MSO_SHAPE.DOWN_ARROW),
    ]
    for ax, ay, aw, ah, ashape in arrow_specs:
        arr = s4.shapes.add_shape(ashape, Inches(ax), Inches(ay), Inches(aw), Inches(ah))
        arr.fill.solid()
        arr.fill.fore_color.rgb = UET_BLUE
        arr.line.fill.background()

    # =========================================================================
    # SLIDE 5: CHƯƠNG 2 · Kiến trúc Transformer From-Scratch (Tùng)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, WHITE)
    add_chapter_header(
        s5,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Kiến trúc Transformer From-Scratch (PyTorch thuần)",
        5,
        owner="Hoàng Lâm Tùng",
    )
    add_blue_box(
        s5,
        0.55,
        1.32,
        6.1,
        5.55,
        "Các thành phần cốt lõi (không dùng nn.Transformer)",
        [
            "1. Scaled Dot-Product Attention & Multi-Head Attention (8 heads):",
            "   [Tùng điền công thức Attention(Q, K, V) và kích thước tensor]",
            "2. Sinusoidal Positional Encoding & Feed-Forward Network (d_ff=2048):",
            "   [Tùng điền công thức PE & FFN]",
            "3. Padding Mask & Causal Mask:",
            "   [Tùng giải thích cơ chế che token tương lai & padding]",
            "4. Cấu hình chuẩn Baseline:",
            "   6 Encoder / 6 Decoder layers, d_model=512 (65.82M tham số).",
        ],
    )
    add_placeholder_box(
        s5,
        6.9,
        1.32,
        5.88,
        5.55,
        "[Hoàng Lâm Tùng chèn sơ đồ kiến trúc]\ndocs/images/transformer_preln_architecture.png\n\n+ Chú thích Hình: Sơ đồ khối Transformer Pre-LN",
    )

    # =========================================================================
    # SLIDE 6: CHƯƠNG 2 · Cải tiến Scratch & Curriculum Learning (Tùng + Lợi)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, WHITE)
    add_chapter_header(
        s6,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Cải tiến Kiến trúc & Chiến lược Huấn luyện Scratch",
        6,
        owner="Hoàng Lâm Tùng & Doãn Duy Lợi",
    )
    add_table(
        s6,
        0.55,
        1.32,
        12.23,
        2.05,
        ["Phiên bản", "Pre-LN", "Weight Tying", "Curriculum", "Số tham số", "Best Val Loss"],
        [
            ["Baseline (Vaswani 2017)", "Không", "Không", "Không", "65.82M", "1.4652"],
            [
                "Improved (Pre-LN + WT + CL)",
                "Có",
                "Có",
                "3 giai đoạn",
                "51.36M (-21.96%)",
                "1.3865 (-5.37%)",
            ],
        ],
        col_widths=[3.2, 1.4, 1.6, 1.8, 2.2, 2.03],
        left_align_cols={0},
    )
    add_blue_box(
        s6,
        0.55,
        3.62,
        5.85,
        3.25,
        "Tóm tắt Cải tiến & Giải mã",
        [
            "•  Pre-LayerNorm (Pre-LN): [Tùng điền kết quả ablation 4 biến thể]",
            "•  Weight Tying: [Tùng điền hiệu quả giảm tham số & chống overfit]",
            "•  Curriculum Learning (3 stage): [Lợi điền lịch 1 → 1-2 → full triples]",
            "•  Beam Search (B=4) vs Greedy: [Lợi điền nhận xét giải mã]",
        ],
    )
    add_placeholder_box(
        s6,
        6.65,
        3.62,
        6.13,
        3.25,
        "[Tùng / Lợi chèn biểu đồ Loss]\ndocs/images/scratch_loss_curves.png\n\n+ Nhận xét tốc độ hội tụ 20 epochs",
    )

    # =========================================================================
    # SLIDE 7: CHƯƠNG 2 · Pretrained LLMs (< 6B) & QLoRA SFT (Phong)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, WHITE)
    add_chapter_header(
        s7,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Fine-tuning Pretrained LLMs (< 6B) với QLoRA 4-bit",
        7,
        owner="Nguyễn Chí Phong",
    )
    add_blue_box(
        s7,
        0.55,
        1.32,
        12.23,
        2.15,
        "Công thức QLoRA & Target-Only Loss Masking",
        [
            "•  QLoRA (NF4 + Double Quant + bf16): h = W₀x + (α/r)·B·A·x trên 7 projections (q, k, v, o, gate, up, down).",
            "•  Target-Only Loss Masking: Gán nhãn -100 cho toàn bộ prompt/padding, chỉ tính Cross-Entropy trên phần output triples.",
            "•  [Phong bổ sung công thức LaTeX/hình công thức nếu cần]",
        ],
    )
    add_blue_box(
        s7,
        0.55,
        3.72,
        5.95,
        3.15,
        "Tiêu chí chọn 2 mô hình LLM (< 6B)",
        [
            "•  Qwen/Qwen3-4B-Instruct-2507 (4.02B params)",
            "•  nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1 (4.51B params)",
            "•  [Phong điền tiêu chí VRAM, tốc độ & đa dạng kiến trúc]",
        ],
    )
    add_blue_box(
        s7,
        6.82,
        3.72,
        5.95,
        3.15,
        "Cấu hình Siêu tham số & Chi phí GPU",
        [
            "•  LoRA r=64 (ablation r=16), α=128, dropout=0.05",
            "•  Optimizer: paged_adamw_8bit, lr=2e-4, cosine, 1 epoch",
            "•  Phần cứng: RTX 4090 (24GB) — [Phong điền Peak VRAM & thời gian]",
        ],
    )

    # =========================================================================
    # SLIDE 8: CHƯƠNG 2 · Prompting & Loss Curves của LLMs (Phong)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, WHITE)
    add_chapter_header(
        s8,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Kỹ thuật Cải tiến cho LLMs & Biểu đồ Huấn luyện",
        8,
        owner="Nguyễn Chí Phong",
    )
    add_blue_box(
        s8,
        0.55,
        1.32,
        5.95,
        5.55,
        "3 Kỹ thuật Cải tiến Chính",
        [
            "1. Reasoning-Mode Suppression:",
            "   [Phong điền lý do tắt <think> trên Qwen3 & Nemotron]",
            "",
            "2. Subject-Order Canonical Triplet Sorting:",
            "   [Phong điền cách sắp xếp bộ ba theo thứ tự xuất hiện trong câu]",
            "",
            "3. Entity-First Chain-of-Thought (CoT) Prompting:",
            "   [Phong điền ví dụ định dạng Entities: ... -> Triples: ...]",
            "   [Điền kết quả ablation: 3-shot -> Std r=16 -> Std r=64 -> CoT r=64]",
        ],
    )
    add_placeholder_box(
        s8,
        6.75,
        1.32,
        6.03,
        5.55,
        "[Nguyễn Chí Phong chèn biểu đồ Loss LLMs]\ndocs/images/llm_loss_curves.png\n\n+ Chú thích Hình & nhận xét Val Loss (0.0239 → 0.0130)",
    )

    # =========================================================================
    # SLIDE 9: CHƯƠNG 2 · Đánh giá, Lọc Ảo giác & KG Fusion (Phượng)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    set_bg(s9, WHITE)
    add_chapter_header(
        s9,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Đánh giá Full-Triple, Lọc Ảo giác & Hợp nhất KG",
        9,
        owner="Bùi Thị Bích Phượng",
    )
    add_blue_box(
        s9,
        0.55,
        1.32,
        5.95,
        5.55,
        "Bộ đo Đánh giá & Lọc Ảo giác (eval/)",
        [
            "•  Triplet Parser (eval/parser.py): [Phượng điền cơ chế parse & chuẩn hóa]",
            "•  Full-Triple Metrics (eval/metrics.py): Micro P/R/F1, Macro F1, Exact-Set Accuracy, Unparseable Rate.",
            "•  Entity Hallucination Filter (eval/hallucination_filter.py):",
            "   [Phượng điền heuristic grounding thực thể & tác động trước/sau lọc]",
        ],
    )
    add_blue_box(
        s9,
        6.82,
        1.32,
        5.95,
        5.55,
        "Hợp nhất Đồ thị Tri thức (kg_fusion/)",
        [
            "•  Gộp bộ ba từ nhiều văn bản & loại trùng lặp chuẩn hóa.",
            "•  Xuất định dạng chuẩn: combined.gexf, combined.json, combined.png.",
            "•  Quy mô KG sau hợp nhất: 909 nút (entities), 2,025 bộ ba (triples).",
            "•  [Phượng bổ sung sơ đồ/quy trình fusion & trực quan hóa]",
        ],
    )

    # =========================================================================
    # SLIDE 10: DEMO THỰC NGHIỆM (Divider slide y hệt Slide 8 mẫu)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    set_bg(s10, UET_DARK)

    dk = s10.shapes.add_textbox(Inches(0.75), Inches(0.65), Inches(11.8), Inches(0.4))
    dkp = dk.text_frame.paragraphs[0]
    dkp.text = "DEMO THỰC NGHIỆM"
    dkp.font.name = "Segoe UI"
    dkp.font.size = Pt(14)
    dkp.font.bold = True
    dkp.font.color.rgb = RGBColor(125, 211, 252)

    dt = s10.shapes.add_textbox(Inches(0.75), Inches(1.08), Inches(11.8), Inches(0.7))
    dtp = dt.text_frame.paragraphs[0]
    dtp.text = "HỆ THỐNG TEXT-TO-TRIPLES & KNOWLEDGE GRAPH FUSION"
    dtp.font.name = "Segoe UI"
    dtp.font.size = Pt(28)
    dtp.font.bold = True
    dtp.font.color.rgb = WHITE

    demo_items = [
        (
            "1",
            "Trích xuất bộ ba với Transformer From-Scratch (Beam Search B=4)",
            "Chạy giải mã tự hồi quy từ checkpoint 20-epoch · Đối chiếu văn bản nguồn & bộ ba",
        ),
        (
            "2",
            "Trích xuất bộ ba với Qwen3-4B CoT & Nemotron-4B (QLoRA SFT)",
            "Sinh chuỗi Entity-First CoT · So sánh độ chính xác trên câu nhiều bộ ba & domain mới",
        ),
        (
            "3",
            "Lọc Ảo giác & Trực quan hóa Knowledge Graph hợp nhất",
            "Xuất combined.gexf / combined.json / combined.png (909 nút, 2,025 bộ ba)",
        ),
    ]
    for idx, (num, head, desc) in enumerate(demo_items):
        y = 2.15 + idx * 1.45
        circ = s10.shapes.add_shape(
            MSO_SHAPE.OVAL, Inches(0.75), Inches(y), Inches(0.72), Inches(0.72)
        )
        circ.fill.solid()
        circ.fill.fore_color.rgb = UET_BORDER
        circ.line.fill.background()
        cp = circ.text_frame.paragraphs[0]
        cp.text = num
        cp.alignment = PP_ALIGN.CENTER
        cp.font.name = "Segoe UI"
        cp.font.size = Pt(20)
        cp.font.bold = True
        cp.font.color.rgb = WHITE

        box = s10.shapes.add_textbox(Inches(1.70), Inches(y - 0.04), Inches(10.8), Inches(0.95))
        btf = box.text_frame
        btf.word_wrap = True
        bp1 = btf.paragraphs[0]
        bp1.text = head
        bp1.font.name = "Segoe UI"
        bp1.font.size = Pt(17)
        bp1.font.bold = True
        bp1.font.color.rgb = WHITE
        bp2 = btf.add_paragraph()
        bp2.text = desc
        bp2.font.name = "Segoe UI"
        bp2.font.size = Pt(13)
        bp2.font.color.rgb = RGBColor(203, 213, 225)

    ft = s10.shapes.add_textbox(Inches(0.75), Inches(6.75), Inches(11.8), Inches(0.4))
    ftp = ft.text_frame.paragraphs[0]
    ftp.text = "github.com/LoiDoancode/BTL_NLP   ·   python scripts/run_pipeline.py --help"
    ftp.font.name = "Segoe UI"
    ftp.font.size = Pt(12)
    ftp.font.color.rgb = RGBColor(148, 163, 184)

    # =========================================================================
    # SLIDE 11: CHƯƠNG 3 · Công nghệ và bộ công cụ sử dụng (y hệt Slide 9 mẫu)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    set_bg(s11, WHITE)
    add_chapter_header(
        s11,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Công nghệ và bộ công cụ sử dụng",
        11,
        owner="Cả nhóm",
    )
    add_table(
        s11,
        0.55,
        1.32,
        12.23,
        5.35,
        ["Công nghệ / Thư viện", "Vai trò trong dự án", "Tính năng được tận dụng"],
        [
            [
                "PyTorch (>= 2.2)",
                "Xây dựng Transformer From-Scratch",
                "Tự cài đặt Attention, Pre-LN, Weight Tying, Curriculum, Beam Search",
            ],
            [
                "Hugging Face Tokenizers",
                "Custom Byte-Level BPE Tokenizer",
                "Huấn luyện BPE 14,105 tokens chỉ trên train split, zero leakage",
            ],
            [
                "Transformers + PEFT + TRL",
                "Fine-tuning Pretrained LLMs (< 6B)",
                "SFT Qwen3-4B & Nemotron-4B với LoRA (r=64) & Target-Only Loss Masking",
            ],
            [
                "bitsandbytes (NF4)",
                "Lượng tử hóa QLoRA 4-bit",
                "Giảm VRAM xuống ~13–18 GB trên RTX 4090 (24 GB)",
            ],
            [
                "NetworkX & Matplotlib",
                "Hợp nhất & Trực quan hóa KG",
                "Xuất combined.gexf, combined.json, biểu đồ Loss & sơ đồ KG",
            ],
            [
                "Pytest & Ruff + GitHub CI",
                "Kiểm thử & Chuẩn hóa mã nguồn",
                "49/49 unit tests tự động, kiểm tra quy tắc cấm nn.Transformer",
            ],
            [
                "LaTeX (IEEE Template)",
                "Soạn thảo báo cáo khoa học",
                "Báo cáo chuẩn IEEE tiếng Anh ≥ 6 trang, công thức & bảng đối chiếu",
            ],
        ],
        col_widths=[3.0, 3.6, 5.63],
        left_align_cols={0, 1, 2},
    )

    # =========================================================================
    # SLIDE 12: CHƯƠNG 3 · Đối chuẩn Tổng hợp trên 1,779 mẫu Test (Phượng)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    set_bg(s12, WHITE)
    add_chapter_header(
        s12,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Kết quả Đối chuẩn Tổng hợp (WebNLG+ 2020 Test, N = 1,779)",
        12,
        owner="Bùi Thị Bích Phượng",
    )
    add_table(
        s12,
        0.55,
        1.32,
        12.23,
        2.95,
        ["Mô hình", "Micro P", "Micro R", "Micro F1", "Macro F1", "Exact-Set", "Unparseable"],
        [
            [
                "Scratch Beam (B=4)",
                "0.3002",
                "0.3188",
                "0.3092",
                "0.2528",
                "0.1237",
                "6 / 1,779 (0.34%)",
            ],
            [
                "Nemotron-4B SFT (r=64)",
                "0.5322",
                "0.5506",
                "0.5413",
                "0.5306",
                "0.3142",
                "0 / 1,779 (0.00%)",
            ],
            [
                "Qwen3-4B SFT Std (r=64)",
                "0.5478",
                "0.5700",
                "0.5587",
                "0.5523",
                "0.3558",
                "0 / 1,779 (0.00%)",
            ],
            [
                "Qwen3-4B SFT CoT (r=64)",
                "0.5633",
                "0.5733",
                "0.5683",
                "0.5575",
                "0.3485",
                "1 / 1,779 (0.06%)",
            ],
        ],
        col_widths=[3.2, 1.35, 1.35, 1.45, 1.45, 1.45, 1.98],
        left_align_cols={0},
    )
    add_blue_box(
        s12,
        0.55,
        4.55,
        12.23,
        2.3,
        "Nhận xét & Đánh giá Chính (Phượng hoàn thiện chi tiết)",
        [
            "•  [So sánh khoảng cách giữa Pretrained LLMs (+25.9 điểm F1) và Transformer From-Scratch]",
            "•  [So sánh Qwen3-4B CoT vs Qwen3-4B Std vs Nemotron-4B và chi phí VRAM/Latency]",
            "•  [Tác động của Entity Hallucination Filter lên Precision/Recall/F1]",
        ],
    )

    # =========================================================================
    # SLIDE 13: CHƯƠNG 3 · Phân tích Phân tầng, Error Analysis & KG (Phượng)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    set_bg(s13, WHITE)
    add_chapter_header(
        s13,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Phân tích Phân tầng, Error Analysis & Trực quan hóa KG",
        13,
        owner="Bùi Thị Bích Phượng",
    )
    add_table(
        s13,
        0.55,
        1.32,
        6.25,
        2.25,
        ["Mô hình", "1 triple (n=369)", "2 triples (n=349)", "≥3 triples (n=1,061)"],
        [
            ["Scratch Beam", "0.0354", "0.2676", "0.3411"],
            ["Qwen3-4B CoT", "0.4467", "0.6064", "0.5727"],
            ["Nemotron-4B", "0.4416", "0.5467", "0.5486"],
        ],
        col_widths=[1.85, 1.45, 1.45, 1.5],
        left_align_cols={0},
    )
    add_blue_box(
        s13,
        0.55,
        3.80,
        6.25,
        3.05,
        "Phân tích Lỗi & Seen vs. Unseen",
        [
            "•  Seen (n=966) vs Unseen (n=813): Scratch đạt 0.5239 trên Seen nhưng tụt về 0.0079 trên Unseen (Entity Memorization).",
            "•  [Phượng bổ sung 1–2 ví dụ định tính so sánh Scratch vs Qwen vs Nemotron]",
            "•  [Phân tích lỗi hallucination, thiếu bộ ba, sai domain]",
        ],
    )
    add_placeholder_box(
        s13,
        7.05,
        1.32,
        5.73,
        5.53,
        "[Bùi Thị Bích Phượng chèn hình Knowledge Graph]\noutputs/kg/combined.png\n\n+ Chú thích: Đồ thị KG hợp nhất (909 nodes, 2,025 triples)",
    )

    # =========================================================================
    # SLIDE 14: CHƯƠNG 3 · Vai trò và đóng góp của các thành viên (y hệt Slide 14 mẫu)
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    set_bg(s14, WHITE)
    add_chapter_header(
        s14,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Vai trò và đóng góp của các thành viên",
        14,
        owner="Cả nhóm",
    )
    add_table(
        s14,
        0.55,
        1.42,
        12.23,
        5.2,
        ["Thành viên", "Vai trò", "Công việc chính", "Đóng góp"],
        [
            [
                "Doãn Duy Lợi\n(24021549)",
                "Data Pipeline &\nTraining Strategy",
                "Tiền xử lý WebNLG+ 2020, Custom BPE Tokenizer, vòng lặp huấn luyện Scratch, Curriculum Learning, Beam Search, chuẩn hóa repo & Section I–III, IV.A.",
                "25%",
            ],
            [
                "Hoàng Lâm Tùng\n(24021661)",
                "Transformer\nFrom-Scratch Core",
                "Cài đặt PyTorch thuần (Attention, PE, FFN, Masking), Pre-LN, Weight Tying, ablation 4 biến thể, sơ đồ khối kiến trúc & Section IV.B.",
                "25%",
            ],
            [
                "Nguyễn Chí Phong\n(24020268)",
                "Pretrained LLMs\n(< 6B) Fine-tuning",
                "Khảo sát & QLoRA SFT Qwen3-4B & Nemotron-4B, Target-Only Loss Masking, Canonical Sorting, Entity-First CoT, xuất 1,779 predictions & Section IV.C.",
                "25%",
            ],
            [
                "Bùi Thị Bích Phượng\n(24021601)",
                "Evaluation &\nKG Fusion",
                "Xây dựng Parser, Full-Triple Metrics, Entity Hallucination Filter, Error Analysis, KG Fusion (.gexf/.json/.png) & Section V–VII.",
                "25%",
            ],
        ],
        col_widths=[2.3, 2.2, 6.53, 1.2],
        left_align_cols={0, 1, 2},
    )

    # =========================================================================
    # SLIDE 15: KẾT LUẬN · Kết luận và hướng phát triển (y hệt Slide 15 mẫu)
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    set_bg(s15, WHITE)
    add_chapter_header(
        s15, "KẾT LUẬN", "Kết luận và hướng phát triển", 15, owner="Bùi Thị Bích Phượng"
    )
    add_table(
        s15,
        0.55,
        1.32,
        12.23,
        2.95,
        ["Mục tiêu", "Kết quả đạt được", "Đánh giá"],
        [
            ["M1. Dữ liệu & BPE", "Chuẩn hóa WebNLG+ 2020 & BPE 14,105 tokens (train-only)", "Đạt"],
            [
                "M2. Transformer Scratch",
                "PyTorch thuần + Pre-LN/WT/Curriculum/Beam: F1 0.3092 (Seen 0.5239)",
                "Đạt",
            ],
            [
                "M3. Pretrained LLMs < 6B",
                "QLoRA SFT Qwen3-4B CoT (0.5683) & Nemotron-4B (0.5413)",
                "Đạt",
            ],
            [
                "M4. Đánh giá & KG Fusion",
                "Full-test 1,779 mẫu, Error Analysis & KG 909 nodes / 2,025 triples",
                "Đạt",
            ],
            [
                "M5. Báo cáo & Repo",
                "Báo cáo IEEE ≥ 6 trang (EN), 49/49 pytest pass, CI xanh",
                "Đạt",
            ],
        ],
        col_widths=[2.8, 7.93, 1.5],
        left_align_cols={0, 1},
    )
    add_blue_box(
        s15,
        0.55,
        4.52,
        5.95,
        2.35,
        "Hạn chế",
        [
            "•  Transformer From-Scratch yếu trên Unseen Categories/Entities (thiếu Copy Mechanism).",
            "•  [Nhóm bổ sung thêm hạn chế về chi phí suy luận CoT / độ bao phủ ontology]",
        ],
    )
    add_blue_box(
        s15,
        6.82,
        4.52,
        5.95,
        2.35,
        "Hướng phát triển",
        [
            "•  Tích hợp Copy Mechanism / Pointer-Generator cho Transformer From-Scratch.",
            "•  Thử nghiệm RL (GRPO với reward là Full-Triple F1) & Entity Linking vào DBpedia.",
        ],
    )

    # =========================================================================
    # SLIDE 16: XIN CẢM ƠN! (y hệt Slide 16 mẫu)
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    set_bg(s16, UET_DARK)

    ty = s16.shapes.add_textbox(Inches(0.8), Inches(2.4), Inches(11.7), Inches(1.1))
    typ = ty.text_frame.paragraphs[0]
    typ.text = "XIN CẢM ƠN!"
    typ.alignment = PP_ALIGN.CENTER
    typ.font.name = "Segoe UI"
    typ.font.size = Pt(48)
    typ.font.bold = True
    typ.font.color.rgb = WHITE

    sub_ty = s16.shapes.add_textbox(Inches(0.8), Inches(3.65), Inches(11.7), Inches(0.6))
    styp = sub_ty.text_frame.paragraphs[0]
    styp.text = "Thầy cô và các bạn đã lắng nghe và theo dõi"
    styp.alignment = PP_ALIGN.CENTER
    styp.font.name = "Segoe UI"
    styp.font.size = Pt(20)
    styp.font.color.rgb = RGBColor(203, 213, 225)

    foot_ty = s16.shapes.add_textbox(Inches(0.8), Inches(5.8), Inches(11.7), Inches(0.5))
    ftyp = foot_ty.text_frame.paragraphs[0]
    ftyp.text = "BTL NLP  ·  Xử lý Ngôn ngữ Tự nhiên (UET-VNU)  ·  github.com/LoiDoancode/BTL_NLP"
    ftyp.alignment = PP_ALIGN.CENTER
    ftyp.font.name = "Segoe UI"
    ftyp.font.size = Pt(13)
    ftyp.font.color.rgb = RGBColor(148, 163, 184)

    pg16 = s16.shapes.add_textbox(Inches(12.1), Inches(7.05), Inches(0.7), Inches(0.3))
    p16 = pg16.text_frame.paragraphs[0]
    p16.text = str(TOTAL_SLIDES)
    p16.alignment = PP_ALIGN.RIGHT
    p16.font.name = "Segoe UI"
    p16.font.size = Pt(11)
    p16.font.color.rgb = RGBColor(148, 163, 184)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_PATH)
    print(f"[OK] Saved 16-slide UET-VNU template -> {OUT_PATH}")


if __name__ == "__main__":
    build_template()
