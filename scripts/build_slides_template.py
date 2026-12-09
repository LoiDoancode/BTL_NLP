"""Generate a 16-slide UET-VNU presentation skeleton (.pptx) for the NLP team.

Follows the clean UET-VNU academic white & blue template:
- Widescreen 16:9, white content slides with UET Blue (#0052A5) headers & ice-blue (#EEF5FC) cards
- Dark UET Blue interlude (Demo) and closing (Thank You) slides
- Clear per-member placeholders ([TODO - Thành viên]) so each member can fill in their slides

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

# UET-VNU Academic Blue & White Palette (matching reference template)
UET_BLUE = RGBColor(0, 82, 165)
UET_DARK = RGBColor(10, 46, 92)
ICE_BG = RGBColor(238, 245, 252)
ICE_BORDER = RGBColor(186, 211, 238)
PLACEHOLDER_BG = RGBColor(248, 250, 252)
PLACEHOLDER_BORDER = RGBColor(148, 163, 184)
TEXT_DARK = RGBColor(30, 41, 59)
TEXT_MUTED = RGBColor(100, 116, 139)
WHITE = RGBColor(255, 255, 255)
BADGE_BG = RGBColor(224, 242, 254)
BADGE_TEXT = RGBColor(3, 105, 161)
ROW_ALT = RGBColor(244, 248, 253)


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(
    slide,
    chapter: str,
    title: str,
    owner: str,
    page_num: int,
    total_pages: int = 16,
) -> None:
    # Top thin blue bar
    top_bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08)
    )
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = UET_BLUE
    top_bar.line.fill.background()

    # Chapter kicker
    kb = slide.shapes.add_textbox(Inches(0.6), Inches(0.24), Inches(9.0), Inches(0.3))
    kp = kb.text_frame.paragraphs[0]
    kp.text = chapter
    kp.font.name = "Segoe UI"
    kp.font.size = Pt(11)
    kp.font.bold = True
    kp.font.color.rgb = UET_BLUE

    # Owner pill badge on top right
    badge = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.65), Inches(0.22), Inches(3.08), Inches(0.36)
    )
    badge.fill.solid()
    badge.fill.fore_color.rgb = BADGE_BG
    badge.line.color.rgb = ICE_BORDER
    badge.line.width = Pt(0.75)
    badge.adjustments[0] = 0.5
    btf = badge.text_frame
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    bp = btf.paragraphs[0]
    bp.text = f"Phụ trách: {owner}"
    bp.alignment = PP_ALIGN.CENTER
    bp.font.name = "Segoe UI"
    bp.font.size = Pt(10.5)
    bp.font.bold = True
    bp.font.color.rgb = BADGE_TEXT

    # Slide title
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.52), Inches(12.1), Inches(0.55))
    tp = tb.text_frame.paragraphs[0]
    tp.text = title
    tp.font.name = "Segoe UI"
    tp.font.size = Pt(24)
    tp.font.bold = True
    tp.font.color.rgb = UET_DARK

    # Divider line
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.12), Inches(12.13), Inches(0.025)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = ICE_BORDER
    line.line.fill.background()

    # Footer + page number
    ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.1), Inches(10.5), Inches(0.28))
    fp = ft.text_frame.paragraphs[0]
    fp.text = (
        "BTL Xử lý Ngôn ngữ Tự nhiên (UET-VNU)  ·  Text-to-Triples & Knowledge Graph (WebNLG+ 2020)"
    )
    fp.font.name = "Segoe UI"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = TEXT_MUTED

    pg = slide.shapes.add_textbox(Inches(11.9), Inches(7.08), Inches(0.83), Inches(0.3))
    pp = pg.text_frame.paragraphs[0]
    pp.text = str(page_num)
    pp.alignment = PP_ALIGN.RIGHT
    pp.font.name = "Segoe UI"
    pp.font.size = Pt(11)
    pp.font.bold = True
    pp.font.color.rgb = UET_BLUE


def add_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str,
    lines: list[str],
    fill_color: RGBColor = ICE_BG,
    border_color: RGBColor = ICE_BORDER,
) -> None:
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1.0)
    shape.adjustments[0] = 0.04

    tb = slide.shapes.add_textbox(
        Inches(left + 0.22), Inches(top + 0.16), Inches(width - 0.44), Inches(height - 0.3)
    )
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.name = "Segoe UI"
    p0.font.size = Pt(15)
    p0.font.bold = True
    p0.font.color.rgb = UET_BLUE
    p0.space_after = Pt(8)

    for item in lines:
        p = tf.add_paragraph()
        p.text = item
        p.font.name = "Segoe UI"
        p.font.size = Pt(12.5)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(6)


def add_figure_slot(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    label: str,
    caption: str,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height - 0.35)
    )
    box.fill.solid()
    box.fill.fore_color.rgb = PLACEHOLDER_BG
    box.line.color.rgb = PLACEHOLDER_BORDER
    box.line.width = Pt(1.25)
    box.adjustments[0] = 0.03

    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = label
    p.alignment = PP_ALIGN.CENTER
    p.font.name = "Segoe UI"
    p.font.size = Pt(13)
    p.font.italic = True
    p.font.color.rgb = TEXT_MUTED

    cap = slide.shapes.add_textbox(
        Inches(left), Inches(top + height - 0.32), Inches(width), Inches(0.32)
    )
    cp = cap.text_frame.paragraphs[0]
    cp.text = caption
    cp.alignment = PP_ALIGN.CENTER
    cp.font.name = "Segoe UI"
    cp.font.size = Pt(10.5)
    cp.font.italic = True
    cp.font.color.rgb = TEXT_MUTED


def style_cell(
    cell,
    text: str,
    font_size: int = 11.5,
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
    p.font.size = Pt(font_size)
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
    left_align_cols: set[int] | None = None,
) -> None:
    left_align_cols = left_align_cols or set()
    tbl_shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = tbl_shape.table
    for c, h in enumerate(headers):
        style_cell(tbl.cell(0, c), h, font_size=11.5, bold=True, color=WHITE, bg=UET_BLUE)
    for r, row in enumerate(rows, start=1):
        bg = WHITE if r % 2 == 1 else ROW_ALT
        for c, val in enumerate(row):
            align = PP_ALIGN.LEFT if c in left_align_cols else PP_ALIGN.CENTER
            style_cell(
                tbl.cell(r, c),
                val,
                font_size=11,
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

    # ==================================================================
    # Slide 1: Cover Slide (UET-VNU White & Blue Style)
    # ==================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, WHITE)

    top_accent = s1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14)
    )
    top_accent.fill.solid()
    top_accent.fill.fore_color.rgb = UET_BLUE
    top_accent.line.fill.background()

    # Logo placeholder + UET-VNU header
    logo_slot = s1.shapes.add_shape(
        MSO_SHAPE.OVAL, Inches(0.75), Inches(0.45), Inches(1.05), Inches(1.05)
    )
    logo_slot.fill.solid()
    logo_slot.fill.fore_color.rgb = ICE_BG
    logo_slot.line.color.rgb = UET_BLUE
    logo_slot.line.width = Pt(2)
    ltf = logo_slot.text_frame
    ltf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lp = ltf.paragraphs[0]
    lp.text = "LOGO\nUET"
    lp.alignment = PP_ALIGN.CENTER
    lp.font.name = "Segoe UI"
    lp.font.size = Pt(11)
    lp.font.bold = True
    lp.font.color.rgb = UET_BLUE

    uet_tb = s1.shapes.add_textbox(Inches(2.0), Inches(0.55), Inches(10.5), Inches(0.95))
    utf = uet_tb.text_frame
    up1 = utf.paragraphs[0]
    up1.text = "ĐẠI HỌC QUỐC GIA HÀ NỘI"
    up1.font.name = "Segoe UI"
    up1.font.size = Pt(16)
    up1.font.bold = True
    up1.font.color.rgb = UET_BLUE
    up2 = utf.add_paragraph()
    up2.text = "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ"
    up2.font.name = "Segoe UI"
    up2.font.size = Pt(20)
    up2.font.bold = True
    up2.font.color.rgb = UET_BLUE

    course_tb = s1.shapes.add_textbox(Inches(0.75), Inches(1.95), Inches(11.8), Inches(0.4))
    cp = course_tb.text_frame.paragraphs[0]
    cp.text = "MÔN HỌC: XỬ LÝ NGÔN NGỮ TỰ NHIÊN (NATURAL LANGUAGE PROCESSING)"
    cp.font.name = "Segoe UI"
    cp.font.size = Pt(13)
    cp.font.bold = True
    cp.font.color.rgb = TEXT_MUTED

    main_tb = s1.shapes.add_textbox(Inches(0.75), Inches(2.4), Inches(11.8), Inches(1.9))
    mtf = main_tb.text_frame
    mtf.word_wrap = True
    mp1 = mtf.paragraphs[0]
    mp1.text = "TEXT-TO-TRIPLES & KNOWLEDGE GRAPH"
    mp1.font.name = "Segoe UI"
    mp1.font.size = Pt(36)
    mp1.font.bold = True
    mp1.font.color.rgb = UET_BLUE
    mp2 = mtf.add_paragraph()
    mp2.text = (
        "XÂY DỰNG ĐỒ THỊ TRI THỨC TỪ VĂN BẢN: SO SÁNH TRANSFORMER HỌC TỪ ĐẦU\n"
        "VÀ FINE-TUNING SMALL LLMS (< 6B) TRÊN TẬP DỮ LIỆU WEBNLG+ 2020"
    )
    mp2.font.name = "Segoe UI"
    mp2.font.size = Pt(16)
    mp2.font.bold = True
    mp2.font.color.rgb = UET_DARK
    mp2.space_before = Pt(8)

    add_box(
        s1,
        0.75,
        4.65,
        11.8,
        1.75,
        "THÔNG TIN NHÓM THỰC HIỆN",
        [
            "Thành viên: Doãn Duy Lợi (24021549)  ·  Hoàng Lâm Tùng (24021661)  ·  Nguyễn Chí Phong (24020268)  ·  Bùi Thị Bích Phượng (24021601)",
            "Sản phẩm (GitHub): github.com/LoiDoancode/BTL_NLP   |   Tập dữ liệu: WebNLG+ 2020 (GEM/web_nlg)",
        ],
    )

    date_tb = s1.shapes.add_textbox(Inches(0.75), Inches(6.75), Inches(11.8), Inches(0.35))
    dp = date_tb.text_frame.paragraphs[0]
    dp.text = "HÀ NỘI, 12/2026"
    dp.alignment = PP_ALIGN.CENTER
    dp.font.name = "Segoe UI"
    dp.font.size = Pt(13)
    dp.font.bold = True
    dp.font.color.rgb = UET_BLUE

    # ==================================================================
    # Slide 2: Chương 1 - Bài toán và Mục tiêu (Doãn Duy Lợi)
    # ==================================================================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, WHITE)
    add_header(s2, "CHƯƠNG 1  ·  TỔNG QUAN VỀ DỰ ÁN", "Bài toán và mục tiêu", "Doãn Duy Lợi", 2)

    add_box(
        s2,
        0.6,
        1.35,
        5.9,
        5.5,
        "Bài toán",
        [
            "1. Bài toán Text-to-Triples là gì?",
            "   [TODO: Tóm tắt chuyển đổi văn bản tiếng Anh → tập bộ ba (Subject | Predicate | Object) → hợp nhất thành Knowledge Graph.]",
            "",
            "2. Ứng dụng thực tế",
            "   [TODO: Hỏi đáp tri thức (QA), Tìm kiếm ngữ nghĩa, Fact-checking, RAG.]",
            "",
            "3. Khó khăn & Thách thức",
            "   [TODO: Câu nhiều bộ ba chồng lấn, chấm Full-Triple khắt khe, 45.7% test là domain mới (Unseen), ảo giác thực thể (Hallucination).]",
        ],
    )

    add_box(
        s2,
        6.83,
        1.35,
        5.9,
        5.5,
        "Mục tiêu",
        [
            "M1. Dữ liệu & Tokenizer: Chuẩn hóa WebNLG+ 2020 & train Custom Byte-Level BPE chỉ trên train split.",
            "M2. Transformer From-Scratch (50%): Tự cài đặt PyTorch thuần (6L/6L, d=512) + Pre-LN, Weight Tying, Curriculum, Beam Search.",
            "M3. Pretrained LLMs < 6B (50%): QLoRA SFT trên Qwen3-4B & Nemotron-4B + Loss Masking, CoT Prompting.",
            "M4. Đánh giá & KG Fusion: Micro/Macro F1, Exact-Set, phân tầng 1/2/≥3 & domain, lọc ảo giác, xuất KG (.gexf/.json).",
            "M5. Báo cáo & Tái lập: Báo cáo IEEE ≥ 6 trang (EN), GitHub repo chuẩn hóa (seed=42, CI/CD).",
        ],
    )

    # ==================================================================
    # Slide 3: Chương 1 - Dữ liệu WebNLG+ 2020 & BPE (Doãn Duy Lợi)
    # ==================================================================
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, WHITE)
    add_header(
        s3,
        "CHƯƠNG 1  ·  TỔNG QUAN VỀ DỰ ÁN",
        "Dữ liệu WebNLG+ 2020 & Custom BPE Tokenizer",
        "Doãn Duy Lợi",
        3,
    )

    add_table(
        s3,
        0.6,
        1.35,
        12.13,
        2.15,
        ["Tập dữ liệu", "Số mẫu (Pairs)", "Tổng Triples", "Số Category", "Ghi chú"],
        [
            ["Train", "35,426", "104,799", "16 (Seen)", "[TODO: Ghi chú vai trò tập train]"],
            ["Validation", "1,667", "4,841", "16 (Seen)", "[TODO: Chọn best checkpoint]"],
            [
                "Test",
                "1,779",
                "5,639",
                "19 (16 Seen + 3 Unseen)",
                "[TODO: 369 (1T) / 349 (2T) / 1,061 (≥3T)]",
            ],
        ],
        left_align_cols={4},
    )

    add_box(
        s3,
        0.6,
        3.75,
        5.9,
        3.1,
        "Tiền xử lý & Chuẩn đầu ra (Interface Contract)",
        [
            "• [TODO: Flattening lex → cặp (text, triples), chuẩn hóa dấu '_', lọc mẫu rỗng.]",
            "• Định dạng chuẩn: (Subject | Predicate | Object) | (...)",
            "• [TODO: Chèn 1 ví dụ ngắn đầu vào → đầu ra.]",
        ],
    )

    add_box(
        s3,
        6.83,
        3.75,
        5.9,
        3.1,
        "Custom Byte-Level BPE Tokenizer",
        [
            "• Huấn luyện CHỈ trên tập train split (chống rò rỉ dữ liệu).",
            "• Từ vựng: 14,105 tokens; 5 special tokens ([PAD]=0..[SEP]=4).",
            "• [TODO: Nêu ưu điểm Byte-Level BPE & dynamic padding max_len=256.]",
        ],
    )

    # ==================================================================
    # Slide 4: Chương 2 - Các bước triển khai dự án (Doãn Duy Lợi)
    # ==================================================================
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, WHITE)
    add_header(
        s4, "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN", "Các bước triển khai trong dự án", "Doãn Duy Lợi", 4
    )

    add_box(
        s4,
        0.9,
        1.35,
        11.53,
        1.1,
        "1. NẠP DỮ LIỆU, TIỀN XỬ LÝ & CUSTOM BPE TOKENIZER",
        [
            "WebNLG+ 2020 (GEM/web_nlg)  ·  Chuẩn hóa (s | p | o)  ·  Byte-Level BPE 14,105 tokens (chỉ tập train)"
        ],
    )
    add_box(
        s4,
        0.9,
        2.68,
        5.55,
        2.1,
        "2A. NHÁNH 1: TRANSFORMER FROM-SCRATCH",
        [
            "• PyTorch thuần: 6 Enc / 6 Dec, d=512, 8 heads",
            "• Cải tiến: Pre-LN, Weight Tying, Label Smoothing",
            "• Curriculum Learning 3 giai đoạn + Beam Search (B=4)",
        ],
    )
    add_box(
        s4,
        6.88,
        2.68,
        5.55,
        2.1,
        "2B. NHÁNH 2: PRETRAINED LLMS (< 6B) QLORA SFT",
        [
            "• Qwen3-4B-Instruct-2507 (4.02B) & Nemotron-4B (4.51B)",
            "• 4-bit NF4 + LoRA (r=64, α=128) + Target-Only Loss Masking",
            "• Subject-Order Sorting + Entity-First CoT Prompting",
        ],
    )
    add_box(
        s4,
        0.9,
        5.02,
        11.53,
        1.45,
        "3. ĐÁNH GIÁ TOÀN DIỆN, LỌC ẢO GIÁC & KNOWLEDGE GRAPH FUSION",
        [
            "• Parser & Evaluator thống nhất: Micro/Macro F1, Exact-Set, Unparseable, phân tầng (1/2/≥3 & 19 domains)",
            "• Entity Hallucination Filter + Hợp nhất KG (909 nodes, 2,025 triples) → .gexf / .json / .png",
        ],
    )

    cap4 = s4.shapes.add_textbox(Inches(0.9), Inches(6.6), Inches(11.53), Inches(0.32))
    c4p = cap4.text_frame.paragraphs[0]
    c4p.text = (
        "Hình 1. Kiến trúc tổng thể và các bước triển khai dự án Text-to-Triples & Knowledge Graph"
    )
    c4p.alignment = PP_ALIGN.CENTER
    c4p.font.name = "Segoe UI"
    c4p.font.size = Pt(10.5)
    c4p.font.italic = True
    c4p.font.color.rgb = TEXT_MUTED

    # ==================================================================
    # Slide 5: Chương 2 - Transformer From-Scratch Core (Hoàng Lâm Tùng)
    # ==================================================================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, WHITE)
    add_header(
        s5,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Kiến trúc Transformer From-Scratch (PyTorch thuần)",
        "Hoàng Lâm Tùng",
        5,
    )

    add_box(
        s5,
        0.6,
        1.35,
        5.7,
        5.5,
        "Cấu hình Baseline & Thành phần Tự cài đặt",
        [
            "• Không sử dụng torch.nn.Transformer / nn.TransformerEncoder.",
            "• Baseline: 6 Enc / 6 Dec layers, d_model=512, 8 heads, d_ff=2048 (65.82M params).",
            "• [TODO - Tùng: Công thức Scaled Dot-Product Attention & Multi-Head Attention.]",
            "• [TODO - Tùng: Sinusoidal Positional Encoding, FFN, Padding Mask & Causal Mask.]",
            "• [TODO - Tùng: Kiểm chứng gradient flow & unit tests (test_scratch_core.py).]",
        ],
    )

    add_figure_slot(
        s5,
        6.55,
        1.35,
        6.18,
        5.5,
        "[TODO - Hoàng Lâm Tùng]\nChèn sơ đồ kiến trúc Transformer Pre-LN\n(docs/images/transformer_preln_architecture.png)",
        "Hình 2. Sơ đồ khối kiến trúc Transformer Encoder–Decoder Pre-LN",
    )

    # ==================================================================
    # Slide 6: Chương 2 - Cải tiến Scratch (Tùng & Lợi)
    # ==================================================================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, WHITE)
    add_header(
        s6,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Cải tiến Transformer: Pre-LN, Weight Tying & Curriculum",
        "Hoàng Lâm Tùng & Doãn Duy Lợi",
        6,
    )

    add_box(
        s6,
        0.6,
        1.35,
        5.7,
        2.6,
        "Cải tiến Kiến trúc & Huấn luyện",
        [
            "• Pre-LayerNorm (Pre-LN): Ổn định gradient, hội tụ nhanh hơn Post-LN.",
            "• Weight Tying: Giảm 21.96% tham số (65.82M → 51.36M).",
            "• Curriculum Learning 3 giai đoạn (1 → 1–2 → full) + Beam Search (B=4).",
        ],
    )

    add_table(
        s6,
        0.6,
        4.15,
        5.7,
        2.7,
        ["Biến thể Scratch", "Params", "Best Val Loss", "Ghi chú"],
        [
            ["Baseline (Post-LN)", "65.82M", "1.4652", "20 epochs"],
            ["Improved (Pre-LN + WT + CL)", "51.36M", "1.3865 (-5.37%)", "Nhanh hơn 1.7x"],
            ["[TODO: Thêm bảng Ablation 4 biến thể]", "—", "—", "scratch_ablation.json"],
        ],
        left_align_cols={0, 3},
    )

    add_figure_slot(
        s6,
        6.55,
        1.35,
        6.18,
        5.5,
        "[TODO - Lợi & Tùng]\nChèn biểu đồ Training & Validation Loss\n(docs/images/scratch_loss_curves.png)",
        "Hình 3. So sánh đường cong Loss: Baseline vs. Improved Transformer",
    )

    # ==================================================================
    # Slide 7: Chương 2 - Pretrained LLMs <6B & QLoRA (Nguyễn Chí Phong)
    # ==================================================================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, WHITE)
    add_header(
        s7,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Fine-tuning Pretrained LLMs (< 6B) với QLoRA 4-bit",
        "Nguyễn Chí Phong",
        7,
    )

    add_box(
        s7,
        0.6,
        1.35,
        5.9,
        2.75,
        "Lựa chọn 2 Mô hình (< 6B tham số)",
        [
            "• Qwen/Qwen3-4B-Instruct-2507 (4.02B params, 4-bit load 3.75 GB VRAM).",
            "• nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1 (4.51B params, 4-bit load 3.37 GB).",
            "• [TODO - Phong: Trình bày 5 tiêu chí chọn mô hình & khảo sát VRAM.]",
        ],
    )

    add_box(
        s7,
        6.83,
        1.35,
        5.9,
        2.75,
        "QLoRA 4-bit NF4 & Target-Only Loss Masking",
        [
            "• [TODO - Phong: Công thức LoRA h = W₀x + (α/r)BAx trên 7 target modules.]",
            "• Target-Only Loss Masking: Gán label = -100 cho toàn bộ prompt prefix, chỉ tính loss trên phần output triples.",
        ],
    )

    add_table(
        s7,
        0.6,
        4.35,
        12.13,
        2.5,
        ["Siêu tham số", "Qwen3-4B-Instruct-2507", "Llama-3.1-Nemotron-Nano-4B-v1.1"],
        [
            [
                "Quantization & LoRA",
                "4-bit NF4 (bf16), r=64 (ablation r=16), α=128",
                "4-bit NF4 (bf16), r=64, α=128",
            ],
            [
                "Optimizer / LR / BS",
                "paged_adamw_8bit, lr=2e-4, Eff. BS=32, 1 epoch",
                "paged_adamw_8bit, lr=2e-4, Eff. BS=32, 1 epoch",
            ],
            [
                "Train VRAM / Time",
                "[TODO - Phong: 13.45 GB (CoT) / 48.5m]",
                "[TODO - Phong: 16.62 GB / 35.2m]",
            ],
        ],
        left_align_cols={0, 1, 2},
    )

    # ==================================================================
    # Slide 8: Chương 2 - Prompting & CoT (Nguyễn Chí Phong)
    # ==================================================================
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, WHITE)
    add_header(
        s8,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Cải tiến Prompting: Sorting & Entity-First CoT",
        "Nguyễn Chí Phong",
        8,
    )

    add_box(
        s8,
        0.6,
        1.35,
        6.1,
        5.5,
        "3 Cải tiến Cốt lõi cho LLM SFT",
        [
            "1. Reasoning-Mode Suppression",
            "   [TODO - Phong: Tắt <think> trên Qwen3 & Nemotron, giảm tỷ lệ unparseable từ 25.5% → ~0%.]",
            "",
            "2. Canonical Subject-Order Triplet Sorting",
            "   [TODO - Phong: Sắp xếp bộ ba theo vị trí xuất hiện đầu tiên của subject trong câu.]",
            "",
            "3. Entity-First Chain-of-Thought (CoT)",
            "   [TODO - Phong: Liệt kê Entities trước khi sinh Triples trong 1 forward pass → đẩy Micro F1 lên 0.5683.]",
        ],
    )

    add_box(
        s8,
        6.95,
        1.35,
        5.78,
        5.5,
        "Khung Ví dụ Prompt & Định dạng Entity-First CoT",
        [
            "[TODO - Nguyễn Chí Phong: Điền ví dụ Prompt chuẩn & Output CoT]",
            "",
            "Entities: Entity A; Entity B; Entity C",
            "Triples:",
            "(Entity A | predicate1 | Entity B)",
            "(Entity C | predicate2 | Entity A)",
            "",
            "• Lưu ý: Tương thích 100% với eval/parser.py sau khi tách phần header Entities.",
        ],
        fill_color=PLACEHOLDER_BG,
        border_color=PLACEHOLDER_BORDER,
    )

    # ==================================================================
    # Slide 9: Chương 2 - Evaluation & KG Fusion (Bùi Thị Bích Phượng)
    # ==================================================================
    s9 = prs.slides.add_slide(blank)
    set_bg(s9, WHITE)
    add_header(
        s9,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Đánh giá, Lọc Ảo giác & Hợp nhất Knowledge Graph",
        "Bùi Thị Bích Phượng",
        9,
    )

    add_box(
        s9,
        0.6,
        1.35,
        5.9,
        5.5,
        "Hệ thống Parser & Bộ đo Đánh giá (eval/)",
        [
            "1. Triplet Parser (eval/parser.py)",
            "   [TODO - Phượng: Quy tắc tách (s | p | o), chuẩn hóa chữ thường/dấu '_', phát hiện unparseable.]",
            "",
            "2. Bộ chỉ số Full-Triple (eval/metrics.py)",
            "   [TODO - Phượng: Micro P/R/F1, Macro F1 theo câu, Exact-Set Accuracy, loại trùng, bất biến thứ tự.]",
            "",
            "3. Phân tích phân tầng (eval/error_analysis.py)",
            "   [TODO - Phượng: Phân tích theo số bộ ba (1, 2, ≥3) và 19 domains (Seen vs. Unseen).]",
        ],
    )

    add_box(
        s9,
        6.83,
        1.35,
        5.9,
        5.5,
        "Lọc Ảo giác & Hợp nhất Đồ thị (kg_fusion/)",
        [
            "1. Entity Hallucination Filter",
            "   [TODO - Phượng: Cơ chế kiểm tra grounding thực thể so với văn bản gốc.]",
            "",
            "2. Knowledge Graph Fusion (kg_fusion/fusion.py)",
            "   [TODO - Phượng: Hợp nhất bộ ba từ nhiều văn bản, loại trùng, hợp nhất thực thể.]",
            "",
            "3. Xuất & Trực quan hóa Đồ thị (kg_fusion/visualize.py)",
            "   • Kết quả KG: 909 nodes, 2,025 triples → outputs/kg/combined.{gexf, json, png}.",
        ],
    )

    # ==================================================================
    # Slide 10: Dark Blue Demo Interlude (matching Slide 8 of template)
    # ==================================================================
    s10 = prs.slides.add_slide(blank)
    set_bg(s10, UET_DARK)

    d_kicker = s10.shapes.add_textbox(Inches(0.8), Inches(0.8), Inches(11.7), Inches(0.4))
    dkp = d_kicker.text_frame.paragraphs[0]
    dkp.text = "DEMO THỰC NGHIỆM"
    dkp.font.name = "Segoe UI"
    dkp.font.size = Pt(14)
    dkp.font.bold = True
    dkp.font.color.rgb = RGBColor(125, 211, 252)

    d_title = s10.shapes.add_textbox(Inches(0.8), Inches(1.25), Inches(11.7), Inches(0.8))
    dtp = d_title.text_frame.paragraphs[0]
    dtp.text = "HỆ THỐNG TEXT-TO-TRIPLES & KNOWLEDGE GRAPH"
    dtp.font.name = "Segoe UI"
    dtp.font.size = Pt(30)
    dtp.font.bold = True
    dtp.font.color.rgb = WHITE

    demo_steps = [
        (
            "1",
            "Giải mã Transformer From-Scratch (Beam Search B=4)",
            "python decode.py --checkpoint outputs/checkpoints/scratch_improved/best_model.pt --split test",
        ),
        (
            "2",
            "Suy luận Pretrained LLM (< 6B) — Qwen3-4B CoT & Nemotron-4B",
            "python scripts/export_llm_test_predictions.py  ·  1,779 mẫu test WebNLG+ 2020",
        ),
        (
            "3",
            "Đánh giá tổng hợp, Lọc Ảo giác & Trực quan hóa Knowledge Graph",
            "python scripts/run_webnlg_analysis.py  ·  Xuất outputs/kg/combined.{gexf, json, png}",
        ),
    ]
    for idx, (num, heading, desc) in enumerate(demo_steps):
        top = 2.35 + idx * 1.38
        card = s10.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(top), Inches(11.7), Inches(1.12)
        )
        card.fill.solid()
        card.fill.fore_color.rgb = UET_BLUE
        card.line.color.rgb = RGBColor(56, 139, 223)
        card.adjustments[0] = 0.08

        tb = s10.shapes.add_textbox(Inches(1.1), Inches(top + 0.14), Inches(11.1), Inches(0.85))
        tf = tb.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.text = f"{num}.  {heading}"
        p1.font.name = "Segoe UI"
        p1.font.size = Pt(16)
        p1.font.bold = True
        p1.font.color.rgb = WHITE
        p2 = tf.add_paragraph()
        p2.text = f"     {desc}"
        p2.font.name = "Segoe UI"
        p2.font.size = Pt(12)
        p2.font.color.rgb = RGBColor(203, 213, 225)
        p2.space_before = Pt(4)

    d_foot = s10.shapes.add_textbox(Inches(0.8), Inches(6.75), Inches(11.7), Inches(0.35))
    dfp = d_foot.text_frame.paragraphs[0]
    dfp.text = "github.com/LoiDoancode/BTL_NLP   ·   python scripts/run_pipeline.py --help"
    dfp.font.name = "Segoe UI"
    dfp.font.size = Pt(11.5)
    dfp.font.color.rgb = RGBColor(148, 163, 184)

    # ==================================================================
    # Slide 11: Chương 3 - Kết quả Tổng hợp 3 Mô hình (Phượng & Phong)
    # ==================================================================
    s11 = prs.slides.add_slide(blank)
    set_bg(s11, WHITE)
    add_header(
        s11,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Đối chuẩn thực nghiệm trên tập Test WebNLG+ 2020 (N = 1,779)",
        "Phượng & Phong",
        11,
    )

    add_table(
        s11,
        0.6,
        1.35,
        12.13,
        2.55,
        ["Mô hình", "Micro P", "Micro R", "Micro F1", "Macro F1", "Exact-Set", "Unparseable"],
        [
            [
                "Scratch Beam (B=4)",
                "0.3002",
                "0.3188",
                "0.3092",
                "0.2528",
                "0.1237",
                "0.34% (6/1,779)",
            ],
            [
                "Nemotron-4B SFT (r=64)",
                "0.5322",
                "0.5506",
                "0.5413",
                "0.5306",
                "0.3142",
                "0.00% (0/1,779)",
            ],
            [
                "Qwen3-4B SFT Std (r=64)",
                "0.5478",
                "0.5700",
                "0.5587",
                "0.5523",
                "0.3558",
                "0.00% (0/1,779)",
            ],
            [
                "Qwen3-4B SFT CoT (r=64)",
                "0.5633",
                "0.5733",
                "0.5683",
                "0.5575",
                "0.3485",
                "0.06% (1/1,779)",
            ],
        ],
        left_align_cols={0},
    )

    add_figure_slot(
        s11,
        0.6,
        4.1,
        6.5,
        2.8,
        "[TODO - Nguyễn Chí Phong]\nChèn biểu đồ LLM Training & Validation Loss\n(docs/images/llm_loss_curves.png)",
        "Hình 4. Đường cong Loss của các biến thể QLoRA SFT (< 6B)",
    )

    add_box(
        s11,
        7.35,
        4.1,
        5.38,
        2.75,
        "Nhận xét chính & Ablation",
        [
            "• [TODO - Phong: So sánh 3-shot Pre-SFT vs QLoRA SFT (+28.8 đến +50.5 điểm F1).]",
            "• [TODO - Phong: LoRA r=16 vs r=64 và hiệu quả Entity-First CoT.]",
            "• [TODO - Phượng: Tác động của Hallucination Filter lên Precision/F1.]",
        ],
    )

    # ==================================================================
    # Slide 12: Chương 3 - Phân tầng Triple & Domain (Bùi Thị Bích Phượng)
    # ==================================================================
    s12 = prs.slides.add_slide(blank)
    set_bg(s12, WHITE)
    add_header(
        s12,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Phân tích theo số bộ ba (1, 2, ≥3) và Domain (Seen vs. Unseen)",
        "Bùi Thị Bích Phượng",
        12,
    )

    add_table(
        s12,
        0.6,
        1.35,
        5.9,
        2.5,
        ["Mô hình", "1 triple (n=369)", "2 triples (n=349)", "≥3 triples (n=1,061)"],
        [
            ["Scratch Beam", "0.0354", "0.2676", "0.3411"],
            ["Qwen3-4B CoT", "0.4467", "0.6064", "0.5727"],
            ["Nemotron-4B", "0.4416", "0.5467", "0.5486"],
        ],
        left_align_cols={0},
    )

    add_table(
        s12,
        6.83,
        1.35,
        5.9,
        2.5,
        ["Mô hình", "Seen (n=966)", "Unseen (n=813)", "Chênh lệch"],
        [
            ["Scratch Beam", "0.5239", "0.0079", "+0.5160"],
            ["Qwen3-4B CoT", "0.7485", "0.3167", "+0.4318"],
            ["Nemotron-4B", "0.7334", "0.2732", "+0.4602"],
        ],
        left_align_cols={0},
    )

    add_box(
        s12,
        0.6,
        4.1,
        12.13,
        2.75,
        "Giải thích phân tích lỗi (Error Analysis Insights)",
        [
            "• [TODO - Phượng: Giải thích vì sao 1 triple của Scratch thấp (65.3% Unseen Categories + Entity Memorization), trong khi trên Seen ≥3 triples đạt tới 0.5561.]",
            "• [TODO - Phượng: So sánh các domain mạnh nhất (Monument, Company, Food) vs domain khó nhất (MusicalWork, Film, Scientist).]",
            "• [TODO - Phượng: Giới hạn bản chất của Transformer học từ đầu so với Pretrained LLM.]",
        ],
    )

    # ==================================================================
    # Slide 13: Chương 3 - Qualitative & KG Visualization (Phượng)
    # ==================================================================
    s13 = prs.slides.add_slide(blank)
    set_bg(s13, WHITE)
    add_header(
        s13,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Đánh giá định tính & Trực quan hóa Knowledge Graph",
        "Bùi Thị Bích Phượng",
        13,
    )

    add_box(
        s13,
        0.6,
        1.35,
        5.9,
        5.5,
        "Ví dụ Định tính (Qualitative Case Studies)",
        [
            "• Ca 1 — Domain quen (Seen): [TODO - Phượng: Trích 1 ví dụ cả 3 mô hình dự đoán đúng.]",
            "",
            "• Ca 2 — Domain mới (Unseen): [TODO - Phượng: Trích ví dụ Scratch bịa thực thể từ tập train, Qwen3-4B CoT trích đúng.]",
            "",
            "• Ca 3 — Lỗi thiếu bộ ba / Hallucination / Unparseable: [TODO - Phượng: Trích 1 ví dụ điển hình.]",
        ],
    )

    add_figure_slot(
        s13,
        6.75,
        1.35,
        5.98,
        5.5,
        "[TODO - Bùi Thị Bích Phượng]\nChèn hình trực quan hóa Knowledge Graph sau hợp nhất\n(outputs/kg/combined.png — 909 nodes, 2,025 triples)",
        "Hình 5. Đồ thị tri thức tổng hợp (Fused Knowledge Graph) trên WebNLG+ 2020",
    )

    # ==================================================================
    # Slide 14: Chương 3 - Vai trò và Đóng góp (matching Slide 14 template)
    # ==================================================================
    s14 = prs.slides.add_slide(blank)
    set_bg(s14, WHITE)
    add_header(
        s14,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Vai trò và đóng góp của các thành viên",
        "Cả nhóm",
        14,
    )

    add_table(
        s14,
        0.6,
        1.45,
        12.13,
        5.1,
        ["Thành viên", "Vai trò", "Công việc chính", "Đóng góp"],
        [
            [
                "Doãn Duy Lợi\n(24021549)",
                "Data Pipeline &\nTraining Strategy",
                "Tiền xử lý WebNLG+ 2020, Custom BPE Tokenizer (train-only), train_scratch.py, Curriculum Learning, Greedy/Beam Search, giải mã 1,779 mẫu test; viết IEEE Sec I–III, IV.A; chuẩn hóa repo & khung Slide.",
                "25%",
            ],
            [
                "Hoàng Lâm Tùng\n(24021661)",
                "Transformer\nFrom-Scratch Core",
                "Cài đặt lõi Transformer PyTorch thuần (Attention, PE, FFN, Masks), tích hợp Pre-LN & Weight Tying, kiểm thử gradient flow, ablation 4 biến thể, vẽ sơ đồ khối Pre-LN; viết IEEE Sec IV.B & Slide Phần 2.",
                "25%",
            ],
            [
                "Nguyễn Chí Phong\n(24020268)",
                "Pretrained LLMs\n(< 6B) Fine-tuning",
                "Khảo sát & chọn Qwen3-4B và Nemotron-4B, xây dựng pipeline QLoRA 4-bit, Target-Only Loss Masking, Triplet Sorting, Entity-First CoT, ablation LoRA rank, xuất 1,779 predictions; viết IEEE Sec IV.C & Slide Phần 3.",
                "25%",
            ],
            [
                "Bùi Thị Bích Phượng\n(24021601)",
                "Evaluation &\nKG Fusion",
                "Xây dựng parser, bộ đo Full-Triple (Micro/Macro F1, Exact-Set), Entity Hallucination Filter, phân tầng & Error Analysis, KG Fusion (.gexf/.json/.png); viết IEEE Sec V–VII & Slide Phần 4.",
                "25%",
            ],
        ],
        left_align_cols={0, 1, 2},
    )

    # ==================================================================
    # Slide 15: Kết luận & Hướng phát triển (matching Slide 15 template)
    # ==================================================================
    s15 = prs.slides.add_slide(blank)
    set_bg(s15, WHITE)
    add_header(s15, "KẾT LUẬN", "Kết luận và hướng phát triển", "Phượng & Cả nhóm", 15)

    add_table(
        s15,
        0.6,
        1.35,
        12.13,
        2.75,
        ["Mục tiêu", "Kết quả đạt được", "Đánh giá"],
        [
            ["M1. Dữ liệu & BPE", "Chuẩn hóa WebNLG+ 2020 & BPE 14,105 tokens không rò rỉ", "Đạt"],
            [
                "M2. Transformer Scratch",
                "PyTorch thuần 6L/6L + Pre-LN, WT, Curriculum (-5.37% val_loss), F1=0.3092",
                "Đạt",
            ],
            [
                "M3. Pretrained LLMs <6B",
                "QLoRA SFT 2 LLM (Qwen3-4B CoT F1=0.5683, Nemotron-4B F1=0.5413)",
                "Đạt",
            ],
            [
                "M4. Eval & KG Fusion",
                "Đánh giá đủ 1,779 mẫu, lọc ảo giác, xuất KG 909 nodes / 2,025 triples",
                "Đạt",
            ],
            [
                "M5. Báo cáo & Repo",
                "Báo cáo IEEE (EN) ≥ 6 trang, 49/49 pytest pass, CI/CD sạch",
                "Đạt",
            ],
        ],
        left_align_cols={0, 1},
    )

    add_box(
        s15,
        0.6,
        4.35,
        5.9,
        2.5,
        "Hạn chế",
        [
            "• [TODO: Transformer học từ đầu yếu trên Unseen domains/entities do thiếu tri thức tiền huấn luyện & Copy Mechanism.]",
            "• [TODO: Chưa chuẩn hóa entity linking theo URI DBpedia cho các thực thể đồng nghĩa.]",
        ],
    )

    add_box(
        s15,
        6.83,
        4.35,
        5.9,
        2.5,
        "Hướng phát triển",
        [
            "• [TODO: Tích hợp Copy Mechanism / Pointer-Generator cho nhánh Scratch.]",
            "• [TODO: Thử nghiệm RL/GRPO tối ưu trực tiếp reward F1 cho Small LLMs & Entity Linking cho KG Fusion.]",
        ],
    )

    # ==================================================================
    # Slide 16: Dark Blue Closing Slide (matching Slide 16 template)
    # ==================================================================
    s16 = prs.slides.add_slide(blank)
    set_bg(s16, UET_DARK)

    band = s16.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.7), Inches(13.333), Inches(0.06)
    )
    band.fill.solid()
    band.fill.fore_color.rgb = RGBColor(56, 189, 248)
    band.line.fill.background()

    ty = s16.shapes.add_textbox(Inches(0.8), Inches(2.25), Inches(11.7), Inches(1.2))
    typ = ty.text_frame.paragraphs[0]
    typ.text = "XIN CẢM ƠN!"
    typ.alignment = PP_ALIGN.CENTER
    typ.font.name = "Segoe UI"
    typ.font.size = Pt(48)
    typ.font.bold = True
    typ.font.color.rgb = WHITE

    sub_ty = s16.shapes.add_textbox(Inches(0.8), Inches(3.55), Inches(11.7), Inches(0.7))
    styp = sub_ty.text_frame.paragraphs[0]
    styp.text = "Thầy cô và các bạn đã lắng nghe"
    styp.alignment = PP_ALIGN.CENTER
    styp.font.name = "Segoe UI"
    styp.font.size = Pt(22)
    styp.font.color.rgb = RGBColor(203, 213, 225)

    foot_ty = s16.shapes.add_textbox(Inches(0.8), Inches(6.05), Inches(11.7), Inches(0.6))
    ftyp = foot_ty.text_frame.paragraphs[0]
    ftyp.text = "BTL Xử lý Ngôn ngữ Tự nhiên (UET-VNU)  ·  github.com/LoiDoancode/BTL_NLP"
    ftyp.alignment = PP_ALIGN.CENTER
    ftyp.font.name = "Segoe UI"
    ftyp.font.size = Pt(13)
    ftyp.font.color.rgb = RGBColor(148, 163, 184)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_PATH)
    print(f"[OK] Saved 16-slide UET-VNU template -> {OUT_PATH}")


if __name__ == "__main__":
    build_template()
