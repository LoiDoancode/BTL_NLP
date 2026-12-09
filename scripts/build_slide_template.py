"""Generate the 16-slide UET-VNU presentation skeleton for BTL NLP.

Faithfully mirrors the layout, visual hierarchy, color palette, typography,
tables, diagram boxes, figure/caption frames, Demo slide, and Closing slide
of the reference UET-VNU template, populated with basic skeleton content and
placeholders mapped to each team member's assigned responsibilities.

Output: docs/slides/BTL_NLP_Slide_Template.pptx
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = PROJECT_ROOT / "docs/slides/BTL_NLP_Slide_Template.pptx"

# Exact UET-VNU Reference Palette
UET_BLUE = RGBColor(0, 86, 179)
UET_BORDER = RGBColor(11, 102, 195)
UET_ICE = RGBColor(238, 245, 252)
FORMULA_BG = RGBColor(246, 249, 252)
FORMULA_BORDER = RGBColor(203, 213, 225)
DARK_DEMO_BG = RGBColor(10, 42, 88)
TEXT_DARK = RGBColor(24, 34, 48)
TEXT_MUTED = RGBColor(100, 116, 139)
WHITE = RGBColor(255, 255, 255)
ROW_ALT = RGBColor(245, 249, 253)
BADGE_CYAN = RGBColor(125, 211, 252)
DIVIDER_GRAY = RGBColor(216, 224, 234)
GREEN_OK = RGBColor(21, 128, 61)

TOTAL_SLIDES = 16


def render_uet_emblem_png() -> io.BytesIO:
    """Render a crisp circular UET-style emblem in memory for Slide 1."""
    size = 480
    img = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    blue = (0, 86, 179, 255)
    white = (255, 255, 255, 255)

    # Outer ring & inner white disc
    draw.ellipse((8, 8, size - 8, size - 8), outline=blue, width=18)
    draw.ellipse((34, 34, size - 34, size - 34), fill=white, outline=blue, width=6)

    # Stylized UET inner blue circle + horizontal speed bars + T stem
    draw.ellipse((52, 52, size - 52, size - 52), fill=blue)
    # Horizontal white stripes across upper T bar
    for y in (122, 144, 166, 188):
        draw.rectangle((96, y, size - 96, y + 11), fill=white)
    # Vertical white pillar forming stylized 'T' silhouette
    draw.rectangle((196, 200, 260, size - 78), fill=white)
    # Subtle inner text on left/right of stem
    try:
        font = ImageFont.truetype("arialbd.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    draw.text((104, 242), "ĐH", fill=white, font=font)
    draw.text((274, 242), "CN", fill=white, font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    border_color: RGBColor | None = None,
    border_pt: float = 1.0,
    rounded: bool = False,
    radius: float = 0.04,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(
        shape_type, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    if rounded:
        shp.adjustments[0] = radius
    return shp


def add_text(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    size: float = 12,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = TEXT_DARK,
    align=PP_ALIGN.LEFT,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = align
    p.font.name = "Segoe UI"
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.italic = italic
    p.font.color.rgb = color
    return tf


def add_header(slide, chapter: str, title: str, page_num: int, owner: str | None = None) -> None:
    """Clean white header matching the exact typography of the reference deck."""
    add_text(
        slide,
        0.55,
        0.24,
        8.2,
        0.28,
        chapter,
        size=10.5,
        bold=True,
        color=UET_BLUE,
    )
    if owner:
        add_text(
            slide,
            8.75,
            0.24,
            4.03,
            0.28,
            f"Phụ trách: {owner}",
            size=10.5,
            italic=True,
            color=TEXT_MUTED,
            align=PP_ALIGN.RIGHT,
        )
    add_text(
        slide,
        0.55,
        0.50,
        12.23,
        0.48,
        title,
        size=22,
        bold=True,
        color=TEXT_DARK,
    )
    # Subtle divider line like reference template
    add_rect(slide, 0.55, 1.03, 12.23, 0.018, DIVIDER_GRAY)
    add_rect(slide, 0.55, 1.03, 2.2, 0.022, UET_BLUE)

    # Bottom-right page number
    add_text(
        slide,
        12.0,
        7.12,
        0.78,
        0.26,
        str(page_num),
        size=10.5,
        bold=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.RIGHT,
    )


def add_figure_frame(
    slide, left: float, top: float, width: float, height: float, placeholder: str, caption: str
) -> None:
    """Placeholder figure box + centered italic caption below (matching Hình 2–7)."""
    box = add_rect(
        slide,
        left,
        top,
        width,
        height - 0.34,
        FORMULA_BG,
        border_color=FORMULA_BORDER,
        border_pt=1.0,
        rounded=True,
        radius=0.03,
    )
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = placeholder
    p.alignment = PP_ALIGN.CENTER
    p.font.name = "Segoe UI"
    p.font.size = Pt(11.5)
    p.font.italic = True
    p.font.color.rgb = TEXT_MUTED

    add_text(
        slide,
        left,
        top + height - 0.30,
        width,
        0.28,
        caption,
        size=10.5,
        italic=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )


def add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_size: float = 10.5,
    left_align_cols: set[int] | None = None,
    highlight_last_col_ok: bool = False,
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
        cell = tbl.cell(0, c)
        cell.text = ""
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = UET_BLUE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.alignment = PP_ALIGN.LEFT if c in left_align_cols else PP_ALIGN.CENTER
        p.font.name = "Segoe UI"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r, row in enumerate(rows, start=1):
        bg = WHITE if r % 2 == 1 else ROW_ALT
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = ""
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.alignment = PP_ALIGN.LEFT if c in left_align_cols else PP_ALIGN.CENTER
            p.font.name = "Segoe UI"
            p.font.size = Pt(font_size)
            is_ok = highlight_last_col_ok and c == len(headers) - 1
            p.font.bold = c == 0 or is_ok
            p.font.color.rgb = GREEN_OK if is_ok else TEXT_DARK


def add_connector_arrow(
    slide, x1: float, y1: float, x2: float, y2: float, color: RGBColor = UET_BORDER
) -> None:
    """Thin crisp connector line + small arrowhead matching Hình 1 in reference deck."""
    from pptx.enum.shapes import MSO_CONNECTOR

    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(1.75)

    # Small downward triangle tip at (x2, y2)
    tip = slide.shapes.add_shape(
        MSO_SHAPE.ISOSCELES_TRIANGLE,
        Inches(x2 - 0.07),
        Inches(y2 - 0.08),
        Inches(0.14),
        Inches(0.10),
    )
    tip.rotation = 180
    tip.fill.solid()
    tip.fill.fore_color.rgb = color
    tip.line.fill.background()


def build_template() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: COVER (Bố cục & trang trí giống hệt Slide 1 mẫu)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, WHITE)

    emblem = render_uet_emblem_png()
    s1.shapes.add_picture(emblem, Inches(0.85), Inches(0.55), width=Inches(1.18))

    add_text(
        s1,
        2.22,
        0.68,
        9.8,
        0.42,
        "ĐẠI HỌC QUỐC GIA HÀ NỘI",
        size=20,
        bold=True,
        color=UET_BLUE,
    )
    add_text(
        s1,
        2.22,
        1.10,
        9.8,
        0.45,
        "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ",
        size=22,
        bold=True,
        color=UET_BLUE,
    )
    add_rect(s1, 0.85, 1.88, 11.63, 0.015, DIVIDER_GRAY)

    add_text(
        s1,
        0.85,
        2.10,
        11.63,
        0.35,
        "MÔN HỌC: XỬ LÝ NGÔN NGỮ TỰ NHIÊN (NATURAL LANGUAGE PROCESSING)",
        size=12.5,
        bold=True,
        color=TEXT_MUTED,
    )

    pill = add_rect(s1, 0.85, 2.55, 3.35, 0.42, UET_BLUE, rounded=True, radius=0.45)
    pp = pill.text_frame.paragraphs[0]
    pp.text = "TEXT-TO-TRIPLES & KG"
    pp.alignment = PP_ALIGN.CENTER
    pp.font.name = "Segoe UI"
    pp.font.size = Pt(13)
    pp.font.bold = True
    pp.font.color.rgb = WHITE

    add_text(
        s1,
        0.85,
        3.12,
        11.63,
        1.05,
        "XÂY DỰNG ĐỒ THỊ TRI THỨC TỪ VĂN BẢN BẰNG TRANSFORMER HỌC TỪ ĐẦU\n"
        "VÀ FINE-TUNING PRETRAINED LLMs (< 6B) TRÊN TẬP DỮ LIỆU WEBNLG+ 2020",
        size=20,
        bold=True,
        color=TEXT_DARK,
    )

    add_rect(s1, 0.85, 4.35, 11.63, 0.015, DIVIDER_GRAY)

    add_text(
        s1,
        0.85,
        4.55,
        11.63,
        0.34,
        "NHÓM THỰC HIỆN – BTL NLP (UET-VNU)",
        size=13,
        bold=True,
        color=UET_BLUE,
    )
    info_tf = add_text(
        s1,
        0.85,
        4.96,
        11.63,
        1.45,
        "Nhóm trưởng: Doãn Duy Lợi (24021549)",
        size=13,
        bold=True,
        color=TEXT_DARK,
    )
    for line in [
        "Thành viên: Hoàng Lâm Tùng (24021661), Nguyễn Chí Phong (24020268), Bùi Thị Bích Phượng (24021601)",
        "Sản phẩm: github.com/LoiDoancode/BTL_NLP",
    ]:
        p = info_tf.add_paragraph()
        p.text = line
        p.font.name = "Segoe UI"
        p.font.size = Pt(13)
        p.font.color.rgb = TEXT_DARK
        p.space_before = Pt(6)

    add_text(
        s1,
        0.85,
        6.72,
        11.63,
        0.35,
        "HÀ NỘI, 12/2026",
        size=12.5,
        bold=True,
        color=UET_BLUE,
        align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 2: CHƯƠNG 1 · Bài toán và mục tiêu (Bố cục 2 cột giống Slide 2 mẫu)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, WHITE)
    add_header(
        s2, "CHƯƠNG 1  ·  TỔNG QUAN VỀ DỰ ÁN", "Bài toán và mục tiêu", 2, owner="Doãn Duy Lợi"
    )

    add_text(s2, 0.55, 1.25, 5.8, 0.36, "Bài toán", size=15, bold=True, color=UET_BLUE)
    bt_tf = add_text(
        s2,
        0.55,
        1.68,
        5.85,
        5.15,
        "1. Bài toán Text-to-Triples là gì?",
        size=12.5,
        bold=True,
        color=TEXT_DARK,
    )
    for txt, is_bold in [
        (
            "[Lợi điền định nghĩa: văn bản tiếng Anh → tập bộ ba (s, p, o) tạo Knowledge Graph.]",
            False,
        ),
        ("", False),
        ("2. Ứng dụng thực tế", True),
        (
            "[Lợi điền ứng dụng: Question Answering, Semantic Search, RAG, Fact Verification...]",
            False,
        ),
        ("", False),
        ("3. Khó khăn với cách giải thông thường", True),
        (
            "[Lợi điền thách thức: đa bộ ba chồng lấn, chuẩn full-triple khắt khe, unseen domain, hallucination...]",
            False,
        ),
    ]:
        p = bt_tf.add_paragraph()
        p.text = txt
        p.font.name = "Segoe UI"
        p.font.size = Pt(12)
        p.font.bold = is_bold
        p.font.color.rgb = TEXT_DARK if is_bold else TEXT_MUTED
        p.space_before = Pt(4)

    add_rect(s2, 6.62, 1.30, 0.015, 5.5, DIVIDER_GRAY)

    add_text(s2, 6.85, 1.25, 5.9, 0.36, "Mục tiêu", size=15, bold=True, color=UET_BLUE)
    mt_tf = add_text(
        s2,
        6.85,
        1.68,
        5.93,
        5.15,
        "M1. Dữ liệu & Tokenizer: [Lợi điền khung tiền xử lý WebNLG+ 2020 & Custom BPE train-only.]",
        size=12,
        color=TEXT_DARK,
    )
    for m in [
        "M2. Transformer From-Scratch (50%): [Khung PyTorch thuần 6L/6L + Pre-LN, Weight Tying, Curriculum, Beam Search.]",
        "M3. Pretrained LLMs < 6B (50%): [Khung QLoRA SFT cho Qwen3-4B & Nemotron-4B + Loss Masking + CoT.]",
        "M4. Đánh giá & KG Fusion: [Khung đo Micro/Macro F1, Exact-Set, lọc ảo giác & hợp nhất KG.]",
        "M5. Báo cáo & Tái lập: [Khung báo cáo IEEE ≥ 6 trang (EN) & GitHub repo chuẩn hóa.]",
    ]:
        p = mt_tf.add_paragraph()
        p.text = m
        p.font.name = "Segoe UI"
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_DARK
        p.space_before = Pt(10)

    # =========================================================================
    # SLIDE 3: CHƯƠNG 2 · Các bước triển khai trong dự án (Y hệt Hình 1 mẫu)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, WHITE)
    add_header(
        s3,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Các bước triển khai trong dự án",
        3,
        owner="Doãn Duy Lợi",
    )

    def add_flow_box(x: float, y: float, w: float, h: float, title: str, body: str) -> None:
        shp = add_rect(
            s3,
            x,
            y,
            w,
            h,
            UET_ICE,
            border_color=UET_BORDER,
            border_pt=1.5,
            rounded=True,
            radius=0.08,
        )
        tf = shp.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p0 = tf.paragraphs[0]
        p0.text = title
        p0.alignment = PP_ALIGN.CENTER
        p0.font.name = "Segoe UI"
        p0.font.size = Pt(12.5)
        p0.font.bold = True
        p0.font.color.rgb = UET_BLUE
        p1 = tf.add_paragraph()
        p1.text = body
        p1.alignment = PP_ALIGN.CENTER
        p1.font.name = "Segoe UI"
        p1.font.size = Pt(11)
        p1.font.color.rgb = TEXT_DARK
        p1.space_before = Pt(4)

    add_flow_box(
        0.95,
        1.25,
        11.43,
        1.08,
        "1. NẠP DỮ LIỆU WEBNLG+ 2020 & TIỀN XỬ LÝ",
        "Dataset GEM/web_nlg (35,426 train / 1,667 val / 1,779 test) · Chuẩn hóa (Subject | Predicate | Object)\n"
        "Huấn luyện Custom Byte-Level BPE Tokenizer (14,105 tokens) chỉ trên train split",
    )
    add_connector_arrow(s3, 6.66, 2.33, 6.66, 2.58)

    add_flow_box(
        0.95,
        2.58,
        11.43,
        1.08,
        "2. BỘ ĐIỀU PHỐI HUẤN LUYỆN & CHUẨN GIAO DIỆN ĐẦU RA",
        "Cố định seed=42 · Dynamic Padding (max_len=256) · Unified Interface Contract\n"
        "Chiến lược Curriculum Learning (3 giai đoạn) & Giải mã Greedy / Beam Search (B=4)",
    )
    add_connector_arrow(s3, 4.5, 3.66, 3.85, 3.96)
    add_connector_arrow(s3, 8.8, 3.66, 9.45, 3.96)

    add_flow_box(
        0.95,
        3.96,
        5.45,
        1.40,
        "3A. TRANSFORMER FROM-SCRATCH",
        "• Cài đặt PyTorch thuần (6 Enc / 6 Dec, d=512)\n"
        "• Cải tiến: Pre-LN + Weight Tying\n"
        "• Baseline vs Improved + Ablation 4 biến thể",
    )
    add_flow_box(
        6.93,
        3.96,
        5.45,
        1.40,
        "3B. PRETRAINED LLMs (< 6B — QLoRA)",
        "• Qwen3-4B-Instruct-2507 & Nemotron-Nano-4B\n"
        "• 4-bit NF4 + LoRA (r=64, α=128)\n"
        "• Target-Only Loss Masking + Entity-First CoT",
    )
    add_connector_arrow(s3, 3.85, 5.36, 4.5, 5.66)
    add_connector_arrow(s3, 9.45, 5.36, 8.8, 5.66)

    add_flow_box(
        0.95,
        5.66,
        11.43,
        1.08,
        "4. ĐÁNH GIÁ FULL-TRIPLE, LỌC ẢO GIÁC & HỢP NHẤT KG",
        "Micro/Macro P/R/F1 & Exact-Set (1,779 mẫu) · Entity Hallucination Filter\n"
        "KG Fusion (.gexf / .json / .png) · Error Analysis & Báo cáo chuẩn IEEE",
    )
    add_text(
        s3,
        0.95,
        6.82,
        11.43,
        0.28,
        "Hình 1. Các bước triển khai dự án Text-to-Triples & Knowledge Graph",
        size=10.5,
        italic=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 4: CHƯƠNG 2 · Dữ liệu, Custom BPE & Chiến lược Huấn luyện (Lợi)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, WHITE)
    add_header(
        s4,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Dữ liệu WebNLG+ 2020, Custom BPE & Chiến lược Huấn luyện",
        4,
        owner="Doãn Duy Lợi",
    )

    add_figure_frame(
        s4,
        0.55,
        1.20,
        12.23,
        2.75,
        "[Doãn Duy Lợi chèn sơ đồ luồng dữ liệu ① → ② → ③ → ④]\n"
        "Raw WebNLG+ (GEM/web_nlg) → Tiền xử lý & (s | p | o) → Custom BPE (train-only) → Curriculum + Beam Search",
        "Hình 2. Trình tự tiền xử lý dữ liệu, huấn luyện BPE và chiến lược huấn luyện / giải mã",
    )

    add_text(
        s4,
        0.55,
        4.18,
        5.9,
        0.34,
        "Tiền xử lý & Custom Byte-Level BPE",
        size=14,
        bold=True,
        color=UET_BLUE,
    )
    d_tf = add_text(
        s4,
        0.55,
        4.56,
        5.9,
        2.35,
        "•  Splits: 35,426 train / 1,667 val / 1,779 test (16 Seen + 3 Unseen categories).",
        size=11.5,
        color=TEXT_DARK,
    )
    for item in [
        "•  [Lợi điền chi tiết làm sạch, flattening & chuẩn hóa (s | p | o).]",
        "•  Custom BPE (14,105 tokens): train CHỈ trên train split (chống rò rỉ dữ liệu).",
    ]:
        p = d_tf.add_paragraph()
        p.text = item
        p.font.name = "Segoe UI"
        p.font.size = Pt(11.5)
        p.font.color.rgb = TEXT_DARK
        p.space_before = Pt(5)

    add_text(
        s4,
        6.85,
        4.18,
        5.9,
        0.34,
        "Curriculum Learning & Giải mã Tự hồi quy",
        size=14,
        bold=True,
        color=UET_BLUE,
    )
    c_tf = add_text(
        s4,
        6.85,
        4.56,
        5.9,
        2.35,
        "•  Curriculum 3 giai đoạn: Stage 1 (1 triple) → Stage 2 (1–2) → Stage 3 (full).",
        size=11.5,
        color=TEXT_DARK,
    )
    for item in [
        "•  [Lợi điền chi tiết Teacher Forcing, AdamW + Warmup & Label Smoothing.]",
        "•  Giải mã: [Lợi điền so sánh Greedy Search vs Beam Search (B=4).]",
    ]:
        p = c_tf.add_paragraph()
        p.text = item
        p.font.name = "Segoe UI"
        p.font.size = Pt(11.5)
        p.font.color.rgb = TEXT_DARK
        p.space_before = Pt(5)

    # =========================================================================
    # SLIDE 5: CHƯƠNG 2 · Kiến trúc Transformer From-Scratch (Tùng)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, WHITE)
    add_header(
        s5,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Kiến trúc Transformer From-Scratch (PyTorch thuần)",
        5,
        owner="Hoàng Lâm Tùng",
    )

    add_text(
        s5,
        0.55,
        1.18,
        12.23,
        0.32,
        "Các thành phần cốt lõi (không dùng nn.Transformer)",
        size=14,
        bold=True,
        color=UET_BLUE,
    )
    fbox = add_rect(
        s5,
        0.55,
        1.54,
        12.23,
        2.35,
        FORMULA_BG,
        border_color=FORMULA_BORDER,
        border_pt=1.0,
        rounded=True,
        radius=0.04,
    )
    ftf = fbox.text_frame
    ftf.word_wrap = True
    ftf.margin_left = Inches(0.22)
    ftf.margin_top = Inches(0.14)
    p0 = ftf.paragraphs[0]
    p0.text = "1. Scaled Dot-Product & Multi-Head Attention (8 heads):  [Tùng điền công thức Attention(Q, K, V)]"
    p0.font.name = "Segoe UI"
    p0.font.size = Pt(12)
    p0.font.color.rgb = TEXT_DARK
    for line in [
        "2. Sinusoidal Positional Encoding & Feed-Forward (d_ff=2048):  [Tùng điền công thức PE & FFN]",
        "3. Padding Mask & Causal Mask:  [Tùng điền cơ chế che vị trí đệm và token tương lai]",
        "4. Cấu hình Baseline (Vaswani 2017):  6 Encoder / 6 Decoder layers, d_model=512 (65.82M params)",
    ]:
        p = ftf.add_paragraph()
        p.text = line
        p.font.name = "Segoe UI"
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_DARK
        p.space_before = Pt(8)

    add_text(
        s5,
        0.55,
        4.05,
        12.23,
        0.48,
        "•  Nhận xét: [Tùng điền điểm mạnh/hạn chế của Post-LN Baseline khi huấn luyện từ đầu trên WebNLG+ 2020.]",
        size=11.5,
        color=TEXT_DARK,
    )

    add_text(
        s5,
        0.55,
        4.65,
        5.9,
        0.34,
        "Cấu trúc Encoder / Decoder Layers",
        size=13.5,
        bold=True,
        color=UET_BLUE,
    )
    add_text(
        s5,
        0.55,
        5.02,
        5.9,
        1.85,
        "•  [Tùng điền luồng Self-Attention, Cross-Attention & Residual]\n"
        "•  [Tùng điền chi tiết triển khai trong models/scratch/*]",
        size=11.5,
        color=TEXT_MUTED,
    )

    add_text(
        s5,
        6.85,
        4.65,
        5.9,
        0.34,
        "Kiểm thử & Ổn định Gradient Flow",
        size=13.5,
        bold=True,
        color=UET_BLUE,
    )
    add_text(
        s5,
        6.85,
        5.02,
        5.9,
        1.85,
        "•  [Tùng điền kết quả kiểm thử unit test & gradient flow 6 tầng]\n"
        "•  [Tùng điền độ tương thích với train_scratch.py & decode.py]",
        size=11.5,
        color=TEXT_MUTED,
    )

    # =========================================================================
    # SLIDE 6: CHƯƠNG 2 · Cải tiến Pre-LN & Weight Tying (Tùng)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, WHITE)
    add_header(
        s6,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Cải tiến Kiến trúc Scratch: Pre-LayerNorm & Weight Tying",
        6,
        owner="Hoàng Lâm Tùng",
    )

    add_table(
        s6,
        0.55,
        1.18,
        12.23,
        1.85,
        ["Biến thể", "Cơ chế Pre-LN", "Weight Tying", "Số tham số", "Hiệu quả / Ghi chú"],
        [
            ["Baseline (Post-LN)", "Không", "Không", "65.82M", "Mốc chuẩn Vaswani et al., 2017"],
            [
                "Improved (Pre-LN + WT)",
                "Có",
                "Có",
                "51.36M (-21.96%)",
                "[Tùng điền kết quả ablation 4 biến thể]",
            ],
        ],
        col_widths=[2.6, 1.5, 1.5, 2.1, 4.53],
        left_align_cols={0, 4},
    )
    add_text(
        s6,
        0.55,
        3.08,
        12.23,
        0.26,
        "Bảng 1. So sánh cấu hình cải tiến kiến trúc Transformer From-Scratch",
        size=10.5,
        italic=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )

    add_figure_frame(
        s6,
        0.55,
        3.44,
        12.23,
        2.75,
        "[Hoàng Lâm Tùng chèn sơ đồ khối kiến trúc Pre-LN]\n"
        "docs/images/transformer_preln_architecture.png",
        "Hình 3. Sơ đồ khối kiến trúc Transformer Pre-LN & cơ chế Weight Tying",
    )

    add_text(
        s6,
        0.55,
        6.26,
        12.23,
        0.72,
        "[Tùng điền giải thích ngắn gọn: Tại sao Pre-LN ổn định gradient không cần warmup gắt và Weight Tying giảm 21.96% tham số?]",
        size=11.5,
        italic=True,
        color=TEXT_MUTED,
    )

    # =========================================================================
    # SLIDE 7: CHƯƠNG 2 · Fine-tuning Pretrained LLMs < 6B (Phong)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, WHITE)
    add_header(
        s7,
        "CHƯƠNG 2  ·  GIẢI PHÁP THỰC HIỆN",
        "Fine-tuning Pretrained LLMs (< 6B): QLoRA & Entity-First CoT",
        7,
        owner="Nguyễn Chí Phong",
    )

    qbox = add_rect(
        s7,
        0.55,
        1.18,
        12.23,
        2.05,
        FORMULA_BG,
        border_color=FORMULA_BORDER,
        border_pt=1.0,
        rounded=True,
        radius=0.04,
    )
    qtf = qbox.text_frame
    qtf.word_wrap = True
    qtf.margin_left = Inches(0.22)
    qtf.margin_top = Inches(0.12)
    qp0 = qtf.paragraphs[0]
    qp0.text = "1. QLoRA 4-bit NF4 (r=64, α=128):  [Phong điền công thức h = W₀x + (α/r)BAx trên 7 projections]"
    qp0.font.name = "Segoe UI"
    qp0.font.size = Pt(11.5)
    qp0.font.color.rgb = TEXT_DARK
    for line in [
        "2. Target-Only Loss Masking (-100):  [Phong điền cách chỉ tính loss trên phần assistant triples]",
        "3. Reasoning Suppression & Canonical Sorting:  [Phong điền cách tắt <think> & sắp xếp subject]",
        "4. Entity-First CoT Prompting:  [Phong điền mẫu định dạng Entities: ... -> Triples: ...]",
    ]:
        p = qtf.add_paragraph()
        p.text = line
        p.font.name = "Segoe UI"
        p.font.size = Pt(11.5)
        p.font.color.rgb = TEXT_DARK
        p.space_before = Pt(6)

    add_figure_frame(
        s7,
        0.55,
        3.35,
        12.23,
        2.35,
        "[Nguyễn Chí Phong chèn biểu đồ Loss huấn luyện LLMs]\ndocs/images/llm_loss_curves.png",
        "Hình 4. Đường cong Train/Val Loss của các biến thể QLoRA SFT trên RTX 4090",
    )

    add_text(
        s7,
        0.55,
        5.78,
        12.23,
        0.30,
        "Tại sao chọn QLoRA + Entity-First CoT cho Qwen3-4B & Nemotron-4B?",
        size=13,
        bold=True,
        color=UET_BLUE,
    )
    add_text(
        s7,
        0.55,
        6.10,
        12.23,
        0.90,
        "•  [Phong điền tiêu chí chọn 2 LLM < 6B (4.02B & 4.51B) và chi phí VRAM 13.45–18.28 GB trên RTX 4090.]\n"
        "•  [Phong điền kết quả ablation LoRA r=16 vs r=64 và lợi ích của Entity-First CoT.]",
        size=11.5,
        italic=True,
        color=TEXT_MUTED,
    )

    # =========================================================================
    # SLIDE 8: DEMO THỰC NGHIỆM (Nền xanh đậm y hệt Slide 8 mẫu)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, DARK_DEMO_BG)

    add_text(s8, 0.75, 0.65, 11.8, 0.38, "DEMO THỰC NGHIỆM", size=13, bold=True, color=BADGE_CYAN)
    add_text(
        s8,
        0.75,
        1.05,
        11.8,
        0.65,
        "HỆ THỐNG TEXT-TO-TRIPLES & KNOWLEDGE GRAPH FUSION",
        size=26,
        bold=True,
        color=WHITE,
    )

    demo_steps = [
        (
            "1",
            "Trích xuất bộ ba với Transformer From-Scratch (Beam Search B=4)",
            "[Mô tả bước chạy demo giải mã từ checkpoint 20-epoch trên văn bản mẫu]",
        ),
        (
            "2",
            "Trích xuất bộ ba với Pretrained LLMs < 6B (Qwen3-4B CoT & Nemotron-4B)",
            "[Mô tả bước chạy suy luận QLoRA & so sánh độ chính xác trên câu nhiều bộ ba / domain mới]",
        ),
        (
            "3",
            "Lọc Ảo giác & Trực quan hóa Knowledge Graph hợp nhất",
            "[Mô tả bước xuất combined.gexf / combined.json / combined.png (909 nút, 2,025 bộ ba)]",
        ),
    ]
    for idx, (num, head, desc) in enumerate(demo_steps):
        y = 2.15 + idx * 1.45
        circ = add_rect(s8, 0.75, y, 0.68, 0.68, UET_BORDER, rounded=True, radius=0.5)
        cp = circ.text_frame.paragraphs[0]
        cp.text = num
        cp.alignment = PP_ALIGN.CENTER
        cp.font.name = "Segoe UI"
        cp.font.size = Pt(18)
        cp.font.bold = True
        cp.font.color.rgb = WHITE

        add_text(s8, 1.65, y - 0.04, 10.9, 0.40, head, size=16.5, bold=True, color=WHITE)
        add_text(
            s8,
            1.65,
            y + 0.36,
            10.9,
            0.42,
            desc,
            size=12.5,
            italic=True,
            color=RGBColor(203, 213, 225),
        )

    add_text(
        s8,
        0.75,
        6.72,
        11.8,
        0.35,
        "github.com/LoiDoancode/BTL_NLP   ·   python scripts/run_pipeline.py --help",
        size=12,
        color=RGBColor(148, 163, 184),
    )

    # =========================================================================
    # SLIDE 9: CHƯƠNG 3 · Công nghệ và bộ công cụ sử dụng (Y hệt Bảng 2 mẫu)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    set_bg(s9, WHITE)
    add_header(
        s9,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Công nghệ và bộ công cụ sử dụng",
        9,
        owner="Cả nhóm",
    )

    add_table(
        s9,
        0.55,
        1.20,
        12.23,
        5.35,
        ["Công nghệ / Thư viện", "Vai trò trong dự án", "Tính năng được tận dụng"],
        [
            [
                "PyTorch (>= 2.2)",
                "Xây dựng Transformer From-Scratch",
                "Attention thuần, Pre-LN, Weight Tying, Curriculum, Beam Search",
            ],
            [
                "HF Tokenizers",
                "Custom Byte-Level BPE Tokenizer",
                "Huấn luyện BPE 14,105 tokens chỉ trên tập train (zero leakage)",
            ],
            [
                "Transformers + PEFT + TRL",
                "Fine-tuning Pretrained LLMs < 6B",
                "SFT Qwen3-4B & Nemotron-4B với LoRA (r=64) & Loss Masking",
            ],
            [
                "bitsandbytes (NF4)",
                "Lượng tử hóa QLoRA 4-bit",
                "Giảm VRAM còn ~13–18 GB trên RTX 4090 (24 GB)",
            ],
            [
                "NetworkX & Matplotlib",
                "Hợp nhất & Trực quan hóa KG",
                "Xuất combined.gexf, combined.json, biểu đồ Loss & đồ thị KG",
            ],
            [
                "Pytest, Ruff & GitHub CI",
                "Kiểm thử & Chuẩn hóa mã nguồn",
                "49/49 unit tests tự động, kiểm tra quy tắc cấm nn.Transformer",
            ],
            [
                "LaTeX (IEEE Template)",
                "Soạn thảo báo cáo khoa học",
                "Báo cáo chuẩn IEEE tiếng Anh ≥ 6 trang, công thức & bảng số liệu",
            ],
        ],
        col_widths=[3.0, 3.6, 5.63],
        left_align_cols={0, 1, 2},
    )
    add_text(
        s9,
        0.55,
        6.68,
        12.23,
        0.28,
        "Bảng 2. Công nghệ, công cụ sử dụng và tính năng được tận dụng trong dự án",
        size=10.5,
        italic=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 10: CHƯƠNG 3 · Đối chuẩn thực nghiệm trên 1,779 mẫu Test (Phượng)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    set_bg(s10, WHITE)
    add_header(
        s10,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Đối chuẩn thực nghiệm trên tập Test WebNLG+ 2020 (N = 1,779)",
        10,
        owner="Bùi Thị Bích Phượng",
    )

    add_text(
        s10,
        0.55,
        1.16,
        12.23,
        0.28,
        "Bảng 3. Thông số cấu hình và kết quả đối chuẩn Full-Triple trên 1,779 mẫu test WebNLG+ 2020",
        size=10.5,
        italic=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )
    add_table(
        s10,
        0.55,
        1.50,
        12.23,
        4.15,
        [
            "STT",
            "Mô hình",
            "Micro P",
            "Micro R",
            "Micro F1",
            "Macro F1",
            "Exact-Set",
            "Unparseable",
        ],
        [
            [
                "1",
                "Scratch Beam (B=4)",
                "0.3002",
                "0.3188",
                "0.3092",
                "0.2528",
                "0.1237",
                "6 / 1,779",
            ],
            [
                "2",
                "Qwen3-4B (3-shot Pre-SFT)",
                "0.2666",
                "0.2749",
                "0.2706",
                "0.2802",
                "0.0961",
                "1 / 1,779",
            ],
            [
                "3",
                "Nemotron-4B SFT (r=64)",
                "0.5322",
                "0.5506",
                "0.5413",
                "0.5306",
                "0.3142",
                "0 / 1,779",
            ],
            [
                "4",
                "Qwen3-4B SFT Std (r=64)",
                "0.5478",
                "0.5700",
                "0.5587",
                "0.5523",
                "0.3558",
                "0 / 1,779",
            ],
            [
                "5",
                "Qwen3-4B SFT CoT (r=64)",
                "0.5633",
                "0.5733",
                "0.5683",
                "0.5575",
                "0.3485",
                "1 / 1,779",
            ],
            [
                "6",
                "[Phượng bổ sung kết quả sau Hallucination Filter]",
                "—",
                "—",
                "—",
                "—",
                "—",
                "—",
            ],
        ],
        col_widths=[0.65, 3.65, 1.25, 1.25, 1.35, 1.35, 1.35, 1.38],
        left_align_cols={1},
    )
    add_text(
        s10,
        0.55,
        5.82,
        12.23,
        1.05,
        "•  Toàn bộ dự đoán được chuẩn hóa và chấm điểm thống nhất bằng eval/parser.py & eval/metrics.py (không phân biệt thứ tự, loại trùng).\n"
        "•  [Phượng bổ sung nhận xét tổng quan về khoảng cách giữa Transformer From-Scratch và Pretrained LLMs < 6B.]",
        size=11,
        color=TEXT_DARK,
    )

    # =========================================================================
    # SLIDE 11: CHƯƠNG 3 · Đối chuẩn hiệu năng Scratch vs LLMs (Phượng & Phong)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    set_bg(s11, WHITE)
    add_header(
        s11,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Đối chuẩn hiệu năng: Transformer Scratch vs. Pretrained LLMs (< 6B)",
        11,
        owner="Phượng & Phong",
    )

    add_figure_frame(
        s11,
        0.55,
        1.18,
        12.23,
        2.75,
        "[Phượng & Phong chèn biểu đồ so sánh hiệu năng (F1 / Exact-Set / Loss Curves)]\n"
        "(VD: docs/images/scratch_loss_curves.png hoặc biểu đồ cột đối chiếu các mô hình)",
        "Hình 5. So sánh hiệu năng và độ hội tụ giữa Transformer From-Scratch và Pretrained LLMs (< 6B)",
    )

    add_table(
        s11,
        0.55,
        4.05,
        12.23,
        2.05,
        [
            "Tiêu chí đối chiếu",
            "Scratch Beam (51.4M)",
            "Nemotron-4B SFT (4.51B)",
            "Qwen3-4B CoT (4.02B)",
        ],
        [
            ["Micro F1 / Exact-Set", "0.3092 / 0.1237", "0.5413 / 0.3142", "0.5683 / 0.3485"],
            [
                "Thời gian train / VRAM",
                "[Lợi điền]",
                "35.2 phút / 16.62 GB",
                "48.5 phút / 13.45 GB",
            ],
            [
                "Thế mạnh chính",
                "Học ổn trên Seen domains",
                "0% lỗi parse, latency 88 ms",
                "F1 cao nhất, mạnh Unseen CoT",
            ],
        ],
        col_widths=[2.7, 3.1, 3.2, 3.23],
        left_align_cols={0},
    )
    add_text(
        s11,
        0.55,
        6.22,
        12.23,
        0.72,
        "* Kết luận đối chiếu: [Phượng & Phong điền nhận xét đánh đổi giữa độ chính xác và chi phí phần cứng / thời gian huấn luyện.]",
        size=11,
        italic=True,
        color=TEXT_DARK,
    )

    # =========================================================================
    # SLIDE 12: CHƯƠNG 3 · Hiệu quả các Cải tiến (Tùng, Phong, Phượng)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    set_bg(s12, WHITE)
    add_header(
        s12,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Hiệu quả của các Cải tiến (Pre-LN, CoT & Hallucination Filter)",
        12,
        owner="Tùng, Phong & Phượng",
    )

    add_figure_frame(
        s12,
        0.55,
        1.18,
        12.23,
        2.85,
        "[Nhóm chèn biểu đồ tác động của các cải tiến (Ablation / Trước vs. Sau cải tiến)]",
        "Hình 6. Tác động định lượng của các cải tiến kiến trúc và phương pháp huấn luyện",
    )

    add_table(
        s12,
        0.55,
        4.18,
        8.25,
        2.25,
        ["Kỹ thuật cải tiến", "Mốc trước cải tiến", "Kết quả sau cải tiến"],
        [
            [
                "Pre-LN + Weight Tying + CL (Scratch)",
                "Val Loss 1.4652 (65.8M)",
                "1.3865 (-5.37%, 51.4M)",
            ],
            ["LoRA Rank (Qwen3-4B: r=16 → r=64)", "Micro F1 0.5543", "Micro F1 0.5587"],
            ["Entity-First CoT (Qwen3-4B)", "Std F1 0.5587", "CoT F1 0.5683"],
            ["Entity Hallucination Filter", "[Phượng điền trước lọc]", "[Phượng điền sau lọc]"],
        ],
        col_widths=[3.45, 2.35, 2.45],
        left_align_cols={0},
    )
    add_text(
        s12,
        0.55,
        6.50,
        8.25,
        0.28,
        "Bảng 4. So sánh kết quả trước và sau khi áp dụng các cải tiến",
        size=10,
        italic=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )

    kpi = add_rect(
        s12,
        9.05,
        4.18,
        3.73,
        2.55,
        UET_ICE,
        border_color=UET_BORDER,
        border_pt=1.5,
        rounded=True,
        radius=0.06,
    )
    ktf = kpi.text_frame
    ktf.word_wrap = True
    ktf.vertical_anchor = MSO_ANCHOR.MIDDLE
    kp0 = ktf.paragraphs[0]
    kp0.text = "+25.9 điểm F1"
    kp0.alignment = PP_ALIGN.CENTER
    kp0.font.name = "Segoe UI"
    kp0.font.size = Pt(24)
    kp0.font.bold = True
    kp0.font.color.rgb = UET_BLUE
    kp1 = ktf.add_paragraph()
    kp1.text = (
        "Qwen3-4B CoT (0.5683) so với\nScratch Beam (0.3092)\n\n[Nhóm chỉnh KPI nổi bật tại đây]"
    )
    kp1.alignment = PP_ALIGN.CENTER
    kp1.font.name = "Segoe UI"
    kp1.font.size = Pt(11.5)
    kp1.font.color.rgb = TEXT_DARK
    kp1.space_before = Pt(8)

    # =========================================================================
    # SLIDE 13: CHƯƠNG 3 · Phân tích Phân tầng, Error Analysis & KG (Phượng)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    set_bg(s13, WHITE)
    add_header(
        s13,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Phân tích Phân tầng, Error Analysis & Knowledge Graph Fusion",
        13,
        owner="Bùi Thị Bích Phượng",
    )

    add_figure_frame(
        s13,
        0.55,
        1.18,
        12.23,
        3.15,
        "[Bùi Thị Bích Phượng chèn hình trực quan hóa Knowledge Graph / biểu đồ phân tầng]\n"
        "outputs/kg/combined.png (909 nút, 2,025 bộ ba sau hợp nhất & lọc ảo giác)",
        "Hình 7. Trực quan hóa Knowledge Graph hợp nhất từ kết quả trích xuất đa văn bản",
    )

    add_table(
        s13,
        0.55,
        4.42,
        12.23,
        1.85,
        [
            "Mô hình",
            "1 triple (n=369)",
            "2 triples (n=349)",
            "≥3 triples (n=1,061)",
            "Seen (n=966)",
            "Unseen (n=813)",
        ],
        [
            ["Scratch Beam", "0.0354", "0.2676", "0.3411", "0.5239", "0.0079"],
            ["Qwen3-4B CoT", "0.4467", "0.6064", "0.5727", "[Phượng điền]", "[Phượng điền]"],
            ["Nemotron-4B SFT", "0.4416", "0.5467", "0.5486", "[Phượng điền]", "[Phượng điền]"],
        ],
        col_widths=[2.23, 2.0, 2.0, 2.1, 1.95, 1.95],
        left_align_cols={0},
    )
    add_text(
        s13,
        0.55,
        6.34,
        12.23,
        0.65,
        "•  [Phượng bổ sung: Giải thích mốc 1 triple = 0.0354 của Scratch (65.3% Unseen Categories + Entity Memorization) & 1–2 ví dụ Error Analysis.]",
        size=10.5,
        italic=True,
        color=TEXT_MUTED,
    )

    # =========================================================================
    # SLIDE 14: CHƯƠNG 3 · Vai trò và đóng góp của các thành viên (Y hệt Bảng 5 mẫu)
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    set_bg(s14, WHITE)
    add_header(
        s14,
        "CHƯƠNG 3  ·  KẾT QUẢ TRIỂN KHAI VÀ ĐÁNH GIÁ",
        "Vai trò và đóng góp của các thành viên",
        14,
        owner="Cả nhóm",
    )

    add_table(
        s14,
        0.55,
        1.30,
        12.23,
        5.15,
        ["Thành viên", "Vai trò", "Công việc chính", "Đóng góp"],
        [
            [
                "Doãn Duy Lợi\n(Nhóm trưởng)",
                "Data Pipeline &\nTraining Strategy",
                "Tiền xử lý WebNLG+ 2020; huấn luyện Custom BPE Tokenizer (train-only); xây dựng train_scratch.py, Curriculum Learning & Beam Search; chuẩn hóa repo, viết Section I–III, IV.A & Slide Phần 1.",
                "25%",
            ],
            [
                "Hoàng Lâm Tùng",
                "Transformer\nFrom-Scratch Core",
                "Cài đặt PyTorch thuần (Attention, PE, FFN, Masking); tích hợp Pre-LN & Weight Tying; thực hiện ablation 4 biến thể; vẽ sơ đồ khối kiến trúc; soạn Section IV.B & Slide Phần 2.",
                "25%",
            ],
            [
                "Nguyễn Chí Phong",
                "Pretrained LLMs\n(< 6B) Fine-tuning",
                "Khảo sát & QLoRA SFT 4-bit cho Qwen3-4B & Nemotron-4B; Target-Only Loss Masking, Canonical Sorting & Entity-First CoT; xuất 1,779 test predictions; soạn Section IV.C & Slide Phần 3.",
                "25%",
            ],
            [
                "Bùi Thị Bích Phượng",
                "Evaluation &\nKG Fusion",
                "Xây dựng Parser, Full-Triple Metrics & Entity Hallucination Filter; chạy Error Analysis (1/2/≥3 triples & domain); hợp nhất KG (.gexf/.json/.png); soạn Section V–VII & Slide Kết quả.",
                "25%",
            ],
        ],
        col_widths=[2.25, 2.25, 6.53, 1.20],
        left_align_cols={0, 1, 2},
    )
    add_text(
        s14,
        0.55,
        6.56,
        12.23,
        0.28,
        "Bảng 5. Phân công và mức đóng góp",
        size=10.5,
        italic=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )

    # =========================================================================
    # SLIDE 15: KẾT LUẬN · Kết luận và hướng phát triển (Y hệt Slide 15 mẫu)
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    set_bg(s15, WHITE)
    add_header(s15, "KẾT LUẬN", "Kết luận và hướng phát triển", 15, owner="Bùi Thị Bích Phượng")

    add_table(
        s15,
        0.55,
        1.18,
        12.23,
        2.75,
        ["Mục tiêu", "Kết quả", "Đánh giá"],
        [
            [
                "M1. Dữ liệu & BPE",
                "Chuẩn hóa WebNLG+ 2020 & Custom BPE 14,105 tokens (train-only)",
                "Đạt",
            ],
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
            ["M5. Báo cáo & Repo", "Báo cáo IEEE ≥ 6 trang (EN), 49/49 unit tests pass", "Đạt"],
        ],
        col_widths=[2.7, 8.13, 1.4],
        left_align_cols={0, 1},
        highlight_last_col_ok=True,
    )
    add_text(
        s15,
        0.55,
        3.98,
        12.23,
        0.26,
        "Bảng 6. Đối chiếu mục tiêu và kết quả",
        size=10.5,
        italic=True,
        color=TEXT_MUTED,
        align=PP_ALIGN.CENTER,
    )

    add_text(s15, 0.55, 4.35, 5.9, 0.34, "Hạn chế", size=14, bold=True, color=UET_BLUE)
    add_text(
        s15,
        0.55,
        4.72,
        5.9,
        2.10,
        "•  Transformer From-Scratch yếu trên Unseen Domains/Entities (Entity Memorization).\n"
        "•  [Nhóm điền thêm hạn chế về chi phí suy luận CoT & độ bao phủ ontology.]",
        size=11.5,
        color=TEXT_DARK,
    )

    add_rect(s15, 6.62, 4.40, 0.015, 2.35, DIVIDER_GRAY)

    add_text(s15, 6.85, 4.35, 5.9, 0.34, "Hướng phát triển", size=14, bold=True, color=UET_BLUE)
    add_text(
        s15,
        6.85,
        4.72,
        5.9,
        2.10,
        "•  Tích hợp Copy Mechanism / Pointer-Generator cho Transformer From-Scratch.\n"
        "•  Thử nghiệm RL (GRPO với reward là Full-Triple F1) & Entity Linking vào DBpedia.\n"
        "•  [Nhóm bổ sung thêm hướng mở rộng nếu cần.]",
        size=11.5,
        color=TEXT_DARK,
    )

    # =========================================================================
    # SLIDE 16: XIN CẢM ƠN! (Y hệt Slide 16 mẫu)
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    set_bg(s16, DARK_DEMO_BG)

    add_text(
        s16,
        0.8,
        2.45,
        11.73,
        1.0,
        "XIN CẢM ƠN!",
        size=46,
        bold=True,
        color=WHITE,
        align=PP_ALIGN.CENTER,
    )
    add_text(
        s16,
        0.8,
        3.60,
        11.73,
        0.55,
        "Thầy cô và các bạn đã theo dõi",
        size=20,
        color=RGBColor(203, 213, 225),
        align=PP_ALIGN.CENTER,
    )
    add_text(
        s16,
        0.8,
        5.85,
        11.73,
        0.45,
        "Nhóm thực hiện  ·  Xử lý Ngôn ngữ Tự nhiên (UET-VNU)  ·  github.com/LoiDoancode/BTL_NLP",
        size=12.5,
        color=RGBColor(148, 163, 184),
        align=PP_ALIGN.CENTER,
    )
    add_text(
        s16,
        12.0,
        7.12,
        0.78,
        0.26,
        str(TOTAL_SLIDES),
        size=10.5,
        bold=True,
        color=RGBColor(148, 163, 184),
        align=PP_ALIGN.RIGHT,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_PATH)
    print(f"[OK] Saved 16-slide UET-VNU skeleton -> {OUT_PATH}")


if __name__ == "__main__":
    build_template()
