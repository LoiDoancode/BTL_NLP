"""
Vẽ sơ đồ minh họa trực quan Đầu vào (Input) -> Mô hình -> Đầu ra (Triples & Knowledge Graph)
cho slide thuyết trình BTL NLP.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.6,
    radius: float = 0.18,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.06,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#334155",
    lw: float = 2.0,
    rad: float = 0.0,
    zorder: int = 5,
) -> None:
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=7,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(arr)


def build_io_diagram(output_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    fig, ax = plt.subplots(figsize=(13.6, 5.8), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    # Tiêu đề tổng quan trên đỉnh sơ đồ
    ax.text(
        6.8,
        5.48,
        "MINH HỌA ĐẦU VÀO – ĐẦU RA BÀI TOÁN TEXT-TO-TRIPLES (WebNLG+ 2020)",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        6.8,
        5.14,
        "Trích xuất các bộ ba tri thức (Subject | Predicate | Object) từ văn bản tự nhiên và hợp nhất thành Đồ thị tri thức",
        ha="center",
        va="center",
        fontsize=9.3,
        color="#475569",
    )

    # ==========================================================
    # CỘT 1: ĐẦU VÀO (INPUT)
    # ==========================================================
    _box(ax, 0.25, 0.65, 3.25, 4.10, fc="#eff6ff", ec="#2563eb", lw=1.8, radius=0.20)
    _box(ax, 0.42, 4.18, 2.91, 0.40, fc="#1d4ed8", ec="#1d4ed8", lw=1.0, radius=0.10, zorder=3)
    ax.text(
        1.875,
        4.38,
        "1. ĐẦU VÀO (INPUT)",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color="#ffffff",
        zorder=4,
    )
    ax.text(
        1.875,
        3.86,
        "Văn bản tiếng Anh phi cấu trúc\n(Mẫu test_3 · Category: Athlete)",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#1e40af",
        fontweight="bold",
    )

    # Hộp chứa câu input
    _box(ax, 0.45, 1.95, 2.85, 1.55, fc="#ffffff", ec="#93c5fd", lw=1.3, radius=0.14, zorder=3)
    ax.text(
        1.875,
        2.72,
        "\"185 centimetre tall\nAleksandr Prudnikov\nplayed for the\nOtkrytiye Arena based\nFC Spartak, Moscow.\"",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#0f172a",
        style="italic",
        linespacing=1.38,
        zorder=4,
    )

    # Ghi chú thực thể nhận diện
    ax.text(
        1.875,
        1.22,
        "Thông tin ẩn trong câu:\n• Thực thể: Aleksandr Prudnikov,\n  FC Spartak Moscow, Otkrytiye Arena\n• Thuộc tính: height = 185.0 cm",
        ha="center",
        va="center",
        fontsize=7.9,
        color="#334155",
        linespacing=1.35,
    )

    # ==========================================================
    # CỘT 2: MÔ HÌNH XỬ LÝ (MODEL)
    # ==========================================================
    _box(ax, 4.05, 1.45, 2.35, 2.55, fc="#f5f3ff", ec="#7c3aed", lw=1.8, radius=0.20)
    _box(ax, 4.20, 3.45, 2.05, 0.38, fc="#6d28d9", ec="#6d28d9", lw=1.0, radius=0.10, zorder=3)
    ax.text(
        5.225,
        3.64,
        "2. MÔ HÌNH",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color="#ffffff",
        zorder=4,
    )

    _box(ax, 4.22, 2.52, 2.01, 0.68, fc="#ffffff", ec="#c4b5fd", lw=1.2, radius=0.12, zorder=3)
    ax.text(
        5.225,
        2.86,
        "Nhánh 1: Transformer\nFrom-Scratch (51.4M)",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color="#4c1d95",
        zorder=4,
    )

    _box(ax, 4.22, 1.66, 2.01, 0.68, fc="#ffffff", ec="#c4b5fd", lw=1.2, radius=0.12, zorder=3)
    ax.text(
        5.225,
        2.00,
        "Nhánh 2: Small LLMs < 6B\n(Qwen3-4B / Nemotron-4B)",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#4c1d95",
        zorder=4,
    )

    # Mũi tên Input -> Model -> Output
    _arrow(ax, (3.55, 2.72), (4.01, 2.72), color="#1d4ed8", lw=2.2)
    _arrow(ax, (6.44, 2.72), (6.92, 2.72), color="#047857", lw=2.2)

    # ==========================================================
    # CỘT 3: ĐẦU RA (OUTPUT: TRIPLES + KNOWLEDGE GRAPH)
    # ==========================================================
    _box(ax, 6.96, 0.35, 6.40, 4.55, fc="#ecfdf5", ec="#059669", lw=1.8, radius=0.20)
    _box(ax, 7.15, 4.34, 6.02, 0.40, fc="#047857", ec="#047857", lw=1.0, radius=0.10, zorder=3)
    ax.text(
        10.16,
        4.54,
        "3. ĐẦU RA (OUTPUT): CHUỖI BỘ BA & ĐỒ THỊ TRI THỨC",
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color="#ffffff",
        zorder=4,
    )

    # Phần 3A: Chuỗi Triples chuẩn Interface Contract
    ax.text(
        7.20,
        4.04,
        "A. Chuỗi bộ ba chuẩn hóa (Subject | Predicate | Object):",
        ha="left",
        va="center",
        fontsize=8.7,
        fontweight="bold",
        color="#065f46",
    )
    _box(ax, 7.18, 2.86, 5.96, 0.98, fc="#ffffff", ec="#6ee7b7", lw=1.3, radius=0.12, zorder=3)
    triples_text = (
        "(Aleksandr Prudnikov | height | 185.0 (centimetres)) |\n"
        "(FC Spartak Moscow | ground | Otkrytiye Arena) |\n"
        "(Aleksandr Prudnikov | club | FC Spartak Moscow)"
    )
    ax.text(
        7.34,
        3.35,
        triples_text,
        ha="left",
        va="center",
        fontsize=8.2,
        family="monospace",
        color="#0f172a",
        linespacing=1.42,
        zorder=4,
    )

    # Phần 3B: Đồ thị tri thức (Knowledge Graph)
    ax.text(
        7.20,
        2.56,
        "B. Biểu diễn Đồ thị Tri thức (Knowledge Graph) sau hợp nhất:",
        ha="left",
        va="center",
        fontsize=8.7,
        fontweight="bold",
        color="#065f46",
    )
    _box(ax, 7.18, 0.52, 5.96, 1.85, fc="#ffffff", ec="#6ee7b7", lw=1.3, radius=0.14, zorder=3)

    # Các node trong mini KG
    # Node 1: Aleksandr Prudnikov (trái)
    _box(ax, 7.36, 1.24, 1.72, 0.54, fc="#dbeafe", ec="#2563eb", lw=1.5, radius=0.14, zorder=4)
    ax.text(
        8.22,
        1.51,
        "Aleksandr\nPrudnikov",
        ha="center",
        va="center",
        fontsize=8.1,
        fontweight="bold",
        color="#1e3a8a",
        zorder=5,
    )

    # Node 2: 185.0 (centimetres) (trên phải)
    _box(ax, 10.65, 1.72, 2.25, 0.44, fc="#fef3c7", ec="#d97706", lw=1.4, radius=0.14, zorder=4)
    ax.text(
        11.775,
        1.94,
        "185.0 (centimetres)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#92400e",
        zorder=5,
    )

    # Node 3: FC Spartak Moscow (dưới giữa)
    _box(ax, 9.05, 0.72, 1.72, 0.46, fc="#dbeafe", ec="#2563eb", lw=1.5, radius=0.14, zorder=4)
    ax.text(
        9.91,
        0.95,
        "FC Spartak Moscow",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#1e3a8a",
        zorder=5,
    )

    # Node 4: Otkrytiye Arena (dưới phải)
    _box(ax, 11.62, 0.72, 1.38, 0.46, fc="#ede9fe", ec="#7c3aed", lw=1.4, radius=0.14, zorder=4)
    ax.text(
        12.31,
        0.95,
        "Otkrytiye Arena",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#4c1d95",
        zorder=5,
    )

    # Cạnh & nhãn quan hệ
    # Prudnikov -> 185.0 (height)
    _arrow(ax, (9.12, 1.63), (10.60, 1.92), color="#b45309", lw=1.6)
    ax.text(
        9.82,
        1.93,
        "height",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#b45309",
        bbox=dict(boxstyle="round,pad=0.16", fc="#fffbeb", ec="none"),
        zorder=6,
    )

    # Prudnikov -> FC Spartak Moscow (club)
    _arrow(ax, (8.60, 1.21), (9.02, 0.98), color="#1d4ed8", lw=1.6)
    ax.text(
        8.66,
        0.94,
        "club",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.16", fc="#eff6ff", ec="none"),
        zorder=6,
    )

    # FC Spartak Moscow -> Otkrytiye Arena (ground)
    _arrow(ax, (10.81, 0.95), (11.57, 0.95), color="#6d28d9", lw=1.6)
    ax.text(
        11.19,
        1.18,
        "ground",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#6d28d9",
        bbox=dict(boxstyle="round,pad=0.16", fc="#f5f3ff", ec="none"),
        zorder=6,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.2)
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved I/O diagram to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Input-Output diagram for slides")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/images/io_example_diagram.png"),
        help="Output PNG path",
    )
    args = parser.parse_args()
    build_io_diagram(args.output)


if __name__ == "__main__":
    main()
