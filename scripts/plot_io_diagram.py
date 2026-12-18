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
        "Văn bản tiếng Anh phi cấu trúc\n(Mẫu test_1 · Category: Astronaut)",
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
        '"Nie Haisheng,\nborn on October 13, 1964,\nworked as a fighter pilot."',
        ha="center",
        va="center",
        fontsize=9.6,
        color="#0f172a",
        style="italic",
        linespacing=1.45,
        zorder=4,
    )

    # Ghi chú thực thể nhận diện
    ax.text(
        1.875,
        1.22,
        "Thông tin ẩn trong câu:\n• Thực thể: Nie Haisheng\n• Ngày sinh: 1964-10-13\n• Nghề nghiệp: Fighter pilot",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#334155",
        linespacing=1.38,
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
        "(Nie Haisheng | birthDate | 1964-10-13) |\n(Nie Haisheng | occupation | Fighter pilot)"
    )
    ax.text(
        7.42,
        3.35,
        triples_text,
        ha="left",
        va="center",
        fontsize=9.2,
        family="monospace",
        color="#0f172a",
        linespacing=1.55,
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

    # Các node trong mini KG (2 nhánh đơn giản, rõ ràng)
    # Node trung tâm: Nie Haisheng (trái)
    _box(ax, 7.48, 1.18, 1.85, 0.54, fc="#dbeafe", ec="#2563eb", lw=1.6, radius=0.14, zorder=4)
    ax.text(
        8.405,
        1.45,
        "Nie Haisheng",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#1e3a8a",
        zorder=5,
    )

    # Node 2: 1964-10-13 (trên phải)
    _box(ax, 10.95, 1.66, 1.85, 0.48, fc="#fef3c7", ec="#d97706", lw=1.5, radius=0.14, zorder=4)
    ax.text(
        11.875,
        1.90,
        "1964-10-13",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#92400e",
        zorder=5,
    )

    # Node 3: Fighter pilot (dưới phải)
    _box(ax, 10.95, 0.76, 1.85, 0.48, fc="#ede9fe", ec="#7c3aed", lw=1.5, radius=0.14, zorder=4)
    ax.text(
        11.875,
        1.00,
        "Fighter pilot",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color="#4c1d95",
        zorder=5,
    )

    # Cạnh & nhãn quan hệ
    _arrow(ax, (9.38, 1.56), (10.90, 1.88), color="#b45309", lw=1.8)
    ax.text(
        10.12,
        1.88,
        "birthDate",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#b45309",
        bbox=dict(boxstyle="round,pad=0.18", fc="#fffbeb", ec="none"),
        zorder=6,
    )

    _arrow(ax, (9.38, 1.32), (10.90, 1.02), color="#6d28d9", lw=1.8)
    ax.text(
        10.12,
        1.00,
        "occupation",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#6d28d9",
        bbox=dict(boxstyle="round,pad=0.18", fc="#f5f3ff", ec="none"),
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
