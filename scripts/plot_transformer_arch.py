"""
Vẽ sơ đồ khối kiến trúc Transformer Pre-LN + Weight Tying chuẩn báo cáo IEEE & Slide.
Owner: Hoàng Lâm Tùng (24021661)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = "#f8fafc",
    ec: str = "#334155",
    tc: str = "#0f172a",
    fontsize: float = 8.5,
    bold: bool = False,
    lw: float = 1.3,
    linestyle: str = "-",
) -> tuple[float, float]:
    """Vẽ hộp bo góc và trả về tọa độ tâm (cx, cy)."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.08,rounding_size=0.14",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=linestyle,
        zorder=3,
    )
    ax.add_patch(box)
    cx, cy = x + w / 2.0, y + h / 2.0
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        color=tc,
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        zorder=4,
    )
    return cx, cy


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.3,
    linestyle: str = "-",
    rad: float = 0.0,
) -> None:
    """Vẽ mũi tên kết nối giữa hai điểm."""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=5,head_width=3",
        color=color,
        linewidth=lw,
        linestyle=linestyle,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(arrow)


def _draw_add_circle(ax: plt.Axes, cx: float, cy: float, r: float = 0.24) -> None:
    """Vẽ nút cộng Residual (+) giữa các sub-layer."""
    circle = plt.Circle((cx, cy), r, facecolor="#ffffff", edgecolor="#0f172a", lw=1.3, zorder=4)
    ax.add_patch(circle)
    ax.text(cx, cy, "+", ha="center", va="center", fontsize=11, fontweight="bold", zorder=5)


def plot_transformer_preln_architecture(
    out_png: Path = Path("docs/images/transformer_preln_architecture.png"),
    out_svg: Path | None = Path("docs/images/transformer_preln_architecture.svg"),
) -> None:
    """Tạo sơ đồ khối Encoder-Decoder Pre-LN Transformer kèm Weight Tying."""
    fig, ax = plt.subplots(figsize=(13.0, 9.2), dpi=300)
    ax.set_xlim(0, 16.2)
    ax.set_ylim(0, 12.4)
    ax.axis("off")

    # Tiêu đề chính
    ax.text(
        8.0,
        11.98,
        "From-Scratch Pre-LN Encoder–Decoder Transformer with Weight Tying",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        8.0,
        11.55,
        "WebNLG+ 2020 Text-to-Triples | d_model=512, h=8 (d_k=64), d_ff=2048, N=6 Enc / 6 Dec | 52.11M Params (−23.43% vs Untied)",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#475569",
    )

    # ==========================================================================
    # PHÍA TRÁI: ENCODER (N = 6)
    # ==========================================================================
    enc_bg = FancyBboxPatch(
        (0.9, 3.0),
        5.5,
        6.45,
        boxstyle="round,pad=0.12,rounding_size=0.22",
        facecolor="#eff6ff",
        edgecolor="#2563eb",
        linewidth=1.5,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(enc_bg)
    ax.text(
        1.15,
        9.22,
        "Encoder Block (×6) — Pre-LN",
        ha="left",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1d4ed8",
    )

    # Input & Embedding (Encoder)
    ax.text(
        3.65,
        0.45,
        'Source Text Passage (English)\n"Aarhus Airport serves Aarhus, Denmark."',
        ha="center",
        va="center",
        fontsize=8.2,
        color="#334155",
    )
    _draw_box(
        ax,
        1.9,
        1.05,
        3.5,
        0.65,
        "Src BPE Embedding × √d_model\n(V = 15,562 → 512)",
        fc="#fef3c7",
        ec="#d97706",
        fontsize=8.2,
        bold=True,
    )
    _draw_arrow(ax, (3.65, 0.8), (3.65, 1.05))

    _draw_add_circle(ax, 3.65, 2.2)
    _draw_box(
        ax,
        0.75,
        1.92,
        1.95,
        0.56,
        "Sinusoidal\nPositional Encoding",
        fc="#e0e7ff",
        ec="#4f46e5",
        fontsize=7.6,
    )
    _draw_arrow(ax, (3.65, 1.7), (3.65, 1.96))
    _draw_arrow(ax, (2.7, 2.2), (3.41, 2.2))

    # Encoder Sub-layer 1: Pre-LN + Self-Attention
    _draw_box(
        ax, 2.35, 3.35, 2.6, 0.48, "LayerNorm (Pre-LN)", fc="#dcfce7", ec="#15803d", bold=True
    )
    _draw_box(
        ax,
        2.05,
        4.1,
        3.2,
        0.68,
        "Multi-Head Self-Attention\n(8 Heads, Src Padding Mask)",
        fc="#dbeafe",
        ec="#1d4ed8",
        bold=True,
    )
    _draw_box(ax, 2.7, 5.0, 1.9, 0.4, "Dropout (0.1)", fc="#f1f5f9", ec="#64748b", fontsize=8)
    _draw_add_circle(ax, 3.65, 5.75)

    _draw_arrow(ax, (3.65, 2.44), (3.65, 3.35))
    _draw_arrow(ax, (3.65, 3.83), (3.65, 4.1))
    _draw_arrow(ax, (3.65, 4.78), (3.65, 5.0))
    _draw_arrow(ax, (3.65, 5.4), (3.65, 5.51))
    # Residual 1
    ax.plot([3.65, 5.85, 5.85, 3.89], [2.9, 2.9, 5.75, 5.75], color="#334155", lw=1.2, zorder=2)
    _draw_arrow(ax, (4.3, 5.75), (3.89, 5.75))

    # Encoder Sub-layer 2: Pre-LN + FFN
    _draw_box(ax, 2.35, 6.3, 2.6, 0.48, "LayerNorm (Pre-LN)", fc="#dcfce7", ec="#15803d", bold=True)
    _draw_box(
        ax,
        2.05,
        7.05,
        3.2,
        0.66,
        "Position-wise FFN\n(512 → 2048 ReLU → 512)",
        fc="#ede9fe",
        ec="#6d28d9",
        bold=True,
    )
    _draw_box(ax, 2.7, 7.92, 1.9, 0.4, "Dropout (0.1)", fc="#f1f5f9", ec="#64748b", fontsize=8)
    _draw_add_circle(ax, 3.65, 8.6)

    _draw_arrow(ax, (3.65, 5.99), (3.65, 6.3))
    _draw_arrow(ax, (3.65, 6.78), (3.65, 7.05))
    _draw_arrow(ax, (3.65, 7.71), (3.65, 7.92))
    _draw_arrow(ax, (3.65, 8.32), (3.65, 8.36))
    # Residual 2
    ax.plot([3.65, 5.85, 5.85, 3.89], [6.08, 6.08, 8.6, 8.6], color="#334155", lw=1.2, zorder=2)
    _draw_arrow(ax, (4.3, 8.6), (3.89, 8.6))

    # Final Encoder Norm
    _draw_box(
        ax,
        2.15,
        9.82,
        3.0,
        0.5,
        "Final LayerNorm → Memory H_enc",
        fc="#dcfce7",
        ec="#15803d",
        fontsize=8.1,
        bold=True,
    )
    _draw_arrow(ax, (3.65, 8.84), (3.65, 9.82))

    # ==========================================================================
    # PHÍA PHẢI: DECODER (N = 6)
    # ==========================================================================
    dec_bg = FancyBboxPatch(
        (8.6, 2.85),
        6.1,
        6.0,
        boxstyle="round,pad=0.12,rounding_size=0.22",
        facecolor="#fff7ed",
        edgecolor="#ea580c",
        linewidth=1.5,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(dec_bg)
    ax.text(
        8.85,
        8.65,
        "Decoder Block (×6) — Pre-LN",
        ha="left",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#c2410c",
    )

    # Input & Embedding (Decoder)
    ax.text(
        11.65,
        0.45,
        'Shifted Target Triples ([BOS] ...)\n"(Aarhus_Airport | cityServed | Aarhus, Denmark)"',
        ha="center",
        va="center",
        fontsize=8.2,
        color="#334155",
    )
    _draw_box(
        ax,
        9.9,
        1.05,
        3.5,
        0.65,
        "Tgt BPE Embedding × √d_model\n(Tied Weights, V = 15,562 → 512)",
        fc="#fef3c7",
        ec="#d97706",
        fontsize=8.2,
        bold=True,
    )
    _draw_arrow(ax, (11.65, 0.8), (11.65, 1.05))

    _draw_add_circle(ax, 11.65, 2.2)
    _draw_box(
        ax,
        13.15,
        1.92,
        1.95,
        0.56,
        "Sinusoidal\nPositional Encoding",
        fc="#e0e7ff",
        ec="#4f46e5",
        fontsize=7.6,
    )
    _draw_arrow(ax, (11.65, 1.7), (11.65, 1.96))
    _draw_arrow(ax, (13.15, 2.2), (11.89, 2.2))

    # Decoder Sub-layer 1: Pre-LN + Masked Self-Attention
    _draw_box(
        ax,
        10.35,
        3.05,
        2.6,
        0.42,
        "LayerNorm (Pre-LN)",
        fc="#dcfce7",
        ec="#15803d",
        bold=True,
        fontsize=8.2,
    )
    _draw_box(
        ax,
        9.95,
        3.68,
        3.4,
        0.6,
        "Masked Multi-Head Self-Attention\n(Causal + Tgt Padding Mask)",
        fc="#dbeafe",
        ec="#1d4ed8",
        bold=True,
        fontsize=8.1,
    )
    _draw_add_circle(ax, 11.65, 4.6)

    _draw_arrow(ax, (11.65, 2.44), (11.65, 3.05))
    _draw_arrow(ax, (11.65, 3.47), (11.65, 3.68))
    _draw_arrow(ax, (11.65, 4.28), (11.65, 4.36))
    ax.plot([11.65, 14.2, 14.2, 11.89], [2.75, 2.75, 4.6, 4.6], color="#334155", lw=1.2, zorder=2)
    _draw_arrow(ax, (12.3, 4.6), (11.89, 4.6))

    # Decoder Sub-layer 2: Pre-LN + Cross-Attention
    _draw_box(
        ax,
        10.35,
        5.0,
        2.6,
        0.42,
        "LayerNorm (Pre-LN)",
        fc="#dcfce7",
        ec="#15803d",
        bold=True,
        fontsize=8.2,
    )
    _draw_box(
        ax,
        9.95,
        5.63,
        3.4,
        0.6,
        "Multi-Head Cross-Attention\n(Q: Decoder | K,V: H_enc + Src Mask)",
        fc="#bae6fd",
        ec="#0369a1",
        bold=True,
        fontsize=8.1,
    )
    _draw_add_circle(ax, 11.65, 6.53)

    _draw_arrow(ax, (11.65, 4.84), (11.65, 5.0))
    _draw_arrow(ax, (11.65, 5.42), (11.65, 5.63))
    _draw_arrow(ax, (11.65, 6.23), (11.65, 6.29))
    ax.plot([11.65, 14.2, 14.2, 11.89], [4.88, 4.88, 6.53, 6.53], color="#334155", lw=1.2, zorder=2)
    _draw_arrow(ax, (12.3, 6.53), (11.89, 6.53))

    # Kết nối Encoder Memory H_enc sang Cross-Attention (K, V)
    ax.plot([5.15, 7.65, 7.65, 9.95], [10.07, 10.07, 5.93, 5.93], color="#1d4ed8", lw=1.7, zorder=2)
    _draw_arrow(ax, (9.4, 5.93), (9.95, 5.93), color="#1d4ed8", lw=1.7)
    ax.text(
        7.65,
        7.9,
        "Encoder Memory\nH_enc (K, V)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#1d4ed8",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#eff6ff", "ec": "#93c5fd"},
    )

    # Decoder Sub-layer 3: Pre-LN + FFN
    _draw_box(
        ax,
        10.35,
        6.9,
        2.6,
        0.42,
        "LayerNorm (Pre-LN)",
        fc="#dcfce7",
        ec="#15803d",
        bold=True,
        fontsize=8.2,
    )
    _draw_box(
        ax,
        10.05,
        7.48,
        3.2,
        0.54,
        "Position-wise FFN (512 → 2048 → 512)",
        fc="#ede9fe",
        ec="#6d28d9",
        bold=True,
        fontsize=8.0,
    )
    _draw_add_circle(ax, 11.65, 8.28)

    _draw_arrow(ax, (11.65, 6.77), (11.65, 6.9))
    _draw_arrow(ax, (11.65, 7.32), (11.65, 7.48))
    _draw_arrow(ax, (11.65, 8.02), (11.65, 8.04))
    ax.plot([11.65, 14.2, 14.2, 11.89], [6.8, 6.8, 8.28, 8.28], color="#334155", lw=1.2, zorder=2)
    _draw_arrow(ax, (12.3, 8.28), (11.89, 8.28))

    # Output head
    _draw_box(
        ax,
        10.3,
        9.15,
        2.7,
        0.44,
        "Final LayerNorm",
        fc="#dcfce7",
        ec="#15803d",
        bold=True,
        fontsize=8.2,
    )
    _draw_box(
        ax,
        9.85,
        9.8,
        3.6,
        0.54,
        "Linear Projection (512 → 15,562)\n(Weight-Tied, No Bias)",
        fc="#fef3c7",
        ec="#d97706",
        bold=True,
        fontsize=8.1,
    )
    _draw_box(
        ax,
        9.75,
        10.55,
        3.8,
        0.44,
        "Softmax → Output Triples (Greedy / Beam B=4)",
        fc="#fce7f3",
        ec="#be185d",
        bold=True,
        fontsize=8.0,
    )
    _draw_arrow(ax, (11.65, 8.52), (11.65, 9.15))
    _draw_arrow(ax, (11.65, 9.59), (11.65, 9.8))
    _draw_arrow(ax, (11.65, 10.34), (11.65, 10.55))

    # ==========================================================================
    # WEIGHT TYING CONNECTIONS (Src Emb == Tgt Emb == Output Linear)
    # ==========================================================================
    _draw_arrow(
        ax,
        (5.4, 1.38),
        (9.9, 1.38),
        color="#b45309",
        lw=1.7,
        linestyle="--",
    )
    ax.text(
        7.65,
        1.92,
        "Weight Tying\n(Shared 15,562 × 512 Matrix)",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#92400e",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#fefce8", "ec": "#f59e0b"},
    )
    # Đường nối dọc từ Tgt Emb lên Output Projection
    ax.plot(
        [13.4, 15.5, 15.5, 13.45],
        [1.38, 1.38, 10.07, 10.07],
        color="#b45309",
        lw=1.6,
        ls="--",
        zorder=2,
    )
    _draw_arrow(ax, (14.2, 10.07), (13.45, 10.07), color="#b45309", lw=1.6, linestyle="--")
    ax.text(
        15.5,
        5.5,
        "Weight Tying\n(−15.95M Params)",
        ha="center",
        va="center",
        rotation=90,
        fontsize=7.9,
        fontweight="bold",
        color="#92400e",
        bbox={"boxstyle": "round,pad=0.2", "fc": "#fefce8", "ec": "#f59e0b"},
    )

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    if out_svg is not None:
        fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved Transformer architecture diagram to {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Pre-LN Transformer architecture diagram.")
    parser.add_argument(
        "--out-png",
        type=Path,
        default=Path("docs/images/transformer_preln_architecture.png"),
    )
    parser.add_argument(
        "--out-svg",
        type=Path,
        default=Path("docs/images/transformer_preln_architecture.svg"),
    )
    args = parser.parse_args()
    plot_transformer_preln_architecture(args.out_png, args.out_svg)


if __name__ == "__main__":
    main()
