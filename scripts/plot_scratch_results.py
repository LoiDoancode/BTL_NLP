"""
Vẽ biểu đồ so sánh kết quả thực tế (End-Task Results & System Efficiency)
cho nhánh Transformer From-Scratch (Slide 6).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def build_scratch_results_chart(output_path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.6, 5.2), dpi=300, gridspec_kw={"height_ratios": [1.0, 1.25]}
    )
    fig.patch.set_facecolor("#ffffff")

    # ==========================================================
    # PANEL 1: Hiệu năng Kiến trúc & Huấn luyện (Baseline vs Improved)
    # ==========================================================
    metrics_eff = ["Số tham số\n(triệu)", "Thời gian train\n(phút · 20 ep)"]
    baseline_eff = [65.82, 100.0]
    improved_eff = [51.36, 57.2]
    deltas_eff = ["-21.96%", "-42.7%"]

    y_pos = np.arange(len(metrics_eff))
    h = 0.34

    bars_b = ax1.barh(
        y_pos + h / 2,
        baseline_eff,
        height=h,
        label="Baseline (Post-LN, Untied, No CL)",
        color="#94a3b8",
        edgecolor="#64748b",
        linewidth=0.8,
    )
    bars_i = ax1.barh(
        y_pos - h / 2,
        improved_eff,
        height=h,
        label="Improved (Pre-LN, WT, Curriculum)",
        color="#1d4ed8",
        edgecolor="#1e3a8a",
        linewidth=0.8,
    )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(metrics_eff, fontsize=8.8, fontweight="bold", color="#0f172a")
    ax1.set_xlim(0, 122)
    ax1.set_title(
        "A. Tối ưu Mô hình & Chi phí Huấn luyện (Baseline vs. Improved)",
        fontsize=9.6,
        fontweight="bold",
        color="#0f172a",
        loc="left",
        pad=24,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(axis="x", labelsize=8.0, colors="#475569")

    for bar in bars_b:
        w = bar.get_width()
        ax1.text(
            w + 1.8,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#475569",
            fontweight="bold",
        )
    for bar, delta in zip(bars_i, deltas_eff, strict=True):
        w = bar.get_width()
        ax1.text(
            w + 1.8,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}  ({delta})",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#1d4ed8",
            fontweight="bold",
        )
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        fontsize=7.4,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
    )

    # ==========================================================
    # PANEL 2: Kết quả đầu ra trên WebNLG+ 2020 Test (Greedy vs Beam B=4)
    # ==========================================================
    metrics_task = [
        "Micro F1\n(Toàn tập)",
        "Seen F1\n(16 domain)",
        "Exact-Set\n(Toàn tập)",
        "Seen\nExact-Set",
    ]
    greedy_vals = [29.74, 50.80, 10.96, 19.98]
    beam_vals = [30.92, 52.39, 12.37, 22.57]
    deltas_task = ["+1.18", "+1.59", "+1.41", "+2.59"]

    x = np.arange(len(metrics_task))
    w_bar = 0.35

    b1 = ax2.bar(
        x - w_bar / 2,
        greedy_vals,
        width=w_bar,
        label="Greedy Search (B=1)",
        color="#cbd5e1",
        edgecolor="#64748b",
        linewidth=0.8,
    )
    b2 = ax2.bar(
        x + w_bar / 2,
        beam_vals,
        width=w_bar,
        label="Beam Search (B=4)",
        color="#059669",
        edgecolor="#065f46",
        linewidth=0.8,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_task, fontsize=8.4, fontweight="bold", color="#0f172a")
    ax2.set_ylim(0, 64)
    ax2.set_ylabel("Điểm (%)", fontsize=8.5, fontweight="bold", color="#334155")
    ax2.set_title(
        "B. Kết quả Trích xuất Bộ ba trên WebNLG+ 2020 Test (N = 1,779)",
        fontsize=9.6,
        fontweight="bold",
        color="#0f172a",
        loc="left",
        pad=6,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", labelsize=8.0, colors="#475569")

    for bar in b1:
        val = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.0,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#475569",
            fontweight="bold",
        )
    for bar, delta in zip(b2, deltas_task, strict=True):
        val = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.0,
            f"{val:.2f}%\n({delta})",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#047857",
            fontweight="bold",
        )

    ax2.legend(
        loc="upper right", fontsize=7.8, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.9)
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved results chart to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Scratch end-task results comparison")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/images/scratch_results_comparison.png"),
        help="Output PNG path",
    )
    args = parser.parse_args()
    build_scratch_results_chart(args.output)


if __name__ == "__main__":
    main()
