"""
Vẽ đồ thị Training & Validation Loss cho các lần chạy QLoRA SFT (< 6B LLMs).
Owner: Nguyễn Chí Phong (24020268)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

RUN_STYLES = [
    ("Qwen__Qwen3-4B-Instruct-2507_cot", "Qwen3-4B (CoT, r=64)", "#16a34a", "-", "s", 2.0),
    ("Qwen__Qwen3-4B-Instruct-2507_std", "Qwen3-4B (Std, r=64)", "#2563eb", "-", "o", 1.8),
    ("Qwen__Qwen3-4B-Instruct-2507_r16", "Qwen3-4B (Std, r=16)", "#64748b", "--", "^", 1.6),
    (
        "nvidia__Llama-3.1-Nemotron-Nano-4B-v1.1_std",
        "Nemotron-4B (Std, r=64)",
        "#d97706",
        "-.",
        "D",
        1.8,
    ),
]


def plot_llm_loss_curves(checkpoints_dir: Path, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)

    for run_tag, label, color, linestyle, marker, lw in RUN_STYLES:
        hist_path = checkpoints_dir / run_tag / "training_history.json"
        sum_path = checkpoints_dir / run_tag / "training_summary.json"
        if not hist_path.exists():
            continue

        history = json.loads(hist_path.read_text(encoding="utf-8"))
        summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else {}

        train_steps = [h["step"] for h in history if "loss" in h]
        train_losses = [h["loss"] for h in history if "loss" in h]
        eval_steps = [h["step"] for h in history if "eval_loss" in h]
        eval_losses = [h["eval_loss"] for h in history if "eval_loss" in h]

        axes[0].plot(
            train_steps,
            train_losses,
            linestyle=linestyle,
            color=color,
            linewidth=lw,
            alpha=0.9,
            label=label,
        )
        best_val = summary.get("best_eval_loss", min(eval_losses) if eval_losses else 0.0)
        axes[1].plot(
            eval_steps,
            eval_losses,
            linestyle=linestyle,
            marker=marker,
            markersize=5,
            color=color,
            linewidth=lw,
            label=f"{label} (best={best_val:.4f})",
        )

    axes[0].set_title("Training Loss (Target-Only Masked CE)")
    axes[0].set_xlabel("Optimization Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_ylim(bottom=0.0)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=8.2)

    axes[1].set_title("Validation Loss (WebNLG+ 2020)")
    axes[1].set_xlabel("Optimization Step")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].set_ylim(bottom=0.0)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=8.2)

    fig.suptitle(
        "Pretrained LLMs (< 6B) QLoRA SFT: Training & Validation Loss Curves",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved LLM loss curves to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot < 6B LLM QLoRA SFT loss curves.")
    parser.add_argument("--checkpoints", type=Path, default=Path("outputs/checkpoints/llm_under6b"))
    parser.add_argument("--out", type=Path, default=Path("docs/images/llm_loss_curves.png"))
    args = parser.parse_args()
    plot_llm_loss_curves(args.checkpoints, args.out)


if __name__ == "__main__":
    main()
