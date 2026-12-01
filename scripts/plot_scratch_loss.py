"""
Plot Training and Validation Loss curves for Transformer From-Scratch:
Baseline vs. Improved (Pre-LN + Weight Tying + Curriculum Learning).
Owner: Doãn Duy Lợi (24021549)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot_loss_curves(comparison_path: Path, out_path: Path) -> None:
    """Load scratch_comparison.json and save a 2-panel loss comparison figure."""
    data = json.loads(comparison_path.read_text(encoding="utf-8"))
    rows = data["epoch_by_epoch"]

    epochs = [r["epoch"] for r in rows]
    base_train = [r["baseline_train_loss"] for r in rows]
    base_val = [r["baseline_val_loss"] for r in rows]
    imp_train = [r["improved_train_loss"] for r in rows]
    imp_val = [r["improved_val_loss"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200, sharey=True)

    # Panel 1: Training Loss
    axes[0].plot(
        epochs, base_train, marker="o", linestyle="--", color="#64748b", label="Baseline (Post-LN)"
    )
    axes[0].plot(
        epochs,
        imp_train,
        marker="s",
        linewidth=2,
        color="#2563eb",
        label="Improved (Pre-LN + WT + Curriculum)",
    )
    axes[0].set_title("Training Loss (WebNLG+ 2020)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(epochs)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=8.5)

    # Panel 2: Validation Loss
    axes[1].plot(
        epochs,
        base_val,
        marker="o",
        linestyle="--",
        color="#64748b",
        label=f"Baseline (best={data['baseline']['best_val_loss']:.4f})",
    )
    axes[1].plot(
        epochs,
        imp_val,
        marker="s",
        linewidth=2,
        color="#16a34a",
        label=f"Improved (best={data['improved']['best_val_loss']:.4f})",
    )
    axes[1].set_title("Validation Loss (WebNLG+ 2020)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_xticks(epochs)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=8.5)

    delta_pct = data["delta"]["best_val_loss_rel_pct"]
    fig.suptitle(
        f"Transformer From-Scratch: Baseline vs. Improved (Val Loss {delta_pct:.2f}%)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved loss curves to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Transformer From-Scratch loss curves.")
    parser.add_argument(
        "--comparison",
        type=Path,
        default=Path("outputs/checkpoints/scratch_comparison.json"),
        help="Path to scratch_comparison.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/images/scratch_loss_curves.png"),
        help="Output image path",
    )
    args = parser.parse_args()
    plot_loss_curves(args.comparison, args.out)


if __name__ == "__main__":
    main()
