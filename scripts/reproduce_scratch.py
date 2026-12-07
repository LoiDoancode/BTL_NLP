"""
End-to-end reproducibility script for the From-Scratch Transformer pipeline.
Freezes seed, verifies data/tokenizer artifacts, runs Baseline & Improved training,
compares runs, and generates the loss curve figure.
Owner: Doãn Duy Lợi (24021549)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(cmd: list[str], dry_run: bool = False) -> None:
    """Execute a subprocess step with logging."""
    print(f"[reproduce] {' '.join(cmd)}")
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce From-Scratch Transformer results.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument(
        "--skip-train", action="store_true", help="Skip training and only compare/plot."
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args()

    py = sys.executable

    # 1. Data preparation (skip if already prepared)
    if not Path("data/processed/train.json").exists():
        run_step([py, "data/prepare_webnlg.py"], dry_run=args.dry_run)

    # 2. Custom BPE tokenizer (skip if already trained)
    if not Path("tokenizer/artifacts/tokenizer.json").exists():
        run_step([py, "tokenizer/train_bpe.py"], dry_run=args.dry_run)

    baseline_dir = "outputs/checkpoints/scratch_baseline"
    improved_dir = "outputs/checkpoints/scratch_improved"

    # 3. Train Baseline & Improved Transformer From-Scratch
    if not args.skip_train:
        common_args = [
            "--epochs",
            str(args.epochs),
            "--d_model",
            str(args.d_model),
            "--n_heads",
            str(args.n_heads),
            "--num_layers",
            str(args.num_layers),
            "--max_steps",
            str(args.max_steps),
        ]
        run_step(
            [
                py,
                "train_scratch.py",
                *common_args,
                "--no_pre_ln",
                "--no_weight_tying",
                "--no_curriculum",
                "--run_name",
                "baseline",
                "--checkpoint_dir",
                baseline_dir,
            ],
            dry_run=args.dry_run,
        )
        run_step(
            [
                py,
                "train_scratch.py",
                *common_args,
                "--curriculum",
                "--run_name",
                "improved_preln_wt_curriculum",
                "--checkpoint_dir",
                improved_dir,
            ],
            dry_run=args.dry_run,
        )

    # 4. Compare Baseline vs Improved logs
    run_step(
        [
            py,
            "scripts/compare_scratch_runs.py",
            "--baseline",
            f"{baseline_dir}/train_log.json",
            "--improved",
            f"{improved_dir}/train_log.json",
            "--output",
            "outputs/checkpoints/scratch_comparison.json",
        ],
        dry_run=args.dry_run,
    )

    # 5. Generate loss curves plot
    run_step([py, "scripts/plot_scratch_loss.py"], dry_run=args.dry_run)


if __name__ == "__main__":
    main()
