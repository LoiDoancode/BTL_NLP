"""End-to-end reproducible pipeline runner for BTL NLP (WebNLG+ 2020 Text-to-Triples).

Supports running the full workflow or individual stages with fixed random seed:
    1. prepare   : Download & preprocess WebNLG+ 2020 (GEM/web_nlg)
    2. tokenizer : Train leak-free Custom Byte-Level BPE on train split only
    3. scratch   : Train From-Scratch Transformer (Baseline / Improved)
    4. decode    : Autoregressive Beam Search (B=4) on test split (1,779 samples)
    5. eval      : Run unified evaluation, Error Analysis & KG Fusion (.gexf/.json/.png)

Examples:
    python scripts/run_pipeline.py --dry-run
    python scripts/run_pipeline.py --stages prepare tokenizer
    python scripts/run_pipeline.py --stages eval
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STAGE_ORDER = ("prepare", "tokenizer", "scratch", "decode", "eval")


def build_stage_commands(
    config_path: str,
    seed: int,
    dry_run: bool,
) -> dict[str, list[str]]:
    py = sys.executable
    scratch_cmd = [
        py,
        "train_scratch.py",
        "--config",
        config_path,
        "--seed",
        str(seed),
    ]
    if dry_run:
        scratch_cmd.append("--dry_run")

    decode_cmd = [
        py,
        "decode.py",
        "--checkpoint",
        "outputs/checkpoints/scratch_improved/best_model.pt",
        "--split",
        "test",
        "--method",
        "beam",
        "--beam-size",
        "4",
        "--batch-size",
        "8",
        "--output",
        "outputs/predictions/scratch_beam_test.json",
    ]
    if dry_run:
        decode_cmd.extend(["--max-samples", "8"])

    return {
        "prepare": [py, "data/prepare_webnlg.py"],
        "tokenizer": [py, "tokenizer/train_bpe.py", "--vocab_size", "16000"],
        "scratch": scratch_cmd,
        "decode": decode_cmd,
        "eval": [py, "scripts/run_webnlg_analysis.py"],
    }


def run_stage(name: str, cmd: list[str], seed: int, check_only: bool = False) -> None:
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    print(f"\n{'=' * 72}")
    print(f"[STAGE: {name.upper()}] {' '.join(cmd)}")
    print(f"{'=' * 72}")
    if check_only:
        print("[CHECK-ONLY] Skipped execution.")
        return
    subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end reproducible pipeline runner for BTL NLP (WebNLG+ 2020)."
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=[*STAGE_ORDER, "all"],
        default=["all"],
        help="Pipeline stages to execute in order (default: all).",
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global reproducibility seed (default: 42).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run lightweight smoke-test variants for training/decoding stages.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Print resolved stage commands without executing them.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = list(STAGE_ORDER) if "all" in args.stages else args.stages
    commands = build_stage_commands(args.config, args.seed, args.dry_run)

    print(f"Project Root : {PROJECT_ROOT}")
    print(f"Global Seed  : {args.seed}")
    print(f"Stages       : {', '.join(selected)}")

    for stage in selected:
        run_stage(stage, commands[stage], seed=args.seed, check_only=args.check_only)

    print("\n[OK] End-to-end pipeline completed successfully.")


if __name__ == "__main__":
    main()
