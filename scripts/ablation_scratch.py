"""
Ablation Study cho các thành phần kiến trúc Transformer From-Scratch (Pre-LN & Weight Tying).
Owner: Hoàng Lâm Tùng (24021661)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.scratch.transformer import Seq2SeqTransformer  # noqa: E402

VARIANTS: list[dict[str, Any]] = [
    {
        "name": "baseline_postln_untied",
        "label": "Post-LN + Untied (Baseline)",
        "pre_ln": False,
        "weight_tying": False,
    },
    {"name": "preln_untied", "label": "Pre-LN + Untied", "pre_ln": True, "weight_tying": False},
    {
        "name": "postln_tied",
        "label": "Post-LN + Weight Tying",
        "pre_ln": False,
        "weight_tying": True,
    },
    {"name": "preln_tied", "label": "Pre-LN + Weight Tying", "pre_ln": True, "weight_tying": True},
]


def count_module_params(module: nn.Module) -> int:
    """Đếm số tham số độc nhất (loại trùng khi weight sharing) của một module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def measure_production_params(
    vocab_size: int = 15562,
    d_model: int = 512,
    n_heads: int = 8,
    num_layers: int = 6,
    d_ff: int = 2048,
) -> list[dict[str, Any]]:
    """Thống kê số lượng tham số theo cấu hình chuẩn WebNLG+ (6 Enc / 6 Dec, d_model=512)."""
    rows: list[dict[str, Any]] = []
    baseline_total: int | None = None

    for variant in VARIANTS:
        model = Seq2SeqTransformer(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            d_ff=d_ff,
            dropout=0.1,
            pre_ln=variant["pre_ln"],
            weight_tying=variant["weight_tying"],
            max_len=256,
            pad_idx=0,
        )
        total = model.count_parameters()
        backbone = count_module_params(model.encoder) + count_module_params(model.decoder)
        emb_and_proj = total - backbone

        if baseline_total is None:
            baseline_total = total
        reduction_pct = (baseline_total - total) / baseline_total * 100.0

        rows.append(
            {
                "name": variant["name"],
                "label": variant["label"],
                "pre_ln": variant["pre_ln"],
                "weight_tying": variant["weight_tying"],
                "total_params": total,
                "backbone_params": backbone,
                "embedding_and_proj_params": emb_and_proj,
                "param_reduction_pct": round(reduction_pct, 2),
            }
        )

    return rows


def run_gradient_and_convergence_probe(
    steps: int = 25,
    seed: int = 42,
    vocab_size: int = 64,
    num_layers: int = 6,
) -> list[dict[str, Any]]:
    """
    Đo gradient flow qua 6 Encoder / 6 Decoder layers và độ giảm loss khi tối ưu
    bằng AdamW + Label Smoothing (0.1) trên bài toán seq2seq tổng hợp cố định.
    """
    torch.manual_seed(seed)
    src = torch.randint(1, vocab_size, (8, 12))
    # Bài toán ánh xạ tất định: đảo thứ tự chuỗi nguồn làm chuỗi đích
    tgt = torch.cat([torch.full((8, 1), 1, dtype=torch.long), torch.flip(src, dims=[1])], dim=1)
    dec_in, labels = tgt[:, :-1], tgt[:, 1:]

    results: list[dict[str, Any]] = []
    for variant in VARIANTS:
        torch.manual_seed(seed)
        model = Seq2SeqTransformer(
            vocab_size=vocab_size,
            d_model=64,
            n_heads=4,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            d_ff=128,
            dropout=0.0,
            pre_ln=variant["pre_ln"],
            weight_tying=variant["weight_tying"],
            max_len=64,
            pad_idx=0,
        )
        optimizer = AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.98), eps=1e-9)
        criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)

        losses: list[float] = []
        grad_norms: list[float] = []
        first_layer_grad_step1 = 0.0
        last_layer_grad_step1 = 0.0

        model.train()
        for step_idx in range(steps):
            optimizer.zero_grad()
            logits = model(src, dec_in)
            loss = criterion(logits.reshape(-1, vocab_size), labels.reshape(-1))
            loss.backward()

            total_norm = float(
                sum(
                    p.grad.detach().pow(2).sum().item()
                    for p in model.parameters()
                    if p.grad is not None
                )
                ** 0.5
            )
            grad_norms.append(total_norm)

            if step_idx == 0:
                g_first = model.encoder.layers[0].self_attn.w_q.weight.grad
                g_last = model.encoder.layers[-1].self_attn.w_q.weight.grad
                first_layer_grad_step1 = (
                    float(g_first.norm().item()) if g_first is not None else 0.0
                )
                last_layer_grad_step1 = float(g_last.norm().item()) if g_last is not None else 0.0

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        grad_ratio = (
            first_layer_grad_step1 / last_layer_grad_step1 if last_layer_grad_step1 > 0 else 0.0
        )
        mean_gn = sum(grad_norms) / len(grad_norms)
        std_gn = (sum((g - mean_gn) ** 2 for g in grad_norms) / len(grad_norms)) ** 0.5
        loss_drop_pct = (losses[0] - losses[-1]) / losses[0] * 100.0 if losses[0] > 0 else 0.0

        results.append(
            {
                "name": variant["name"],
                "label": variant["label"],
                "step1_enc_first_grad_norm": round(first_layer_grad_step1, 4),
                "step1_enc_last_grad_norm": round(last_layer_grad_step1, 4),
                "first_to_last_grad_ratio": round(grad_ratio, 4),
                "mean_total_grad_norm": round(mean_gn, 4),
                "std_total_grad_norm": round(std_gn, 4),
                "initial_loss": round(losses[0], 4),
                "final_loss": round(losses[-1], 4),
                "loss_reduction_pct": round(loss_drop_pct, 2),
            }
        )

    return results


def run_ablation(
    comparison_path: Path = Path("outputs/checkpoints/scratch_comparison.json"),
    output_path: Path = Path("outputs/checkpoints/scratch_ablation.json"),
    vocab_size: int = 15562,
    probe_steps: int = 25,
) -> dict[str, Any]:
    """Chạy đầy đủ thống kê tham số, probe hội tụ 6-layer và ghép kết quả Kaggle."""
    param_rows = measure_production_params(vocab_size=vocab_size)
    probe_rows = run_gradient_and_convergence_probe(steps=probe_steps)

    combined_variants = []
    for p_row, g_row in zip(param_rows, probe_rows, strict=True):
        combined_variants.append({**p_row, **{k: v for k, v in g_row.items() if k not in p_row}})

    kaggle_summary: dict[str, Any] = {}
    if comparison_path.exists():
        comp = json.loads(comparison_path.read_text(encoding="utf-8"))
        kaggle_summary = {
            "baseline_best_val_loss": comp["baseline"]["best_val_loss"],
            "improved_best_val_loss": comp["improved"]["best_val_loss"],
            "val_loss_diff": comp["delta"]["best_val_loss_diff"],
            "val_loss_rel_pct": comp["delta"]["best_val_loss_rel_pct"],
            "baseline_params": comp["baseline"]["architecture"]["num_parameters"],
            "improved_params": comp["improved"]["architecture"]["num_parameters"],
        }

    report = {
        "config": {
            "vocab_size": vocab_size,
            "d_model": 512,
            "n_heads": 8,
            "num_encoder_layers": 6,
            "num_decoder_layers": 6,
            "d_ff": 2048,
            "probe_steps": probe_steps,
            "probe_layers": 6,
        },
        "variants": combined_variants,
        "kaggle_20epoch_reference": kaggle_summary,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Transformer Scratch ablation study.")
    parser.add_argument(
        "--comparison",
        type=Path,
        default=Path("outputs/checkpoints/scratch_comparison.json"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/checkpoints/scratch_ablation.json"),
    )
    parser.add_argument("--vocab_size", type=int, default=15562)
    parser.add_argument("--steps", type=int, default=25)
    args = parser.parse_args()

    report = run_ablation(
        comparison_path=args.comparison,
        output_path=args.out,
        vocab_size=args.vocab_size,
        probe_steps=args.steps,
    )
    print(f"[OK] Saved ablation report to {args.out}")
    for row in report["variants"]:
        print(
            f"- {row['label']:<28} | Params: {row['total_params']:>10,} ({row['param_reduction_pct']:>6.2f}%) "
            f"| Grad Ratio (L1/L6): {row['first_to_last_grad_ratio']:.3f} "
            f"| Loss Drop: {row['loss_reduction_pct']:>5.2f}%"
        )


if __name__ == "__main__":
    main()
