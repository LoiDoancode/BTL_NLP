"""
Xuất file predictions tập test chuẩn hóa (đồng bộ schema với scratch_beam_test.json),
kiểm tra chéo bằng eval/* chính thức và tổng hợp bảng chi phí phần cứng + siêu tham số (Tuần 3).
Owner: Nguyễn Chí Phong (24020268)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.hallucination_filter import filter_hallucinated_triples
from eval.metrics import evaluate_dataset
from eval.parser import deduplicate_triples, parse_triplet

EXPORT_SPECS = [
    ("Qwen__Qwen3-4B-Instruct-2507_cot", "qwen3_4b_cot_test.json"),
    ("Qwen__Qwen3-4B-Instruct-2507_std", "qwen3_4b_std_test.json"),
    ("nvidia__Llama-3.1-Nemotron-Nano-4B-v1.1_std", "nemotron_4b_std_test.json"),
]

ALL_EVAL_RUNS = [
    "Qwen__Qwen3-4B-Instruct-2507_few_shot",
    "nvidia__Llama-3.1-Nemotron-Nano-4B-v1.1_few_shot",
    "nvidia__Llama-3.1-Nemotron-Nano-4B-v1.1_std",
    "Qwen__Qwen3-4B-Instruct-2507_r16",
    "Qwen__Qwen3-4B-Instruct-2507_std",
    "Qwen__Qwen3-4B-Instruct-2507_cot",
]


def _load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _format_triples_line(triples: list[list[str]] | list[tuple[str, str, str]]) -> str:
    return " | ".join(f"({s} | {p} | {o})" for s, p, o in triples)


def export_prediction_file(
    run_tag: str,
    out_filename: str,
    predictions_dir: Path,
    checkpoints_dir: Path,
) -> Path:
    jsonl_path = predictions_dir / f"{run_tag}_predictions.jsonl"
    metrics_path = predictions_dir / f"{run_tag}_metrics.json"
    summary_path = checkpoints_dir / run_tag / "training_summary.json"

    rows = _load_jsonl(jsonl_path)
    metrics = _load_json(metrics_path)
    summary = _load_json(summary_path) if summary_path.exists() else {}

    exported_rows: list[dict[str, Any]] = []
    for r in rows:
        gold_triples = [list(t) for t in r["reference_triples"]]
        pred_triples = [list(t) for t in r["predicted_triples"]]
        exported_rows.append(
            {
                "id": r["id"],
                "category": r.get("category", "Unknown"),
                "num_triples": len(gold_triples),
                "text": r["text"],
                "gold_text": _format_triples_line(gold_triples),
                "gold_triples": gold_triples,
                "pred_text": _format_triples_line(pred_triples),
                "pred_triples": pred_triples,
            }
        )

    payload = {
        "method": "greedy",
        "model_id": metrics["model_id"],
        "run_tag": run_tag,
        "use_cot": bool(metrics.get("use_cot", False)),
        "lora_r": summary.get("lora_r"),
        "lora_alpha": summary.get("lora_alpha"),
        "adapter_dir": metrics.get("adapter_dir"),
        "split": "test",
        "num_samples": len(exported_rows),
        "elapsed_sec": metrics["inference_time_seconds"],
        "ms_per_sample": metrics["ms_per_sample"],
        "peak_vram_gb": metrics["peak_vram_gb"],
        "predictions": exported_rows,
    }

    out_path = predictions_dir / out_filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def evaluate_with_official_eval(run_tag: str, predictions_dir: Path) -> dict[str, Any]:
    rows = _load_jsonl(predictions_dir / f"{run_tag}_predictions.jsonl")
    preds: list[list[tuple[str, str, str]]] = []
    filtered_preds: list[list[tuple[str, str, str]]] = []
    refs: list[list[tuple[str, str, str]]] = []
    unparseable_flags: list[bool] = []
    rejected_count = 0
    total_raw_triples = 0

    for r in rows:
        pred_line = _format_triples_line(r["predicted_triples"])
        parsed = deduplicate_triples(parse_triplet(pred_line))
        unparseable_flags.append(len(parsed) == 0)
        preds.append(parsed)

        filtered = filter_hallucinated_triples(parsed, r["text"])
        filtered_preds.append(filtered["valid"])
        rejected_count += len(filtered["rejected"])
        total_raw_triples += len(parsed)

        refs.append([tuple(t) for t in r["reference_triples"]])

    raw_eval = evaluate_dataset(preds, refs, unparseable_flags=unparseable_flags)
    flt_eval = evaluate_dataset(filtered_preds, refs)
    return {
        "run_tag": run_tag,
        "raw": {
            "micro_precision": round(raw_eval["micro"]["precision"], 4),
            "micro_recall": round(raw_eval["micro"]["recall"], 4),
            "micro_f1": round(raw_eval["micro"]["f1"], 4),
            "macro_f1": round(raw_eval["macro"]["f1"], 4),
            "exact_set_accuracy": round(raw_eval["exact_set_accuracy"], 4),
            "unparseable_rate": round(raw_eval["unparseable_rate"], 4),
        },
        "after_hallucination_filter": {
            "micro_precision": round(flt_eval["micro"]["precision"], 4),
            "micro_recall": round(flt_eval["micro"]["recall"], 4),
            "micro_f1": round(flt_eval["micro"]["f1"], 4),
            "exact_set_accuracy": round(flt_eval["exact_set_accuracy"], 4),
            "rejected_triples": rejected_count,
            "rejected_rate": round(rejected_count / max(total_raw_triples, 1), 4),
        },
    }


def build_week3_report(
    predictions_dir: Path, checkpoints_dir: Path, out_path: Path
) -> dict[str, Any]:
    survey_list = _load_json(predictions_dir / "model_survey.json")
    survey_by_model = {item["model_id"]: item for item in survey_list}

    exported_files: dict[str, str] = {}
    for run_tag, filename in EXPORT_SPECS:
        exported = export_prediction_file(run_tag, filename, predictions_dir, checkpoints_dir)
        exported_files[run_tag] = str(exported)

    hardware_table: list[dict[str, Any]] = []
    for run_tag in [
        "Qwen__Qwen3-4B-Instruct-2507_cot",
        "Qwen__Qwen3-4B-Instruct-2507_std",
        "Qwen__Qwen3-4B-Instruct-2507_r16",
        "nvidia__Llama-3.1-Nemotron-Nano-4B-v1.1_std",
    ]:
        summary = _load_json(checkpoints_dir / run_tag / "training_summary.json")
        metrics = _load_json(predictions_dir / f"{run_tag}_metrics.json")
        survey = survey_by_model.get(summary["model_id"], {})
        hardware_table.append(
            {
                "run_tag": run_tag,
                "model_id": summary["model_id"],
                "gpu_name": summary["gpu_name"],
                "total_params_b": summary["total_params_billions"],
                "trainable_params": summary["trainable_params"],
                "trainable_pct": summary["trainable_pct"],
                "lora_r": summary["lora_r"],
                "lora_alpha": summary["lora_alpha"],
                "use_cot": summary["use_cot"],
                "load_vram_4bit_gb": survey.get("load_vram_gb"),
                "probe_vram_bs2_gb": survey.get("train_peak_vram_gb"),
                "train_peak_vram_gb": summary["peak_vram_gb"],
                "train_time_sec": summary["train_time_seconds"],
                "infer_peak_vram_gb": metrics["peak_vram_gb"],
                "infer_total_sec": metrics["inference_time_seconds"],
                "infer_ms_per_sample": metrics["ms_per_sample"],
            }
        )

    official_eval = [evaluate_with_official_eval(tag, predictions_dir) for tag in ALL_EVAL_RUNS]

    optimal_hyperparameters = {
        "shared": {
            "quantization": "4-bit NF4 + Double Quantization (bfloat16 compute)",
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            "lora_r": 64,
            "lora_alpha": 128,
            "lora_dropout": 0.05,
            "optimizer": "paged_adamw_8bit",
            "learning_rate": 2.0e-4,
            "lr_scheduler": "cosine (warmup_ratio=0.05)",
            "weight_decay": 0.01,
            "effective_batch_size": 32,
            "epochs": 1,
            "max_seq_length": 512,
            "loss_masking": "Target-Only (label = -100 on prompt & padding)",
            "triplet_ordering": "Subject-Order Canonical Sorting",
            "decoding": "Greedy (do_sample=False, batch_size=64)",
            "seed": 42,
        },
        "models": [
            {
                "model_id": "Qwen/Qwen3-4B-Instruct-2507",
                "architecture": "Qwen3ForCausalLM",
                "base_params_b": 4.0225,
                "best_variant": "Qwen__Qwen3-4B-Instruct-2507_cot",
                "prompting": "Entity-First CoT (Entities -> Triples)",
                "train_micro_batch_size": 8,
                "grad_accum_steps": 4,
                "max_new_tokens": 256,
            },
            {
                "model_id": "nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1",
                "architecture": "LlamaForCausalLM",
                "base_params_b": 4.5127,
                "best_variant": "nvidia__Llama-3.1-Nemotron-Nano-4B-v1.1_std",
                "prompting": "Standard (detailed thinking off)",
                "train_micro_batch_size": 16,
                "grad_accum_steps": 2,
                "max_new_tokens": 160,
            },
        ],
    }

    report = {
        "exported_test_predictions": exported_files,
        "hardware_cost_table": hardware_table,
        "official_eval_verification": official_eval,
        "optimal_hyperparameters": optimal_hyperparameters,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Week 3 LLM test predictions & report.")
    parser.add_argument("--predictions", type=Path, default=Path("outputs/predictions"))
    parser.add_argument("--checkpoints", type=Path, default=Path("outputs/checkpoints/llm_under6b"))
    parser.add_argument(
        "--out", type=Path, default=Path("outputs/checkpoints/llm_week3_report.json")
    )
    args = parser.parse_args()

    report = build_week3_report(args.predictions, args.checkpoints, args.out)
    print(f"[OK] Saved Week 3 LLM report to {args.out}")
    for tag, path in report["exported_test_predictions"].items():
        print(f"  Exported {tag} -> {path}")
    for item in report["official_eval_verification"]:
        r = item["raw"]
        f_r = item["after_hallucination_filter"]
        print(
            f"  [Official eval] {item['run_tag']}: "
            f"Micro F1={r['micro_f1']:.4f} | Exact={r['exact_set_accuracy']:.4f} | "
            f"Unparseable={r['unparseable_rate']:.4f} | "
            f"Post-Filter F1={f_r['micro_f1']:.4f} (rejected={f_r['rejected_rate']:.2%})"
        )


if __name__ == "__main__":
    main()
