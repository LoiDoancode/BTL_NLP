"""Đánh giá tổng hợp toàn bộ mô hình trên tập test WebNLG+ 2020 (1,779 mẫu).

Xuất ra:
- outputs/predictions/full_evaluation_report.json
- docs/EVALUATION_SUMMARY.md

Bao gồm:
1. Bảng tổng hợp Full-Triple Metrics (Micro P/R/F1, Macro F1, Exact-set, Unparseable).
2. Phân tầng theo số bộ ba (1 triple: n=369, 2 triples: n=349, >=3 triples: n=1,061).
3. Phân tầng Seen vs. Unseen Category (kèm bảng chéo theo số bộ ba & tỷ lệ entity quen).
4. Phân tầng theo toàn bộ 16 Domain / Category.
5. Các ví dụ định tính (Qualitative Examples) phục vụ Error Analysis cho báo cáo IEEE.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import evaluate_dataset, normalize_triple  # noqa: E402

MODEL_SPECS: list[tuple[str, str]] = [
    ("Scratch Beam (B=4)", "outputs/predictions/scratch_beam_test.json"),
    ("Qwen3-4B CoT", "outputs/predictions/qwen3_4b_cot_test.json"),
    ("Qwen3-4B Std", "outputs/predictions/qwen3_4b_std_test.json"),
    ("Nemotron-4B Std", "outputs/predictions/nemotron_4b_std_test.json"),
]


def load_predictions(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["predictions"] if isinstance(data, dict) else data


def eval_subset(items: list[dict[str, Any]]) -> dict[str, Any]:
    gold = [[tuple(t) for t in x["gold_triples"]] for x in items]
    pred = [[tuple(t) for t in x["pred_triples"]] for x in items]
    res = evaluate_dataset(gold, pred)
    unparseable = sum(1 for x in items if not x["pred_triples"])
    avg_gold = sum(len(x["gold_triples"]) for x in items) / max(len(items), 1)
    avg_pred = sum(len(x["pred_triples"]) for x in items) / max(len(items), 1)
    return {
        "n": len(items),
        "micro_p": round(res["micro"]["precision"], 4),
        "micro_r": round(res["micro"]["recall"], 4),
        "micro_f1": round(res["micro"]["f1"], 4),
        "macro_p": round(res["macro"]["precision"], 4),
        "macro_r": round(res["macro"]["recall"], 4),
        "macro_f1": round(res["macro"]["f1"], 4),
        "exact_set": round(res["exact_set_accuracy"], 4),
        "unparseable": unparseable,
        "unparseable_rate": round(unparseable / max(len(items), 1), 4),
        "avg_gold_triples": round(avg_gold, 2),
        "avg_pred_triples": round(avg_pred, 2),
        "tp": res["total_tp"],
        "fp": res["total_fp"],
        "fn": res["total_fn"],
    }


def triple_exact_match(gold: list[list[str]], pred: list[list[str]]) -> bool:
    g_set = {normalize_triple(tuple(t)) for t in gold}
    p_set = {normalize_triple(tuple(t)) for t in pred}
    return g_set == p_set


def select_qualitative_examples(
    models: dict[str, list[dict[str, Any]]],
    seen_cats: set[str],
    seen_ents: set[str],
) -> list[dict[str, Any]]:
    scratch = models["Scratch Beam (B=4)"]
    qwen = models["Qwen3-4B CoT"]
    nemo = models["Nemotron-4B Std"]
    n = len(scratch)
    examples: list[dict[str, Any]] = []
    used_ids: set[int] = set()

    def add_case(case_type: str, note: str, idx: int) -> None:
        if idx in used_ids:
            return
        used_ids.add(idx)
        s_item, q_item, n_item = scratch[idx], qwen[idx], nemo[idx]
        examples.append(
            {
                "case_type": case_type,
                "note": note,
                "index": idx,
                "id": s_item["id"],
                "category": s_item["category"],
                "seen_category": s_item["category"] in seen_cats,
                "num_triples": s_item["num_triples"],
                "text": s_item["text"],
                "gold_triples": s_item["gold_triples"],
                "scratch_pred": s_item["pred_triples"],
                "scratch_raw": s_item["pred_text"],
                "qwen_cot_pred": q_item["pred_triples"],
                "nemotron_pred": n_item["pred_triples"],
            }
        )

    # 1. Seen category, 1 triple: all 3 models exact match
    for i in range(n):
        if (
            scratch[i]["num_triples"] == 1
            and scratch[i]["category"] in seen_cats
            and triple_exact_match(scratch[i]["gold_triples"], scratch[i]["pred_triples"])
            and triple_exact_match(qwen[i]["gold_triples"], qwen[i]["pred_triples"])
            and triple_exact_match(nemo[i]["gold_triples"], nemo[i]["pred_triples"])
        ):
            add_case(
                "Seen 1-Triple Exact Match",
                "Thực thể và quan hệ quen thuộc trong tập train: cả 3 mô hình đều trích xuất chính xác 100%.",
                i,
            )
            break

    # 2. Seen category, >=3 triples: Scratch & LLMs exact match
    for i in range(n):
        if (
            scratch[i]["num_triples"] >= 3
            and scratch[i]["category"] in seen_cats
            and triple_exact_match(scratch[i]["gold_triples"], scratch[i]["pred_triples"])
            and triple_exact_match(qwen[i]["gold_triples"], qwen[i]["pred_triples"])
        ):
            add_case(
                "Seen Multi-Triple (>=3) Success",
                "Câu phức hợp nhiều bộ ba thuộc domain quen: Transformer From-Scratch đạt Exact Match ngang LLM.",
                i,
            )
            break

    # 3. Unseen category, 1 triple: Scratch entity memorization vs LLMs exact match
    for i in range(n):
        if (
            scratch[i]["num_triples"] == 1
            and scratch[i]["category"] not in seen_cats
            and scratch[i]["pred_triples"]
            and not triple_exact_match(scratch[i]["gold_triples"], scratch[i]["pred_triples"])
            and triple_exact_match(qwen[i]["gold_triples"], qwen[i]["pred_triples"])
            and triple_exact_match(nemo[i]["gold_triples"], nemo[i]["pred_triples"])
        ):
            add_case(
                "Unseen Category (1-Triple) — Entity Memorization",
                "Domain & thực thể chưa từng thấy: Scratch bịa thực thể từ tập train, trong khi cả 2 LLM khái quát hóa đúng tuyệt đối.",
                i,
            )
            break

    # 4. Seen category, unseen subject: Scratch predicts right predicate, wrong entity
    for i in range(n):
        if (
            scratch[i]["num_triples"] == 1
            and scratch[i]["category"] in seen_cats
            and scratch[i]["pred_triples"]
            and scratch[i]["gold_triples"][0][0].lower() not in seen_ents
            and scratch[i]["pred_triples"][0][1].lower() == scratch[i]["gold_triples"][0][1].lower()
            and scratch[i]["pred_triples"][0][0].lower() != scratch[i]["gold_triples"][0][0].lower()
            and triple_exact_match(qwen[i]["gold_triples"], qwen[i]["pred_triples"])
        ):
            add_case(
                "Seen Category / Unseen Entity — Right Predicate, Hallucinated Entity",
                "Scratch đoán đúng quan hệ (predicate) nhưng thay thực thể mới bằng thực thể quen trong tập train.",
                i,
            )
            break

    # 5. Multi-triple unseen category: Qwen3-4B CoT outperforms Scratch & Nemotron
    for i in range(n):
        if (
            scratch[i]["num_triples"] >= 3
            and scratch[i]["category"] not in seen_cats
            and triple_exact_match(qwen[i]["gold_triples"], qwen[i]["pred_triples"])
            and not triple_exact_match(nemo[i]["gold_triples"], nemo[i]["pred_triples"])
            and not triple_exact_match(scratch[i]["gold_triples"], scratch[i]["pred_triples"])
        ):
            add_case(
                "Unseen Multi-Triple — CoT Generalization Advantage",
                "Câu nhiều bộ ba thuộc domain mới: Qwen3-4B CoT trích đúng hoàn toàn, Nemotron thiếu/lệch nhẹ, Scratch thất bại.",
                i,
            )
            break

    # 6. Unparseable output from Scratch
    for i in range(n):
        if not scratch[i]["pred_triples"]:
            add_case(
                "Scratch Unparseable Output",
                "Ví dụ hiếm gặp (6/1,779 mẫu, 0.34%) mà Scratch sinh sai cú pháp dấu ngoặc/phân cách không parse được.",
                i,
            )
            break

    # 7. Unparseable output from Qwen3-4B CoT (the single 1/1,779 case)
    for i in range(n):
        if not qwen[i]["pred_triples"]:
            add_case(
                "Qwen3-4B CoT Unparseable Output (1/1,779)",
                "Trường hợp duy nhất (1/1,779) Qwen3-4B CoT không parse được bộ ba.",
                i,
            )
            break

    return examples


def format_triples(triples: list[list[str]]) -> str:
    if not triples:
        return "`[]` *(unparseable/empty)*"
    return "; ".join(f"`({s} | {p} | {o})`" for s, p, o in triples)


def build_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# 📊 Tổng hợp Đánh giá Toàn diện (1,779 mẫu Test — WebNLG+ 2020)",
        "",
        "> Tự động tổng hợp bằng `scripts/evaluate_all_models.py` sử dụng bộ đo chính thức `eval/metrics.py`.",
        "",
        "## 1. Bảng Tổng hợp Full-Triple Metrics (n = 1,779)",
        "",
        "| Mô hình | Mẫu | Micro P | Micro R | Micro F1 | Macro F1 | Exact-set | Unparseable | TB Gold | TB Pred |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in report["overall"].items():
        lines.append(
            f"| **{name}** | {m['n']:,} | `{m['micro_p']:.4f}` | `{m['micro_r']:.4f}` | "
            f"**`{m['micro_f1']:.4f}`** | `{m['macro_f1']:.4f}` | `{m['exact_set']:.4f}` | "
            f"`{m['unparseable']}/{m['n']:,}` | `{m['avg_gold_triples']:.2f}` | `{m['avg_pred_triples']:.2f}` |"
        )

    t_counts = report["triple_group_counts"]
    lines.extend(
        [
            "",
            "## 2. Phân tầng theo Số lượng Bộ ba (Micro F1)",
            "",
            f"| Mô hình | 1 triple *(n={t_counts['1 triple']})* | 2 triples *(n={t_counts['2 triples']})* | ≥3 triples *(n={t_counts['>=3 triples']:,})* |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for name, grp in report["by_num_triples"].items():
        lines.append(
            f"| **{name}** | `{grp['1 triple']['micro_f1']:.4f}` | "
            f"`{grp['2 triples']['micro_f1']:.4f}` | `{grp['>=3 triples']['micro_f1']:.4f}` |"
        )

    su_counts = report["seen_unseen_counts"]
    lines.extend(
        [
            "",
            "## 3. Phân tầng Seen vs. Unseen Category (Micro F1)",
            "",
            f"| Mô hình | Seen Categories *(n={su_counts['seen']})* | Unseen Categories *(n={su_counts['unseen']})* | Khoảng cách (Seen − Unseen) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for name, su in report["by_seen_unseen"].items():
        diff = su["seen"]["micro_f1"] - su["unseen"]["micro_f1"]
        lines.append(
            f"| **{name}** | `{su['seen']['micro_f1']:.4f}` | `{su['unseen']['micro_f1']:.4f}` | `+{diff:.4f}` |"
        )

    lines.extend(
        [
            "",
            "### Phân rã chi tiết Scratch theo Triple Count × Seen/Unseen (Giải thích mốc `1 triple = 0.0354`)",
            "",
            "| Nhóm | Loại Category | Số mẫu | % Subject có trong Train | Scratch Micro F1 | Qwen3-4B CoT Micro F1 | Nemotron-4B Micro F1 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in report["triple_x_seen_breakdown"]:
        lines.append(
            f"| {row['triple_group']} | `{row['split_type']}` | {row['n']} | "
            f"`{row['subject_in_train_pct']:.1f}%` | `{row['scratch_f1']:.4f}` | "
            f"`{row['qwen_cot_f1']:.4f}` | `{row['nemotron_f1']:.4f}` |"
        )

    lines.extend(
        [
            "",
            f"## 4. Phân tầng theo Domain / Category ({len(report['by_category'])} Categories — Micro F1)",
            "",
            "| Domain / Category | Trạng thái | Số mẫu | Scratch Beam | Qwen3-4B CoT | Qwen3-4B Std | Nemotron-4B Std |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in report["by_category"]:
        status = "Seen" if row["seen"] else "**Unseen**"
        scores = row["models"]
        lines.append(
            f"| `{row['category']}` | {status} | {row['n']} | "
            f"`{scores['Scratch Beam (B=4)']['micro_f1']:.4f}` | "
            f"`{scores['Qwen3-4B CoT']['micro_f1']:.4f}` | "
            f"`{scores['Qwen3-4B Std']['micro_f1']:.4f}` | "
            f"`{scores['Nemotron-4B Std']['micro_f1']:.4f}` |"
        )

    lines.extend(["", "## 5. Ví dụ Định tính & Error Analysis (Qualitative Examples)", ""])
    for idx, ex in enumerate(report["qualitative_examples"], start=1):
        tag = "Seen" if ex["seen_category"] else "Unseen"
        lines.extend(
            [
                f"### Ví dụ {idx}: {ex['case_type']}",
                f"- **Metadata:** `id={ex['id']}` | Category: `{ex['category']}` ({tag}) | `{ex['num_triples']}` triple(s)",
                f"- **Nhận xét:** {ex['note']}",
                f'- **Input:** "{ex["text"]}"',
                f"- **Gold:** {format_triples(ex['gold_triples'])}",
                f"- **Scratch Beam:** {format_triples(ex['scratch_pred'])}",
                f"- **Qwen3-4B CoT:** {format_triples(ex['qwen_cot_pred'])}",
                f"- **Nemotron-4B Std:** {format_triples(ex['nemotron_pred'])}",
                "",
            ]
        )

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    train_data = json.load(open(PROJECT_ROOT / "data/processed/train.json", encoding="utf-8"))
    seen_cats = {x["category"] for x in train_data}
    seen_ents: set[str] = set()
    for x in train_data:
        for s, _p, o in x["triples"]:
            seen_ents.add(s.lower())
            seen_ents.add(o.lower())

    models: dict[str, list[dict[str, Any]]] = {}
    for name, rel_path in MODEL_SPECS:
        models[name] = load_predictions(PROJECT_ROOT / rel_path)

    ref = models["Scratch Beam (B=4)"]
    triple_groups = [
        ("1 triple", lambda x: x["num_triples"] == 1),
        ("2 triples", lambda x: x["num_triples"] == 2),
        (">=3 triples", lambda x: x["num_triples"] >= 3),
    ]

    overall = {name: eval_subset(preds) for name, preds in models.items()}

    by_num_triples: dict[str, dict[str, Any]] = {}
    for name, preds in models.items():
        by_num_triples[name] = {
            label: eval_subset([x for x in preds if fn(x)]) for label, fn in triple_groups
        }

    by_seen_unseen: dict[str, dict[str, Any]] = {}
    for name, preds in models.items():
        by_seen_unseen[name] = {
            "seen": eval_subset([x for x in preds if x["category"] in seen_cats]),
            "unseen": eval_subset([x for x in preds if x["category"] not in seen_cats]),
        }

    triple_x_seen: list[dict[str, Any]] = []
    for label, fn in triple_groups:
        for split_type, is_seen in [("SEEN", True), ("UNSEEN", False)]:
            idxs = [
                i for i, x in enumerate(ref) if fn(x) and ((x["category"] in seen_cats) == is_seen)
            ]
            sub_ref = [ref[i] for i in idxs]
            ent_seen = sum(
                1 for x in sub_ref for s, _p, _o in x["gold_triples"] if s.lower() in seen_ents
            )
            ent_tot = sum(len(x["gold_triples"]) for x in sub_ref)
            triple_x_seen.append(
                {
                    "triple_group": label,
                    "split_type": split_type,
                    "n": len(idxs),
                    "subject_in_train_pct": round(100.0 * ent_seen / max(ent_tot, 1), 1),
                    "scratch_f1": eval_subset([models["Scratch Beam (B=4)"][i] for i in idxs])[
                        "micro_f1"
                    ],
                    "qwen_cot_f1": eval_subset([models["Qwen3-4B CoT"][i] for i in idxs])[
                        "micro_f1"
                    ],
                    "nemotron_f1": eval_subset([models["Nemotron-4B Std"][i] for i in idxs])[
                        "micro_f1"
                    ],
                }
            )

    cat_counts = Counter(x["category"] for x in ref)
    sorted_cats = sorted(cat_counts.keys(), key=lambda c: (c not in seen_cats, -cat_counts[c], c))
    by_category: list[dict[str, Any]] = []
    for cat in sorted_cats:
        cat_models = {
            name: eval_subset([x for x in preds if x["category"] == cat])
            for name, preds in models.items()
        }
        by_category.append(
            {
                "category": cat,
                "seen": cat in seen_cats,
                "n": cat_counts[cat],
                "models": cat_models,
            }
        )

    qualitative = select_qualitative_examples(models, seen_cats, seen_ents)

    report: dict[str, Any] = {
        "num_test_samples": len(ref),
        "triple_group_counts": {label: sum(1 for x in ref if fn(x)) for label, fn in triple_groups},
        "seen_unseen_counts": {
            "seen": sum(1 for x in ref if x["category"] in seen_cats),
            "unseen": sum(1 for x in ref if x["category"] not in seen_cats),
        },
        "overall": overall,
        "by_num_triples": by_num_triples,
        "by_seen_unseen": by_seen_unseen,
        "triple_x_seen_breakdown": triple_x_seen,
        "by_category": by_category,
        "qualitative_examples": qualitative,
    }

    json_out = PROJECT_ROOT / "outputs/predictions/full_evaluation_report.json"
    md_out = PROJECT_ROOT / "docs/EVALUATION_SUMMARY.md"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    md_out.write_text(build_markdown(report), encoding="utf-8")

    print(f"[OK] Saved JSON report -> {json_out}")
    print(f"[OK] Saved Markdown summary -> {md_out}")


if __name__ == "__main__":
    main()
