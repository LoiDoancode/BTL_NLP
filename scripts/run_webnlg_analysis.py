"""Run Full-Triple/error analysis on the three saved test runs and fuse their KG."""

import argparse
import json
from pathlib import Path
from typing import Any

from eval.error_analysis import analyze_predictions
from eval.parser import normalize_triple
from kg_fusion.fusion import build_and_export_kg
from kg_fusion.visualize import visualize_kg

PREDICTION_FILES = {
    "Qwen__Qwen3-4B-Instruct-2507_cot": "qwen3_4b_cot_test.json",
    "Qwen__Qwen3-4B-Instruct-2507_std": "qwen3_4b_std_test.json",
    "nvidia__Llama-3.1-Nemotron-Nano-4B-v1.1_std": "nemotron_4b_std_test.json",
}


def _read_predictions(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with open(path, encoding="utf-8") as file:
        payload = json.load(file)
    rows = payload.get("predictions")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"No prediction rows found in {path}.")
    return payload, rows


def _reference_signatures(
    rows: list[dict[str, Any]],
) -> dict[str, tuple[tuple[str, str, str], ...]]:
    signatures: dict[str, tuple[tuple[str, str, str], ...]] = {}
    for row in rows:
        sample_id = str(row.get("id"))
        raw_triples = row.get("reference_triples", row.get("gold_triples"))
        if not isinstance(raw_triples, list):
            raise ValueError(f"Missing reference triples for sample {sample_id!r}.")
        signatures[sample_id] = tuple(
            sorted(
                {
                    normalize_triple((triple[0], triple[1], triple[2]))
                    for triple in raw_triples
                    if isinstance(triple, (list, tuple)) and len(triple) == 3
                }
            )
        )
    return signatures


def run_webnlg_analysis(
    predictions_dir: str | Path = "outputs/predictions",
    output_path: str | Path = "outputs/evaluation/error_analysis.json",
    kg_prefix: str | Path = "outputs/kg/combined",
    image_path: str | Path = "outputs/kg/combined.png",
) -> dict[str, Any]:
    """Recompute raw/filtered scores, stratify errors, and export a fused graph."""
    prediction_root = Path(predictions_dir)
    reports: dict[str, Any] = {}
    filtered_by_model: dict[str, list[tuple[str, str, str]]] = {}
    expected_ids: set[str] | None = None
    expected_references: dict[str, tuple[tuple[str, str, str], ...]] | None = None
    dataset_size: int | None = None

    for model_name, filename in PREDICTION_FILES.items():
        payload, rows = _read_predictions(prediction_root / filename)
        ids = [str(row.get("id")) for row in rows]
        id_set = set(ids)
        if len(id_set) != len(ids):
            raise ValueError(f"Duplicate sample IDs found in {filename}.")
        references = _reference_signatures(rows)
        if expected_ids is None:
            expected_ids = id_set
            expected_references = references
            dataset_size = len(rows)
        elif id_set != expected_ids:
            raise ValueError(f"Sample IDs in {filename} do not match the other model outputs.")
        elif references != expected_references:
            raise ValueError(
                f"Reference triples in {filename} do not match the other model outputs."
            )

        report, filtered_triples = analyze_predictions(
            rows,
            model_name=str(payload.get("run_tag", model_name)),
        )
        reports[model_name] = report
        filtered_by_model[model_name] = filtered_triples

    kg_summary = build_and_export_kg(filtered_by_model, out_prefix=kg_prefix)
    rendered_path = visualize_kg(kg_summary["gexf_path"], out_image=image_path)

    result = {
        "dataset": "WebNLG+ 2020 English test predictions",
        "num_samples": dataset_size,
        "models": reports,
        "kg_fusion": {
            **kg_summary,
            "visualization_path": str(rendered_path),
            "source": "predictions after entity hallucination filtering",
        },
    }

    report_file = Path(output_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate three WebNLG+ runs, analyze errors, and fuse their filtered triples."
    )
    parser.add_argument("--predictions", type=Path, default=Path("outputs/predictions"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/evaluation/error_analysis.json")
    )
    parser.add_argument("--kg-prefix", type=Path, default=Path("outputs/kg/combined"))
    parser.add_argument("--image", type=Path, default=Path("outputs/kg/combined.png"))
    args = parser.parse_args()

    report = run_webnlg_analysis(
        predictions_dir=args.predictions,
        output_path=args.output,
        kg_prefix=args.kg_prefix,
        image_path=args.image,
    )
    print(f"Analyzed {report['num_samples']} examples for {len(report['models'])} model runs.")
    for model_name, model_report in report["models"].items():
        raw = model_report["overall"]["raw"]
        filtered = model_report["overall"]["after_entity_filter"]
        print(
            f"{model_name}: micro-F1={raw['micro']['f1']:.4f}, "
            f"unparseable={raw['unparseable_rate']:.4f}, "
            f"filtered-F1={filtered['micro']['f1']:.4f}"
        )
    print(f"Error report: {args.output}")
    print(f"KG: {kg_summary_path(report)}")


def kg_summary_path(report: dict[str, Any]) -> str:
    return (
        f"{report['kg_fusion']['gexf_path']} and "
        f"{report['kg_fusion']['json_path']} ({report['kg_fusion']['visualization_path']})"
    )


if __name__ == "__main__":
    main()
