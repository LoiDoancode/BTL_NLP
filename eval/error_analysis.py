"""Full-Triple evaluation, entity-filter metrics, and stratified error analysis."""

from collections.abc import Mapping, Sequence
from typing import Any

from .hallucination_filter import filter_hallucinated_triples
from .metrics import evaluate_dataset, safe_divide
from .parser import Triple, deduplicate_triples, normalize_triple


def _record_triples(record: Mapping[str, Any], *field_names: str) -> list[Triple]:
    raw_triples: Any = None
    for field_name in field_names:
        if field_name in record:
            raw_triples = record[field_name]
            break
    if not isinstance(raw_triples, list):
        raise ValueError(f"Prediction record is missing a triple list ({', '.join(field_names)}).")

    triples: list[Triple] = []
    for index, raw_triple in enumerate(raw_triples):
        if (
            not isinstance(raw_triple, (list, tuple))
            or len(raw_triple) != 3
            or any(not isinstance(part, str) for part in raw_triple)
        ):
            raise ValueError(f"Invalid triple at index {index}: {raw_triple!r}")
        triple: Triple = (raw_triple[0], raw_triple[1], raw_triple[2])
        if not all(part.strip() for part in triple):
            raise ValueError(f"Triple components cannot be empty: {raw_triple!r}")
        triples.append(triple)
    return deduplicate_triples(triples)


def _metric_summary(
    predictions: list[list[Triple]],
    references: list[list[Triple]],
    unparseable_flags: list[bool],
) -> dict[str, Any]:
    result = evaluate_dataset(predictions, references, unparseable_flags)
    return {
        "micro": result["micro"],
        "macro": result["macro"],
        "exact_set_accuracy": result["exact_set_accuracy"],
        "unparseable_rate": result["unparseable_rate"],
        "num_samples": result["num_samples"],
        "tp": result["total_tp"],
        "fp": result["total_fp"],
        "fn": result["total_fn"],
    }


def analyze_predictions(
    rows: Sequence[Mapping[str, Any]],
    model_name: str,
) -> tuple[dict[str, Any], list[Triple]]:
    """Evaluate one model and return its report plus filtered triples for KG fusion."""
    if not rows:
        raise ValueError(f"No prediction rows supplied for {model_name}.")

    sample_ids: set[str] = set()
    categories: list[str] = []
    references: list[list[Triple]] = []
    predictions: list[list[Triple]] = []
    filtered_predictions: list[list[Triple]] = []
    unparseable_flags: list[bool] = []
    raw_outputs: list[str] = []
    filtered_kg_triples: list[Triple] = []
    prepared_rows: list[dict[str, Any]] = []

    for row_index, row in enumerate(rows):
        sample_id_value = row.get("id", row_index)
        sample_id = str(sample_id_value)
        if sample_id in sample_ids:
            raise ValueError(f"Duplicate sample id {sample_id!r} in {model_name}.")
        sample_ids.add(sample_id)

        reference = _record_triples(row, "reference_triples", "gold_triples")
        prediction = _record_triples(row, "predicted_triples", "pred_triples")
        source_text = row.get("text", row.get("source_text", ""))
        if not isinstance(source_text, str):
            raise ValueError(f"Source text for sample {sample_id!r} must be a string.")

        explicit_unparseable = row.get("is_unparseable")
        if explicit_unparseable is not None and not isinstance(explicit_unparseable, bool):
            raise ValueError(f"is_unparseable for sample {sample_id!r} must be boolean.")
        is_unparseable = (
            explicit_unparseable if explicit_unparseable is not None else not prediction
        )

        filtered = filter_hallucinated_triples(prediction, source_text)
        rejected = filtered["rejected"]
        filtered_prediction = filtered["valid"]
        reference_keys = {normalize_triple(triple) for triple in reference}
        rejected_reference = [
            item["triple"]
            for item in rejected
            if normalize_triple(item["triple"]) in reference_keys
        ]
        rejected_non_reference = [
            item["triple"]
            for item in rejected
            if normalize_triple(item["triple"]) not in reference_keys
        ]

        categories.append(str(row.get("category") or "Unknown"))
        references.append(reference)
        predictions.append(prediction)
        filtered_predictions.append(filtered_prediction)
        unparseable_flags.append(is_unparseable)
        raw_outputs.append(str(row.get("raw_output", row.get("pred_text", ""))))
        filtered_kg_triples.extend(filtered_prediction)
        prepared_rows.append(
            {
                "id": sample_id,
                "category": categories[-1],
                "reference": reference,
                "prediction": prediction,
                "filtered": filtered_prediction,
                "rejected": [item["triple"] for item in rejected],
                "rejected_reference": rejected_reference,
                "rejected_non_reference": rejected_non_reference,
                "is_unparseable": is_unparseable,
                "text": source_text,
                "raw_output": raw_outputs[-1],
            }
        )

    def summarize(indices: list[int]) -> dict[str, Any]:
        raw_metrics = _metric_summary(
            [predictions[index] for index in indices],
            [references[index] for index in indices],
            [unparseable_flags[index] for index in indices],
        )
        filtered_metrics = _metric_summary(
            [filtered_predictions[index] for index in indices],
            [references[index] for index in indices],
            [unparseable_flags[index] for index in indices],
        )
        rejected = sum(len(prepared_rows[index]["rejected"]) for index in indices)
        rejected_reference = sum(
            len(prepared_rows[index]["rejected_reference"]) for index in indices
        )
        rejected_non_reference = sum(
            len(prepared_rows[index]["rejected_non_reference"]) for index in indices
        )
        predicted = sum(len(predictions[index]) for index in indices)
        return {
            "raw": raw_metrics,
            "after_entity_filter": filtered_metrics,
            "filter": {
                "rejected_triples": rejected,
                "rejected_reference_triples": rejected_reference,
                "rejected_non_reference_triples": rejected_non_reference,
                "input_predicted_triples": predicted,
                "rejected_rate": safe_divide(rejected, predicted),
            },
        }

    all_indices = list(range(len(rows)))
    by_triple_count: dict[str, list[int]] = {"1": [], "2": [], ">=3": []}
    by_domain: dict[str, list[int]] = {}
    error_cases: list[dict[str, Any]] = []
    error_type_counts = {
        "samples_with_missing_triples": 0,
        "samples_with_extra_triples": 0,
        "samples_with_filter_rejections": 0,
        "samples_unparseable": sum(unparseable_flags),
        "total_missing_triples": 0,
        "total_extra_triples": 0,
    }

    for index, row in enumerate(prepared_rows):
        triple_count = len(row["reference"])
        count_key = str(triple_count) if triple_count <= 2 else ">=3"
        by_triple_count.setdefault(count_key, []).append(index)
        by_domain.setdefault(row["category"], []).append(index)

        reference_by_key = {
            normalize_triple(triple): triple for triple in row["reference"]
        }
        prediction_by_key = {
            normalize_triple(triple): triple for triple in row["prediction"]
        }
        missing_keys = sorted(reference_by_key.keys() - prediction_by_key.keys())
        extra_keys = sorted(prediction_by_key.keys() - reference_by_key.keys())
        error_type_counts["samples_with_missing_triples"] += bool(missing_keys)
        error_type_counts["samples_with_extra_triples"] += bool(extra_keys)
        error_type_counts["samples_with_filter_rejections"] += bool(row["rejected"])
        error_type_counts["total_missing_triples"] += len(missing_keys)
        error_type_counts["total_extra_triples"] += len(extra_keys)
        if missing_keys or extra_keys or row["rejected"] or row["is_unparseable"]:
            error_cases.append(
                {
                    "id": row["id"],
                    "category": row["category"],
                    "reference_triple_count": triple_count,
                    "is_unparseable": row["is_unparseable"],
                    "missing_triples": [list(reference_by_key[key]) for key in missing_keys],
                    "extra_triples": [list(prediction_by_key[key]) for key in extra_keys],
                    "filter_rejected_triples": [list(t) for t in row["rejected"]],
                    "filter_rejected_reference_triples": [
                        list(t) for t in row["rejected_reference"]
                    ],
                    "text": row["text"],
                    "raw_output": row["raw_output"],
                }
            )

    report = {
        "model": model_name,
        "num_samples": len(rows),
        "overall": summarize(all_indices),
        "by_reference_triple_count": {
            key: summarize(indices)
            for key, indices in by_triple_count.items()
            if indices
        },
        "by_domain": {
            key: summarize(indices)
            for key, indices in sorted(by_domain.items())
        },
        "error_cases": error_cases,
        "error_case_count": len(error_cases),
        "error_type_counts": error_type_counts,
        "hallucination_filter_note": (
            "Entity surface-form heuristic only; relation entailment is not verified."
        ),
    }
    return report, filtered_kg_triples
