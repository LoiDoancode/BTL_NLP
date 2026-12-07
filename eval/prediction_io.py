"""Canonical JSON/CSV output for WebNLG+ text-to-triples predictions."""

import csv
import json
from pathlib import Path
from typing import Any

from .parser import Triple, deduplicate_triples

_CSV_FIELDS = (
    "id",
    "category",
    "text",
    "raw_output",
    "reference_triples",
    "predicted_triples",
    "is_unparseable",
)


def build_prediction_record(
    sample_id: str,
    category: str,
    text: str,
    raw_output: str,
    reference_triples: list[Triple],
    predicted_triples: list[Triple],
) -> dict[str, Any]:
    """Create one canonical record, deduplicating predictions before serialization."""
    unique_predictions = deduplicate_triples(predicted_triples)
    return {
        "id": sample_id,
        "category": category,
        "text": text,
        "raw_output": raw_output,
        "reference_triples": [list(triple) for triple in reference_triples],
        "predicted_triples": [list(triple) for triple in unique_predictions],
        "is_unparseable": not unique_predictions,
    }


def write_prediction_outputs(
    json_path: str | Path,
    records: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    """Write the canonical JSON payload and a one-record-per-row CSV companion."""
    json_file = Path(json_path)
    csv_file = json_file.with_suffix(".csv")
    json_file.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        **metadata,
        "schema_version": "1.0",
        "task": "webnlg_text_to_triples",
        "num_samples": len(records),
        "predictions": records,
    }
    with open(json_file, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

    with open(csv_file, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for record in records:
            row = {field: record[field] for field in _CSV_FIELDS}
            row["reference_triples"] = json.dumps(row["reference_triples"], ensure_ascii=False)
            row["predicted_triples"] = json.dumps(row["predicted_triples"], ensure_ascii=False)
            row["is_unparseable"] = str(row["is_unparseable"]).lower()
            writer.writerow(row)

    return json_file, csv_file
