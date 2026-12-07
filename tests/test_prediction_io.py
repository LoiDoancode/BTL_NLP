import csv
import json
from pathlib import Path

from eval.prediction_io import build_prediction_record, write_prediction_outputs


def test_prediction_record_deduplicates_before_serializing() -> None:
    record = build_prediction_record(
        sample_id="test-1",
        category="Airport",
        text="Aarhus Airport serves Aarhus.",
        raw_output="(Aarhus_Airport | cityServed | Aarhus)",
        reference_triples=[("Aarhus Airport", "cityServed", "Aarhus")],
        predicted_triples=[
            ("Aarhus_Airport", "cityServed", "Aarhus"),
            ("Aarhus Airport", "cityServed", "Aarhus"),
        ],
    )

    assert record["predicted_triples"] == [["Aarhus_Airport", "cityServed", "Aarhus"]]
    assert record["is_unparseable"] is False


def test_prediction_outputs_share_json_and_csv_schema(tmp_path: Path) -> None:
    record = build_prediction_record(
        sample_id="test-2",
        category="Astronaut",
        text="Alan Bean flew on Apollo 12.",
        raw_output="not a triple",
        reference_triples=[("Alan Bean", "mission", "Apollo 12")],
        predicted_triples=[],
    )
    json_path, csv_path = write_prediction_outputs(
        tmp_path / "run.json",
        records=[record],
        metadata={"branch": "scratch", "split": "test"},
    )

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["task"] == "webnlg_text_to_triples"
    assert payload["predictions"] == [record]

    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["id"] == "test-2"
    assert json.loads(rows[0]["reference_triples"]) == record["reference_triples"]
    assert json.loads(rows[0]["predicted_triples"]) == []
    assert rows[0]["is_unparseable"] == "true"
