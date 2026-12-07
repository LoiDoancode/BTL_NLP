from eval.error_analysis import analyze_predictions


def test_error_analysis_reports_filtered_metrics_and_strata() -> None:
    rows = [
        {
            "id": "sample-1",
            "category": "City",
            "text": "Alice founded Acme.",
            "gold_triples": [["Alice", "founder", "Acme"]],
            "pred_triples": [
                ["Alice", "founder", "Acme"],
                ["Alice", "relatedTo", "Ghost"],
                ["Alice", "relatedTo", "Ghost"],
            ],
            "pred_text": "several triples",
        },
        {
            "id": "sample-2",
            "category": "Company",
            "text": "A short source.",
            "gold_triples": [["X", "r1", "Y"], ["Y", "r2", "Z"]],
            "pred_triples": [],
            "is_unparseable": True,
            "pred_text": "unparseable output",
        },
    ]

    report, filtered_triples = analyze_predictions(rows, "test-model")

    overall = report["overall"]
    assert overall["raw"]["tp"] == 1
    assert overall["raw"]["fp"] == 1
    assert overall["raw"]["fn"] == 2
    assert overall["raw"]["micro"]["f1"] == 0.4
    assert overall["raw"]["unparseable_rate"] == 0.5
    assert overall["after_entity_filter"]["micro"]["f1"] == 0.5
    assert overall["filter"]["rejected_triples"] == 1
    assert overall["filter"]["rejected_reference_triples"] == 0
    assert overall["filter"]["rejected_non_reference_triples"] == 1
    assert set(report["by_reference_triple_count"]) == {"1", "2"}
    assert set(report["by_domain"]) == {"City", "Company"}
    assert report["error_case_count"] == 2
    assert report["error_type_counts"]["samples_with_extra_triples"] == 1
    assert report["error_type_counts"]["total_missing_triples"] == 2
    assert filtered_triples == [("Alice", "founder", "Acme")]
