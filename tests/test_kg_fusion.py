import json
from pathlib import Path

import networkx as nx

from kg_fusion.fusion import build_and_export_kg
from kg_fusion.visualize import visualize_kg


def test_kg_fusion_merges_normalized_triples_and_exports_graph(tmp_path: Path) -> None:
    result = build_and_export_kg(
        {
            "model-a": [
                ("A_Entity", "relatedTo", "B"),
                ("A_Entity", "relatedTo", "B"),
            ],
            "model-b": [
                ("A Entity", "RELATEDTO", "B"),
                ("A Entity", "locatedIn", "B"),
            ],
        },
        out_prefix=tmp_path / "combined",
    )

    assert result["num_nodes"] == 2
    assert result["num_triples"] == 2
    assert result["num_models"] == 2

    graph = nx.read_gexf(result["gexf_path"])
    assert graph.number_of_nodes() == 2
    assert graph.number_of_edges() == 2

    payload = json.loads(Path(result["json_path"]).read_text(encoding="utf-8"))
    assert payload["num_triples"] == 2
    merged = next(edge for edge in payload["edges"] if edge["model_count"] == 2)
    assert merged["source_models"] == ["model-a", "model-b"]
    assert merged["occurrences"] == 3

    image_path = visualize_kg(result["gexf_path"], tmp_path / "kg.png", max_nodes=10)
    assert image_path.exists()
    assert image_path.stat().st_size > 0
