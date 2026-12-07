"""
Hợp nhất các bộ ba thành Đồ thị tri thức (KG), khử trùng lặp và xuất file .gexf / .json.
Owner: Bùi Thị Bích Phượng (24021601)
"""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import networkx as nx

from eval.parser import Triple, normalize_triple


def _source_groups(
    triples: Mapping[str, Iterable[Triple]] | Iterable[Triple],
) -> list[tuple[str, Iterable[Triple]]]:
    if isinstance(triples, Mapping):
        return [(str(source), triples[source]) for source in sorted(triples)]
    return [("unspecified", triples)]


def build_and_export_kg(
    triples: Mapping[str, Iterable[Triple]] | Iterable[Triple],
    out_prefix: str | Path = "outputs/kg/graph",
) -> dict[str, Any]:
    """
    Merge exact normalized triples, retain model provenance, and export GEXF/JSON.

    A mapping groups triples by model/source. A plain iterable is accepted for
    backwards-compatible single-source use.
    """
    merged: dict[Triple, dict[str, Any]] = {}
    entity_variants: dict[str, set[str]] = {}

    for source, source_triples in _source_groups(triples):
        for triple in source_triples:
            if len(triple) != 3 or any(not part.strip() for part in triple):
                raise ValueError(
                    f"Every KG triple must contain non-empty subject, predicate, object: {triple!r}"
                )

            subject, predicate, obj = triple
            normalized = normalize_triple(triple)
            if any(not part for part in normalized):
                raise ValueError(f"Triple is empty after normalization: {triple!r}")
            for key, surface in ((normalized[0], subject), (normalized[2], obj)):
                entity_variants.setdefault(key, set()).add(surface.strip())

            record = merged.setdefault(
                normalized,
                {
                    "triple": (subject.strip(), predicate.strip(), obj.strip()),
                    "sources": set(),
                    "occurrences": 0,
                },
            )
            record["sources"].add(source)
            record["occurrences"] += 1

    graph = nx.MultiDiGraph(task="webnlg_text_to_triples", schema_version="1.0")
    for entity_key, variants in sorted(entity_variants.items()):
        ordered_variants = sorted(variants, key=str.casefold)
        graph.add_node(
            entity_key,
            label=ordered_variants[0],
            variants=" | ".join(ordered_variants),
        )

    edges: list[dict[str, Any]] = []
    for index, (normalized, record) in enumerate(sorted(merged.items()), start=1):
        subject_key, predicate_key, object_key = normalized
        subject, predicate, obj = record["triple"]
        sources = sorted(record["sources"])
        edge = {
            "id": f"triple_{index:06d}",
            "source": subject_key,
            "target": object_key,
            "predicate": predicate,
            "normalized_predicate": predicate_key,
            "source_models": sources,
            "model_count": len(sources),
            "occurrences": record["occurrences"],
        }
        edges.append(edge)
        graph.add_edge(
            subject_key,
            object_key,
            key=edge["id"],
            predicate=predicate,
            normalized_predicate=predicate_key,
            source_models=", ".join(sources),
            model_count=len(sources),
            occurrences=record["occurrences"],
        )

    prefix = Path(out_prefix)
    if prefix.suffix.lower() in {".json", ".gexf"}:
        prefix = prefix.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    gexf_path = prefix.with_suffix(".gexf")
    json_path = prefix.with_suffix(".json")

    nx.write_gexf(graph, gexf_path)
    json_payload = {
        "schema_version": "1.0",
        "task": "webnlg_text_to_triples",
        "num_nodes": graph.number_of_nodes(),
        "num_triples": graph.number_of_edges(),
        "nodes": [
            {
                "id": node_id,
                "label": data["label"],
                "variants": data["variants"].split(" | "),
            }
            for node_id, data in sorted(graph.nodes(data=True))
        ],
        "edges": edges,
    }
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(json_payload, file, ensure_ascii=False, indent=2)

    return {
        "gexf_path": str(gexf_path),
        "json_path": str(json_path),
        "num_nodes": graph.number_of_nodes(),
        "num_triples": graph.number_of_edges(),
        "num_models": len({source for edge in edges for source in edge["source_models"]}),
    }
