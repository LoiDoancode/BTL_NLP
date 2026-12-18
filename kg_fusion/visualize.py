"""
Trực quan hóa Đồ thị tri thức (KG) để đưa vào báo cáo IEEE & Slide.
Owner: Bùi Thị Bích Phượng (24021601)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx


def visualize_kg(
    graph_path: str | Path,
    out_image: str | Path = "outputs/kg/kg_visual.png",
    max_nodes: int = 20,
) -> Path:
    """Render a deterministic, readable subgraph from a full GEXF knowledge graph."""
    if max_nodes < 1:
        raise ValueError("max_nodes must be at least 1.")

    graph = nx.read_gexf(graph_path)
    if graph.number_of_nodes() == 0:
        raise ValueError(f"Cannot visualize an empty graph: {graph_path}")

    undirected = nx.Graph()
    undirected.add_nodes_from(graph.nodes)
    undirected.add_edges_from((source, target) for source, target in graph.edges())
    components = list(nx.connected_components(undirected))
    largest_component = max(
        components,
        key=lambda component: (
            sum(undirected.degree(node) for node in component),
            len(component),
        ),
    )
    root = min(
        largest_component,
        key=lambda node: (-undirected.degree(node), str(node).casefold()),
    )
    selected_nodes: list[str] = []
    visited = {root}
    frontier = [root]
    while frontier and len(selected_nodes) < max_nodes:
        node = frontier.pop(0)
        selected_nodes.append(node)
        neighbors = sorted(
            (
                neighbor
                for neighbor in undirected.neighbors(node)
                if neighbor in largest_component and neighbor not in visited
            ),
            key=lambda neighbor: (
                -undirected.degree(neighbor),
                str(neighbor).casefold(),
            ),
        )
        for neighbor in neighbors:
            visited.add(neighbor)
            frontier.append(neighbor)

    selected_set = set(selected_nodes)

    projected = nx.DiGraph()
    for node in selected_nodes:
        projected.add_node(node, **graph.nodes[node])

    pair_labels: dict[tuple[str, str], set[str]] = {}
    for source, target, edge_data in graph.edges(data=True):
        if source not in selected_set or target not in selected_set:
            continue
        label = str(edge_data.get("predicate", "related_to"))
        pair_labels.setdefault((str(source), str(target)), set()).add(label)

    for (source, target), labels in sorted(pair_labels.items()):
        projected.add_edge(source, target, label=", ".join(sorted(labels, key=str.casefold)))

    if projected.number_of_nodes() == 0:
        raise ValueError("Selected graph subgraph is empty.")

    if projected.number_of_nodes() <= 2:
        positions = nx.spring_layout(projected, seed=42, k=1.2)
    else:
        # Place highest-degree hub at the center and remaining nodes on two clean concentric rings
        # so node labels never collide in publication figures.
        import math

        non_root = [n for n in projected.nodes if n != root]
        inner = sorted(
            [n for n in non_root if projected.degree(n) >= 3],
            key=lambda n: (-projected.degree(n), str(n).casefold()),
        )
        outer = sorted(
            [n for n in non_root if projected.degree(n) < 3],
            key=lambda n: str(n).casefold(),
        )
        if not inner:
            split_idx = max(1, len(non_root) // 3)
            inner = non_root[:split_idx]
            outer = non_root[split_idx:]

        positions = {root: (0.0, 0.0)}
        for idx, node in enumerate(inner):
            angle = 2.0 * math.pi * idx / max(1, len(inner)) + math.pi / 6.0
            positions[node] = (1.15 * math.cos(angle), 0.95 * math.sin(angle))
        for idx, node in enumerate(outer):
            angle = 2.0 * math.pi * idx / max(1, len(outer)) + 0.12
            positions[node] = (2.25 * math.cos(angle), 1.65 * math.sin(angle))

    figure, axis = plt.subplots(figsize=(11.5, 6.8), dpi=240)
    degrees = dict(projected.degree())
    node_sizes = [max(450, min(2200, 420 + degrees[node] * 140)) for node in projected.nodes]
    node_colors = [
        "#1d4ed8" if node == root else ("#60a5fa" if degrees[node] >= 3 else "#bfdbfe")
        for node in projected.nodes
    ]
    nx.draw_networkx_nodes(
        projected,
        positions,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="#1e3a8a",
        linewidths=1.2,
        ax=axis,
    )
    nx.draw_networkx_edges(
        projected,
        positions,
        edge_color="#64748b",
        width=1.15,
        alpha=0.65,
        arrows=True,
        arrowsize=13,
        min_source_margin=15,
        min_target_margin=15,
        connectionstyle="arc3,rad=0.07",
        ax=axis,
    )

    def _shorten(text: str, limit: int = 24) -> str:
        return text if len(text) <= limit else text[: limit - 1] + "…"

    node_labels = {
        node: _shorten(str(data.get("label", node)), 24)
        for node, data in projected.nodes(data=True)
    }
    label_positions = {
        node: (x, y + (0.0 if node == root else (0.14 if y >= 0 else -0.14)))
        for node, (x, y) in positions.items()
    }
    nx.draw_networkx_labels(
        projected,
        label_positions,
        labels=node_labels,
        font_size=8.6,
        font_weight="bold",
        font_color="#0f172a",
        bbox={"boxstyle": "round,pad=0.2", "fc": "#ffffff", "ec": "#cbd5e1", "alpha": 0.92},
        ax=axis,
    )

    edge_count = projected.number_of_edges()
    if edge_count <= 10:
        edge_label_pairs = list(projected.edges)
    else:
        edge_label_pairs = sorted(
            projected.edges,
            key=lambda pair: (
                -(degrees[pair[0]] + degrees[pair[1]]),
                pair[0],
                pair[1],
            ),
        )[:10]
    edge_labels = {pair: _shorten(projected.edges[pair]["label"], 22) for pair in edge_label_pairs}
    if edge_labels:
        nx.draw_networkx_edge_labels(
            projected,
            positions,
            edge_labels=edge_labels,
            font_size=7.2,
            font_color="#1e293b",
            rotate=False,
            label_pos=0.58,
            bbox={"boxstyle": "round,pad=0.12", "fc": "#f8fafc", "ec": "none", "alpha": 0.85},
            ax=axis,
        )

    axis.set_title(
        f"Fused Knowledge Graph Subgraph ({projected.number_of_nodes()} of {len(largest_component)} "
        f"Largest-Component Entities; Full Graph: {graph.number_of_nodes():,} Nodes, "
        f"{graph.number_of_edges():,} Triples)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    axis.margins(0.16)
    axis.axis("off")
    figure.tight_layout()

    image_path = Path(out_image)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(image_path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return image_path
