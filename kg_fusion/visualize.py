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

    positions = nx.spring_layout(
        projected,
        seed=42,
        iterations=100,
        k=1.8 / (projected.number_of_nodes() ** 0.5),
    )
    figure, axis = plt.subplots(figsize=(18, 12))
    degrees = dict(projected.degree())
    node_sizes = [max(180, min(1600, 180 + degrees[node] * 100)) for node in projected.nodes]
    nx.draw_networkx_nodes(
        projected,
        positions,
        node_size=node_sizes,
        node_color="#8ecae6",
        edgecolors="#145374",
        linewidths=0.8,
        ax=axis,
    )
    nx.draw_networkx_edges(
        projected,
        positions,
        edge_color="#667085",
        alpha=0.55,
        arrows=True,
        arrowsize=12,
        connectionstyle="arc3,rad=0.06",
        ax=axis,
    )
    node_labels = {
        node: str(data.get("label", node))
        for node, data in projected.nodes(data=True)
    }
    nx.draw_networkx_labels(
        projected,
        positions,
        labels=node_labels,
        font_size=6,
        font_weight="bold",
        ax=axis,
    )

    edge_count = projected.number_of_edges()
    if edge_count <= 12:
        edge_label_pairs = list(projected.edges)
    else:
        edge_label_pairs = sorted(
            projected.edges,
            key=lambda pair: (
                -(degrees[pair[0]] + degrees[pair[1]]),
                pair[0],
                pair[1],
            ),
        )[:12]
    edge_labels = {
        pair: (
            projected.edges[pair]["label"][:36] + "..."
            if len(projected.edges[pair]["label"]) > 36
            else projected.edges[pair]["label"]
        )
        for pair in edge_label_pairs
    }
    if edge_labels:
        nx.draw_networkx_edge_labels(
            projected,
            positions,
            edge_labels=edge_labels,
            font_size=5,
            rotate=False,
            label_pos=0.55,
            ax=axis,
        )

    axis.set_title(
        f"Knowledge Graph: largest component {len(largest_component)} entities; "
        f"showing {projected.number_of_nodes()}",
        fontsize=14,
    )
    axis.axis("off")
    figure.tight_layout()

    image_path = Path(out_image)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(image_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return image_path
