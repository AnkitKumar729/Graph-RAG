from typing import Any, Dict, Iterable, List
from app.schemas.graph import GraphFact
from app.graph.normalize import entity_key

def facts_to_elements(facts: Iterable[GraphFact], seeds: Dict[str, Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """
    Converts graph facts into Cytoscape.js elements.
    `seeds` (entity key -> {"name", "type"}) are the entities linked from the question; they are
    flagged so the frontend can highlight where the traversal started.
    """
    seeds = seeds or {}
    nodes: Dict[str, Dict[str, Any]] = {}
    edges: Dict[str, Dict[str, Any]] = {}

    def add_node(name: str, entity_type: str):
        key = entity_key(name)
        if key not in nodes:
            nodes[key] = {"data": {"id": key, "label": name, "type": entity_type or "Concept", "seed": key in seeds}}

    for key, info in seeds.items():
        add_node(info["name"], info.get("type"))

    for fact in facts:
        add_node(fact.source, fact.source_type)
        add_node(fact.target, fact.target_type)
        source, target = entity_key(fact.source), entity_key(fact.target)
        edge_id = f"{source}|{fact.relationship}|{target}"
        edges.setdefault(edge_id, {"data": {
            "id": edge_id, "source": source, "target": target,
            "label": fact.relationship, "hop": fact.hop, "fact": fact.label
        }})

    return list(nodes.values()) + list(edges.values())
