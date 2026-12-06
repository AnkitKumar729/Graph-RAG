import os
import json
import threading
from collections import deque
from typing import Dict, List, Any
import networkx as nx
from app.schemas.documents import Chunk
from app.schemas.graph import GraphExtraction, GraphFact
from app.graph.normalize import entity_key, normalize_relationship

class LocalGraphStore:
    """
    Embedded knowledge graph built on NetworkX and persisted as a JSON file.

    It has the same interface and data model as Neo4jGraphStore (Document -CONTAINS-> Chunk
    -MENTIONS-> Entity, plus typed Entity -> Entity relationships with provenance), so the
    system runs without Docker/Neo4j. Node ids: "doc:<id>", "chunk:<id>", "ent:<normalized name>".
    """
    backend = "local"

    def __init__(self, path: str):
        self.path = path
        self.graph = nx.MultiDiGraph()
        self._lock = threading.RLock()
        self._load()

    # ------------------------------------------------------------ persistence

    def _load(self):
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        for node in data.get("nodes", []):
            node = dict(node)
            self.graph.add_node(node.pop("id"), **node)
        for edge in data.get("edges", []):
            edge = dict(edge)
            self.graph.add_edge(edge.pop("source"), edge.pop("target"), key=edge.pop("key"), **edge)

    def flush(self):
        """Writes the graph to disk (atomically, via a temporary file)."""
        with self._lock:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            data = {
                "nodes": [{"id": n, **attrs} for n, attrs in self.graph.nodes(data=True)],
                "edges": [{"source": u, "target": v, "key": k, **attrs}
                          for u, v, k, attrs in self.graph.edges(keys=True, data=True)],
            }
            tmp_path = self.path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp_path, self.path)

    def close(self):
        self.flush()

    # ------------------------------------------------------------------ writes

    def add_chunk(self, chunk: Chunk):
        with self._lock:
            doc_node, chunk_node = f"doc:{chunk.document_id}", f"chunk:{chunk.chunk_id}"
            self.graph.add_node(doc_node, kind="Document", filename=chunk.metadata.filename)
            self.graph.add_node(chunk_node, kind="Chunk", document_id=chunk.document_id,
                                page_number=chunk.metadata.page_number)
            if not self.graph.has_edge(doc_node, chunk_node, key="CONTAINS"):
                self.graph.add_edge(doc_node, chunk_node, key="CONTAINS", type="CONTAINS")

    def add_extraction(self, chunk: Chunk, extraction: GraphExtraction):
        """Stores the chunk, its entities (MENTIONS) and the relationships between them."""
        with self._lock:
            self.add_chunk(chunk)
            chunk_node = f"chunk:{chunk.chunk_id}"

            for entity in extraction.entities:
                key = entity_key(entity.name)
                if not key:
                    continue
                node = f"ent:{key}"
                if node not in self.graph:
                    self.graph.add_node(node, kind="Entity", key=key, name=entity.name, type=entity.type)
                elif self.graph.nodes[node].get("type") == "Concept":
                    self.graph.nodes[node]["type"] = entity.type
                if not self.graph.has_edge(chunk_node, node, key="MENTIONS"):
                    self.graph.add_edge(chunk_node, node, key="MENTIONS", type="MENTIONS")

            for rel in extraction.relationships:
                source, target = f"ent:{entity_key(rel.source)}", f"ent:{entity_key(rel.target)}"
                if source not in self.graph or target not in self.graph:
                    continue
                rel_type = normalize_relationship(rel.relationship)
                if self.graph.has_edge(source, target, key=rel_type):
                    provenance = self.graph.edges[source, target, rel_type]["chunk_ids"]
                    if chunk.chunk_id not in provenance:
                        provenance.append(chunk.chunk_id)
                else:
                    self.graph.add_edge(source, target, key=rel_type, type=rel_type, chunk_ids=[chunk.chunk_id])

    def delete_document(self, document_id: str):
        """Removes a document, its chunks, their provenance and any entities left unconnected."""
        with self._lock:
            doc_node = f"doc:{document_id}"
            if doc_node not in self.graph:
                return
            chunk_nodes = [v for _, v, k in self.graph.out_edges(doc_node, keys=True) if k == "CONTAINS"]
            chunk_ids = {n[len("chunk:"):] for n in chunk_nodes}
            for u, v, k, attrs in list(self.graph.edges(keys=True, data=True)):
                if "chunk_ids" in attrs:
                    attrs["chunk_ids"] = [c for c in attrs["chunk_ids"] if c not in chunk_ids]
                    if not attrs["chunk_ids"]:
                        self.graph.remove_edge(u, v, key=k)
            self.graph.remove_nodes_from(chunk_nodes + [doc_node])
            orphans = [n for n, d in self.graph.nodes(data=True) if d.get("kind") == "Entity" and self.graph.degree(n) == 0]
            self.graph.remove_nodes_from(orphans)
            self.flush()

    def merge_entities(self, old_key: str, keep_key: str):
        """Folds entity `old_key` into `keep_key`: its relationships and mentions move over, then it is deleted."""
        with self._lock:
            old, keep = f"ent:{old_key}", f"ent:{keep_key}"
            if old == keep or old not in self.graph or keep not in self.graph:
                return
            edges = list(self.graph.in_edges(old, keys=True, data=True)) + \
                list(self.graph.out_edges(old, keys=True, data=True))
            for u, v, rel_type, attrs in edges:
                u, v = (keep if u == old else u), (keep if v == old else v)
                if u == v:
                    continue  # a relationship between the two names of one entity
                if self.graph.has_edge(u, v, key=rel_type):
                    provenance = self.graph.edges[u, v, rel_type].get("chunk_ids")
                    for chunk_id in attrs.get("chunk_ids", []):
                        if provenance is not None and chunk_id not in provenance:
                            provenance.append(chunk_id)
                else:
                    self.graph.add_edge(u, v, key=rel_type, **{**attrs, "chunk_ids": list(attrs["chunk_ids"])}
                                        if "chunk_ids" in attrs else attrs)
            self.graph.remove_node(old)

    def reset(self):
        with self._lock:
            self.graph.clear()
            if os.path.exists(self.path):
                os.remove(self.path)

    # ------------------------------------------------------------------- reads

    def _is_entity(self, node: str) -> bool:
        return self.graph.nodes[node].get("kind") == "Entity"

    def _fact(self, u: str, v: str, rel_type: str, attrs: Dict[str, Any], hop: int) -> GraphFact:
        su, sv = self.graph.nodes[u], self.graph.nodes[v]
        return GraphFact(source=su["name"], source_type=su.get("type"), relationship=rel_type,
                         target=sv["name"], target_type=sv.get("type"), hop=hop,
                         chunk_ids=list(attrs.get("chunk_ids", [])))

    def entities(self) -> Dict[str, Dict[str, str]]:
        """All entities: normalized key -> {"name", "type"}."""
        with self._lock:
            return {d["key"]: {"name": d["name"], "type": d.get("type", "Concept")}
                    for _, d in self.graph.nodes(data=True) if d.get("kind") == "Entity"}

    def expand(self, seed_keys: List[str], depth: int, limit: int) -> List[GraphFact]:
        """Breadth-first multi-hop expansion over entity-entity relationships (both directions)."""
        with self._lock:
            seeds = [f"ent:{k}" for k in seed_keys if f"ent:{k}" in self.graph]
            distance = {s: 0 for s in seeds}
            queue = deque(seeds)
            facts: Dict[tuple, GraphFact] = {}
            while queue:
                node = queue.popleft()
                if distance[node] >= depth:
                    continue
                hop = distance[node] + 1
                edges = list(self.graph.out_edges(node, keys=True, data=True)) + \
                        list(self.graph.in_edges(node, keys=True, data=True))
                for u, v, rel_type, attrs in edges:
                    if not (self._is_entity(u) and self._is_entity(v)):
                        continue  # skip MENTIONS / CONTAINS
                    fact_id = (u, rel_type, v)
                    if fact_id not in facts or facts[fact_id].hop > hop:
                        facts[fact_id] = self._fact(u, v, rel_type, attrs, hop)
                    other = v if u == node else u
                    if other not in distance:
                        distance[other] = hop
                        queue.append(other)
            ordered = sorted(facts.values(), key=lambda f: (f.hop, f.source, f.relationship, f.target))
            return ordered[:limit]

    def chunks_mentioning(self, keys: List[str]) -> Dict[str, List[str]]:
        """chunk id -> linked entity keys the chunk mentions."""
        with self._lock:
            found: Dict[str, List[str]] = {}
            for key in keys:
                node = f"ent:{key}"
                if node not in self.graph:
                    continue
                for u, _, k in self.graph.in_edges(node, keys=True):
                    if k == "MENTIONS":
                        found.setdefault(u[len("chunk:"):], []).append(key)
            return found

    def all_facts(self, limit: int = 500) -> List[GraphFact]:
        with self._lock:
            # hop 0: overview facts are not relative to a question
            facts = [self._fact(u, v, k, attrs, 0)
                     for u, v, k, attrs in self.graph.edges(keys=True, data=True)
                     if self._is_entity(u) and self._is_entity(v)]
            return facts[:limit]

    def list_entities(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            rows = []
            for node, d in self.graph.nodes(data=True):
                if d.get("kind") != "Entity":
                    continue
                degree = sum(1 for u, v in list(self.graph.out_edges(node)) + list(self.graph.in_edges(node))
                             if self._is_entity(u) and self._is_entity(v))
                mentions = sum(1 for _, _, k in self.graph.in_edges(node, keys=True) if k == "MENTIONS")
                rows.append({"name": d["name"], "type": d.get("type"), "degree": degree, "mentions": mentions})
            rows.sort(key=lambda r: (-r["degree"], r["name"].lower()))
            return rows[:limit]

    def stats(self) -> Dict[str, int]:
        with self._lock:
            kinds = [d.get("kind") for _, d in self.graph.nodes(data=True)]
            relationships = sum(1 for u, v in self.graph.edges() if self._is_entity(u) and self._is_entity(v))
            return {
                "documents": kinds.count("Document"),
                "chunks": kinds.count("Chunk"),
                "entities": kinds.count("Entity"),
                "relationships": relationships,
            }
