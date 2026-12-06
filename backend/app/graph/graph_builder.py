import logging
from typing import Any, Callable, Dict, List, Optional, Tuple
from app.schemas.documents import Chunk
from app.schemas.graph import Entity, GraphExtraction, Relationship
from app.graph.entity_extractor import GraphExtractor
from app.graph.normalize import entity_key

logger = logging.getLogger(__name__)

# Words that are too general to stand for one particular entity on their own
_GENERIC_NAMES = {"portal", "team", "app", "application", "system", "project", "feature", "platform", "company",
                  "office", "dashboard", "database", "framework", "model", "search", "module", "service", "product"}


def same_entity(short: str, long: str) -> bool:
    """
    Simple name rules (on normalized names) for "short is another name of long":
      1. every word of the short name is in the long name: "rahul" / "rahul sharma", "hrms" / "hrms portal",
         "atlas" / "project atlas", "kafka" / "apache kafka"
      2. one word that the other one-word name starts with (at least 5 letters): "postgres" / "postgresql"
    A merge only happens when exactly one entity matches (see GraphBuilder._resolve_aliases).
    """
    if short == long or len(short) < 3 or short in _GENERIC_NAMES or len(short) >= len(long):
        return False
    short_words, long_words = short.split(), long.split()
    if set(short_words) <= set(long_words):
        return True
    return len(short_words) == 1 and len(long_words) == 1 and len(short) >= 5 and long.startswith(short)


def _types_match(a: str, b: str) -> bool:
    return a == b or "Concept" in (a, b)  # "Concept" is the fallback type, so it matches anything

class GraphBuilder:
    """
    Coordinates the process of extracting graph structures from chunks
    and inserting them into the graph store (Neo4j or the local graph).
    """
    def __init__(self, graph_store, extractor: GraphExtractor):
        self.graph_store = graph_store
        self.extractor = extractor

    def process_chunks(self, chunks: List[Chunk],
                       on_progress: Optional[Callable[[int, int, GraphExtraction], None]] = None) -> Dict[str, Any]:
        """
        Extracts entities/relationships for a batch of chunks and saves them.
        A failed LLM call only skips that chunk; the rest of the document is still processed.
        """
        known = self.graph_store.entities()   # entity key -> {"name", "type"}
        touched: Dict[str, Dict[str, str]] = {}
        relationships = 0
        failed_chunks = 0
        aliases: Dict[str, str] = {}   # other name -> full name, e.g. "Postgres" -> "PostgreSQL"
        merged_keys: List[str] = []    # entity nodes that were folded into a node with a fuller name

        for i, chunk in enumerate(chunks, start=1):
            # Extract structure using LLM
            try:
                extraction = self.extractor.extract(chunk)
            except Exception as e:
                failed_chunks += 1
                logger.warning("Extraction failed for chunk %s: %s", chunk.chunk_id, e)
                extraction = GraphExtraction()

            extraction, renamed, merges = self._resolve_aliases(extraction, known)
            aliases.update(renamed)

            # Save to the graph (Document/Chunk nodes are stored even when nothing was extracted)
            self.graph_store.add_extraction(chunk, extraction)

            for entity in extraction.entities:
                key = entity_key(entity.name)
                known.setdefault(key, {"name": entity.name, "type": entity.type})
                touched[key] = known[key]
            relationships += len(extraction.relationships)

            # A name seen earlier turned out to be a short form of a new, fuller name -> one node
            for old_key, new_key in merges:
                self.graph_store.merge_entities(old_key, new_key)
                aliases[known[old_key]["name"]] = known[new_key]["name"]
                known.pop(old_key)
                touched.pop(old_key, None)
                merged_keys.append(old_key)

            if on_progress:
                on_progress(i, len(chunks), extraction)

        self.graph_store.flush()
        logger.info("Processed %d chunks into the knowledge graph (%d entities, %d relationships, %d failed).",
                    len(chunks), len(touched), relationships, failed_chunks)
        return {
            "entities": len(touched),
            "relationships": relationships,
            "failed_chunks": failed_chunks,
            "entity_index": touched,
            "aliases": aliases,
            "merged_keys": merged_keys,
        }

    @staticmethod
    def _resolve_aliases(extraction: GraphExtraction, known: Dict[str, Dict[str, str]]
                         ) -> Tuple[GraphExtraction, Dict[str, str], List[Tuple[str, str]]]:
        """
        Entity resolution with simple name rules (see same_entity), so one thing does not become two nodes:
          - a name in this chunk that is a short form of exactly one known (or other) name is replaced by
            the full name: "Rahul" -> "Rahul Sharma", "Postgres" -> "PostgreSQL" (also across documents);
          - a known name that is a short form of a new name in this chunk is returned in `merges`, so the
            caller can fold the old node into the new one: "Atlas" (seen first) -> "Project Atlas".
        Returns the extraction, the renamed names {other name: full name} and the merges [(old key, new key)].
        """
        pool = dict(known)
        for entity in extraction.entities:
            pool.setdefault(entity_key(entity.name), {"name": entity.name, "type": entity.type})

        def fuller(key: str, entity_type: str) -> Optional[str]:
            matches = [k for k, info in pool.items() if same_entity(key, k) and _types_match(entity_type, info["type"])]
            return matches[0] if len(matches) == 1 else None

        rename: Dict[str, str] = {}
        for entity in extraction.entities:
            key = entity_key(entity.name)
            target = fuller(key, entity.type)
            if target:
                rename[key] = pool[target]["name"]

        new_keys = {entity_key(e.name) for e in extraction.entities} - set(known) - set(rename)
        merges = [(key, target) for key, info in known.items()
                  if (target := fuller(key, info["type"])) in new_keys]

        renamed = {next(e.name for e in extraction.entities if entity_key(e.name) == key): name
                   for key, name in rename.items()}
        if not rename:
            return extraction, renamed, merges

        def canonical(name: str) -> str:
            return rename.get(entity_key(name), name)

        entities: Dict[str, Entity] = {}
        for entity in extraction.entities:
            name = canonical(entity.name)
            info = pool.get(entity_key(name), {})
            entities.setdefault(entity_key(name), Entity(name=name, type=info.get("type") or entity.type))
        relationships = [
            Relationship(source=canonical(r.source), relationship=r.relationship, target=canonical(r.target))
            for r in extraction.relationships
            if entity_key(canonical(r.source)) != entity_key(canonical(r.target))
        ]
        return GraphExtraction(entities=list(entities.values()), relationships=relationships), renamed, merges
