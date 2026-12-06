from collections import defaultdict
from typing import Dict, List, Any
from neo4j import GraphDatabase
from app.core.config import settings
from app.schemas.documents import Chunk
from app.schemas.graph import GraphExtraction, GraphFact
from app.graph.normalize import ENTITY_TYPES, entity_key, normalize_relationship

class Neo4jGraphStore:
    """
    Knowledge graph stored in Neo4j.

    Schema: (:Document)-[:CONTAINS]->(:Chunk)-[:MENTIONS]->(:Entity:<Type>) and typed
    (:Entity)-[:<PREDICATE> {chunk_ids}]->(:Entity) relationships whose `chunk_ids`
    record the chunks each fact was extracted from (provenance).
    The constructor raises if Neo4j is unreachable, so the caller can fall back to the local graph.
    """
    backend = "neo4j"

    def __init__(self):
        self.driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USERNAME, settings.NEO4J_PASSWORD),
            connection_timeout=5.0
        )
        try:
            self.driver.verify_connectivity()
            self._ensure_schema()
        except Exception:
            self.driver.close()
            raise

    def close(self):
        self.driver.close()

    def flush(self):
        pass  # every write is committed immediately

    def _ensure_schema(self):
        with self.driver.session() as session:
            session.run("CREATE CONSTRAINT entity_key IF NOT EXISTS FOR (e:Entity) REQUIRE e.normalized_name IS UNIQUE")
            session.run("CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE")
            session.run("CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE")

    # ------------------------------------------------------------------ writes

    @staticmethod
    def _merge_chunk(tx, chunk: Chunk):
        tx.run(
            '''
            MERGE (d:Document {id: $doc_id})
            ON CREATE SET d.filename = $filename

            MERGE (c:Chunk {id: $chunk_id})
            ON CREATE SET c.text = $text, c.page_number = $page_number, c.document_id = $doc_id

            MERGE (d)-[:CONTAINS]->(c)
            ''',
            doc_id=chunk.document_id,
            filename=chunk.metadata.filename,
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            page_number=chunk.metadata.page_number or -1
        )

    def add_chunk(self, chunk: Chunk):
        with self.driver.session() as session:
            session.execute_write(self._merge_chunk, chunk)

    def add_extraction(self, chunk: Chunk, extraction: GraphExtraction):
        """Stores the chunk, its entities (MENTIONS) and the relationships between them in one transaction."""
        entities = [{"key": entity_key(e.name), "name": e.name, "type": e.type}
                    for e in extraction.entities if entity_key(e.name)]
        relationships = defaultdict(list)
        for rel in extraction.relationships:
            relationships[normalize_relationship(rel.relationship)].append(
                {"s": entity_key(rel.source), "t": entity_key(rel.target)})

        with self.driver.session() as session:
            session.execute_write(self._write_extraction, chunk, entities, relationships)

    @staticmethod
    def _write_extraction(tx, chunk: Chunk, entities: List[Dict], relationships: Dict[str, List[Dict]]):
        Neo4jGraphStore._merge_chunk(tx, chunk)

        # 1. Merge Entities and link them to the Chunk
        tx.run(
            '''
            UNWIND $entities AS ent
            MERGE (e:Entity {normalized_name: ent.key})
            ON CREATE SET e.name = ent.name, e.type = ent.type
            SET e.type = CASE WHEN e.type = 'Concept' THEN ent.type ELSE e.type END
            WITH e
            MATCH (c:Chunk {id: $chunk_id})
            MERGE (c)-[:MENTIONS]->(e)
            ''',
            entities=entities,
            chunk_id=chunk.chunk_id
        )

        # 2. Secondary label per entity type (e.g. :Entity:Person). Labels cannot be query
        #    parameters; the type is whitelisted in normalize.ENTITY_TYPES, so it is safe to inline.
        for entity_type in {e["type"] for e in entities}:
            if entity_type not in ENTITY_TYPES:
                continue
            remove_concept = "REMOVE e:Concept" if entity_type != "Concept" else ""
            tx.run(
                f"MATCH (e:Entity) WHERE e.normalized_name IN $keys AND e.type = $type SET e:{entity_type} {remove_concept}",
                keys=[e["key"] for e in entities if e["type"] == entity_type],
                type=entity_type
            )

        # 3. Merge Relationships, recording which chunks state them (provenance).
        #    Relationship types are sanitized by normalize_relationship (A-Z, 0-9, _), so they are safe to inline.
        for rel_type, pairs in relationships.items():
            tx.run(
                f'''
                UNWIND $pairs AS p
                MATCH (s:Entity {{normalized_name: p.s}})
                MATCH (t:Entity {{normalized_name: p.t}})
                MERGE (s)-[r:{rel_type}]->(t)
                ON CREATE SET r.chunk_ids = [$chunk_id]
                ON MATCH SET r.chunk_ids = CASE WHEN $chunk_id IN r.chunk_ids
                                                THEN r.chunk_ids ELSE r.chunk_ids + $chunk_id END
                ''',
                pairs=pairs,
                chunk_id=chunk.chunk_id
            )

    def delete_document(self, document_id: str):
        """Removes a document, its chunks, their provenance and any entities left unconnected."""
        with self.driver.session() as session:
            session.execute_write(self._delete_document, document_id)

    @staticmethod
    def _delete_document(tx, document_id: str):
        record = tx.run(
            "MATCH (:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk) RETURN collect(c.id) AS ids",
            doc_id=document_id
        ).single()
        chunk_ids = record["ids"] if record else []
        tx.run(
            '''
            MATCH (:Entity)-[r]->(:Entity)
            WHERE any(x IN r.chunk_ids WHERE x IN $ids)
            SET r.chunk_ids = [x IN r.chunk_ids WHERE NOT x IN $ids]
            ''',
            ids=chunk_ids
        )
        tx.run("MATCH (:Entity)-[r]->(:Entity) WHERE size(r.chunk_ids) = 0 DELETE r")
        tx.run(
            "MATCH (d:Document {id: $doc_id}) OPTIONAL MATCH (d)-[:CONTAINS]->(c:Chunk) DETACH DELETE c, d",
            doc_id=document_id
        )
        tx.run("MATCH (e:Entity) WHERE NOT (e)--() DELETE e")

    def merge_entities(self, old_key: str, keep_key: str):
        """Folds entity `old_key` into `keep_key`: its relationships and mentions move over, then it is deleted."""
        if old_key == keep_key:
            return
        with self.driver.session() as session:
            session.execute_write(self._merge_entities, old_key, keep_key)

    @staticmethod
    def _merge_entities(tx, old_key: str, keep_key: str):
        rels = tx.run(
            '''
            MATCH (old:Entity {normalized_name: $old})-[r]-(other)
            MATCH (keep:Entity {normalized_name: $keep})
            WHERE other <> keep
            RETURN type(r) AS type, startNode(r) = old AS outgoing, elementId(other) AS other, r.chunk_ids AS chunk_ids
            ''',
            old=old_key, keep=keep_key
        ).data()
        for rel in rels:
            # The type comes from the database itself (it was sanitized when it was written)
            pattern = "(keep)-[r:`{0}`]->(other)" if rel["outgoing"] else "(other)-[r:`{0}`]->(keep)"
            tx.run(
                f'''
                MATCH (keep:Entity {{normalized_name: $keep}})
                MATCH (other) WHERE elementId(other) = $other
                MERGE {pattern.format(rel["type"])}
                SET r.chunk_ids = CASE WHEN $chunk_ids IS NULL THEN r.chunk_ids
                                       WHEN r.chunk_ids IS NULL THEN $chunk_ids
                                       ELSE r.chunk_ids + [c IN $chunk_ids WHERE NOT c IN r.chunk_ids] END
                ''',
                keep=keep_key, other=rel["other"], chunk_ids=rel["chunk_ids"]
            )
        tx.run("MATCH (old:Entity {normalized_name: $old}) DETACH DELETE old", old=old_key)

    def reset(self):
        with self.driver.session() as session:
            session.run("MATCH (n) WHERE n:Document OR n:Chunk OR n:Entity DETACH DELETE n")

    # ------------------------------------------------------------------- reads

    @staticmethod
    def _to_fact(record) -> GraphFact:
        return GraphFact(
            source=record["source"], source_type=record["source_type"],
            relationship=record["relationship"],
            target=record["target"], target_type=record["target_type"],
            hop=record.get("hop", 1),
            chunk_ids=list(record["chunk_ids"] or [])
        )

    def entities(self) -> Dict[str, Dict[str, str]]:
        """All entities: normalized key -> {"name", "type"}."""
        with self.driver.session() as session:
            result = session.run("MATCH (e:Entity) RETURN e.normalized_name AS key, e.name AS name, e.type AS type")
            return {r["key"]: {"name": r["name"], "type": r["type"] or "Concept"} for r in result}

    def expand(self, seed_keys: List[str], depth: int, limit: int) -> List[GraphFact]:
        """
        Multi-hop expansion over entity-entity relationships (both directions).
        Every relationship on a path is returned with its true direction and its distance (hop)
        from the nearest seed entity.
        """
        if not seed_keys:
            return []
        depth = max(1, int(depth))  # variable-length bounds cannot be parameters
        with self.driver.session() as session:
            result = session.run(
                f'''
                MATCH (seed:Entity) WHERE seed.normalized_name IN $keys
                MATCH path = (seed)-[rels*1..{depth}]-(:Entity)
                WHERE all(n IN nodes(path) WHERE n:Entity)   // entity-entity edges only (no MENTIONS/CONTAINS)
                UNWIND range(0, size(rels) - 1) AS i
                WITH rels[i] AS r, i + 1 AS hop
                WITH r, min(hop) AS hop
                RETURN startNode(r).name AS source, startNode(r).type AS source_type,
                       type(r) AS relationship,
                       endNode(r).name AS target, endNode(r).type AS target_type,
                       r.chunk_ids AS chunk_ids, hop
                ORDER BY hop, source, relationship, target
                LIMIT $limit
                ''',
                keys=list(seed_keys),
                limit=int(limit)
            )
            return [self._to_fact(record) for record in result]

    def chunks_mentioning(self, keys: List[str]) -> Dict[str, List[str]]:
        """chunk id -> linked entity keys the chunk mentions."""
        if not keys:
            return {}
        with self.driver.session() as session:
            result = session.run(
                '''
                MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE e.normalized_name IN $keys
                RETURN c.id AS chunk_id, collect(DISTINCT e.normalized_name) AS keys
                ''',
                keys=list(keys)
            )
            return {r["chunk_id"]: list(r["keys"]) for r in result}

    def all_facts(self, limit: int = 500) -> List[GraphFact]:
        with self.driver.session() as session:
            result = session.run(
                '''
                MATCH (s:Entity)-[r]->(t:Entity)
                RETURN s.name AS source, s.type AS source_type, type(r) AS relationship,
                       t.name AS target, t.type AS target_type, r.chunk_ids AS chunk_ids, 0 AS hop
                LIMIT $limit
                ''',
                limit=int(limit)
            )
            return [self._to_fact(record) for record in result]

    def list_entities(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self.driver.session() as session:
            result = session.run(
                '''
                MATCH (e:Entity)
                OPTIONAL MATCH (e)-[r]-(:Entity)
                WITH e, count(r) AS degree
                OPTIONAL MATCH (c:Chunk)-[:MENTIONS]->(e)
                RETURN e.name AS name, e.type AS type, degree, count(c) AS mentions
                ORDER BY degree DESC, toLower(name)
                LIMIT $limit
                ''',
                limit=int(limit)
            )
            return [dict(r) for r in result]

    def stats(self) -> Dict[str, int]:
        with self.driver.session() as session:
            record = session.run(
                '''
                CALL { MATCH (d:Document) RETURN count(d) AS documents }
                CALL { MATCH (c:Chunk) RETURN count(c) AS chunks }
                CALL { MATCH (e:Entity) RETURN count(e) AS entities }
                CALL { MATCH (:Entity)-[r]->(:Entity) RETURN count(r) AS relationships }
                RETURN documents, chunks, entities, relationships
                '''
            ).single()
            return dict(record)
