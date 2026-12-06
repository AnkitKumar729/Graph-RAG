# Knowledge Graph Schema

The same model is used by Neo4j and by the embedded local graph.

## Nodes

1. **Document**: Represents a physical file.
   - Properties: `id` (content hash), `filename`
2. **Chunk**: Represents a text segment of a document.
   - Properties: `id`, `text`, `page_number`, `document_id`
3. **Entity**: Semantic concepts extracted from the text.
   - Label `:Entity` plus one type label: `Person`, `Organization`, `Product`, `Technology`, `Concept`, `Location`, `Event`
   - Properties: `normalized_name` (unique key), `name`, `type`

## Relationships

- `(Document)-[:CONTAINS]->(Chunk)`: Connects files to their pieces.
- `(Chunk)-[:MENTIONS]->(Entity)`: Connects text chunks to the semantic entities they discuss. This provides the crucial bridge between unstructured text and structured data.
- `(Entity)-[:<PREDICATE> {chunk_ids}]->(Entity)`: LLM-extracted, directed relationships (e.g. `REPORTS_TO`, `MANAGES`, `DESIGNED`, `USES`, `STORES_DATA_IN`). `chunk_ids` records every chunk that states the fact (provenance), so each graph fact can be traced back to its source text.

Predicates are sanitised to `A-Z0-9_`; the names `MENTIONS` and `CONTAINS` are reserved for the structure above.

## Example Cypher Queries

Which database does the application designed by Arjun Singh use?
```cypher
MATCH (:Person {normalized_name: 'arjun singh'})-[:DESIGNED]->(app:Entity)-[:STORES_DATA_IN|USES]->(db:Technology)
RETURN DISTINCT app.name, db.name
```

Two-hop neighbourhood of an entity (entity-to-entity edges only):
```cypher
MATCH path = (e:Entity {normalized_name: 'rahul sharma'})-[*1..2]-(:Entity)
WHERE all(n IN nodes(path) WHERE n:Entity)
RETURN path
```
