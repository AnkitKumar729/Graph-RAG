# GraphRAG Architecture

## Core Components

### 1. Ingestion Pipeline (`app/ingestion`, `app/services/ingestion.py`)
- **Loaders:** Parse raw bytes from PDF (per page), DOCX (paragraphs **and tables**), TXT and Markdown into `Document` objects. Every file gets a content-hash id, so re-uploading the same file is detected and skipped instead of creating duplicates.
- **Chunker:** Packs whole sentences into chunks of at most 180 words with a 30-word sentence overlap. The limit keeps every chunk inside the 256-token window of `all-MiniLM-L6-v2` (larger chunks would be silently truncated when embedded). Chunk ids are deterministic (`<doc>-p<page>-c<n>`), so writes are idempotent upserts.
- **Graph extraction:** One JSON-mode LLM call per chunk returns entities (7 fixed types) and directed `UPPER_SNAKE_CASE` relationships in a compact array format. The parser tolerates schema deviations and recovers complete triples from truncated output. Results are cached per chunk text, so re-ingesting costs no LLM calls.
- **Entity resolution:** names are normalised (`"The RMA Portal"` → `rma portal`) and relationship endpoints are matched to extracted entities (`"Priya"` → `"Priya Mehta"`). Two name rules then merge short forms into the full name, also across documents: (1) every word of the short name is in the longer one (`HRMS` → `HRMS Portal`, `Atlas` → `Project Atlas`); (2) a one-word name that another one-word name starts with, at least 5 letters (`Postgres` → `PostgreSQL`). A merge needs exactly one match of a compatible type; generic words (`Portal`, `Team`) never merge. If the short form was stored first, its node is folded into the full-name node (`merge_entities` in both stores). Every merge is printed by `ingest`.

### 2. Dual Storage
- **ChromaDB** (cosine space): chunk embeddings for semantic search, plus a second collection with entity-name embeddings used for semantic entity linking.
- **Knowledge graph**, behind one interface with two implementations:
  - `Neo4jGraphStore` (production / Docker): batched `UNWIND` writes in transactions, uniqueness constraints, provenance on every relationship.
  - `LocalGraphStore` (NetworkX, persisted as JSON): zero-infrastructure fallback that is selected automatically when Neo4j is not reachable (`GRAPH_BACKEND=auto`).

### 3. Hybrid Retrieval (`app/retrieval`)
When a user asks a question:
1. **Vector retrieval** embeds the question and finds the top-K chunks (cosine similarity).
2. **Entity linking** finds the graph entities the question is about — exact name mentions, first/last names of people, then semantic matches of question phrases against entity names (`"Postgres"` → `PostgreSQL`). No LLM call is needed.
3. **Graph expansion** follows relationships up to `GRAPH_MAX_DEPTH` hops from those entities (both directions, true edge direction kept). Facts are ranked by similarity to the question with a small per-hop penalty, plus (`FACT_RANKING=chain`) a **verb bonus** when the question uses the fact's verb or its opposite (*manages* ↔ `REPORTS_TO`) and a **chain bonus**: a hop-2 fact gets the average of its own score and the score of the hop-1 fact it continues from, and that fact is kept next to it. The best `GRAPH_MAX_FACTS` (30) are used.
4. **Provenance** — the chunks the retrieved facts were extracted from are ranked and fused with the vector ranking using **Reciprocal Rank Fusion**; the chunk budget is the same as in vector-only mode.
5. The LLM receives numbered graph facts `[F1..]` and excerpts `[S1..]`, is told to chain facts for multi-hop questions, cite what it used, and to say so when the answer is not in the context. With `STRICT_PROMPT=true` it may only join facts when every link is stated (a property of a whole is not a property of its part).
6. **Answer check** (`ANSWER_CHECK=true`): a second LLM call gets the same context and the answer and returns `{"supported", "problem", "fixed_answer"}`; an unsupported answer is replaced by the fixed one and the original is kept in `response.check`. Answers that already say "not found" are not checked.

`POST /api/v1/chat/stream` runs the same pipeline as Server-Sent Events: `context` (sources, facts, graph) first, then `token` events while the model writes, then `done` with the checked answer.

The response contains the answer, the answer-check result, sources (tagged `vector`, `graph` or `vector+graph`), the linked entities, the facts, a Cytoscape subgraph of the reasoning path and per-stage timings. `mode="vector"` runs the same pipeline without the graph as a baseline for evaluation.
