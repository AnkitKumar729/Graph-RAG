# GraphRAG: answering questions by connecting facts

**Ankit Kumar · SAP ID 500120442 · CSDS4004P Generative AI, final project**

Normal RAG (vector search) finds text that *looks like* the question, so it fails when the answer needs two facts from two different files. This project stores every fact as a link in a knowledge graph, walks from the names in the question to the answer, and merges that with normal search. On 66 test questions it answered **31 of 33 multi-step questions** (normal RAG: 18) and **63 of 66 overall** (normal RAG: 50).

## GraphRAG in 24 seconds, with a simple example

![Simple example: "Riya's brother is Aman" (File 1) and "Aman studies at IIT Delhi" (File 2). Normal search finds only File 1; GraphRAG walks Riya to Aman to IIT Delhi and answers.](media/graphrag_simple_example.gif)

Two facts sit in two different files. Normal search keeps only the text that looks like the question, so it finds File 1 and misses File 2. GraphRAG stores each fact as a link and walks Riya → Aman → IIT Delhi, then answers with both files cited. The animation plays by itself and has no sound. Download the MP4: [media/graphrag_simple_example.mp4](media/graphrag_simple_example.mp4?raw=true)

## Presentation

[GraphRAG_Presentation_Ankit_Kumar_500120442.pptx](presentation/GraphRAG_Presentation_Ankit_Kumar_500120442.pptx?raw=true) (17 slides, click to download). Each slide has a yellow "what this slide shows" note, and the speaker notes explain every slide in full. The animations start by themselves in slideshow mode.

## The working app

| | |
|---|---|
| ![App home with the full knowledge graph](screenshots/01_App_Home_Full_Knowledge_Graph.png) | ![Normal search cannot answer](screenshots/02_Problem_Normal_Search_Cannot_Answer.png) |
| **1.** App home: chat on the left, the knowledge graph built from the 8 documents | **2.** Problem: normal (vector) search cannot answer "Which web framework is used by the portal that the QA Team uses?" |
| ![GraphRAG answers Django](screenshots/03_Solution_GraphRAG_Answers_Django.png) | ![Trap question not fooled](screenshots/04_Trap_Question_Not_Fooled.png) |
| **3.** Fix: GraphRAG answers Django and cites the two facts it joined | **4.** A trap question: GraphRAG says the documents do not contain the answer instead of joining two unrelated facts |
| ![Evaluation results](screenshots/05_Evaluation_Results_66_Questions.png) | ![48 tests passing](screenshots/06_All_48_Tests_Passing.png) |
| **5.** Evaluation on 66 questions: normal RAG vs my prototype vs the final version | **6.** All 48 automated tests pass |
| ![Document ingestion](screenshots/07_Document_Ingestion_Facts_Extracted.png) | ![API docs](screenshots/08_Backend_API_Docs.png) |
| **7.** Adding the documents: chunks, entities and facts extracted | **8.** The backend REST API (FastAPI docs page) |

## What is in this repository

| Folder | What it holds |
|---|---|
| `backend/` | Python + FastAPI: ingestion, knowledge graph, hybrid retrieval, answer generation, CLI, 48 tests; `eval/` holds the 66-question benchmark and the final results |
| `frontend/` | React + Cytoscape.js web page (chat, reasoning graph, full graph) |
| `data/documents/` | The 8 documents the system answers from (6 about a made-up company "TechNova", 2 distractors) |
| `docs/` | Architecture, graph schema and evaluation method |
| `presentation/`, `media/`, `screenshots/` | The slides, the simple-example video and the screenshots above |

No API key is stored in this repository. To run it, copy `backend/.env.example` to `backend/.env` and put your own key in `LLM_API_KEY` (or use `LLM_PROVIDER="ollama"` to run a local model with no key). `.env` is listed in `.gitignore`, so it is never uploaded.

---

# Technical details

## Problem Statement
Standard Vector Retrieval-Augmented Generation (RAG) is excellent at retrieving semantically similar text but struggles with multi-hop reasoning, complex relationship traversal, and holistic dataset understanding. When the facts needed for an answer live in different chunks (or different documents), top-k similarity search often retrieves only one of them.

## Abstract
This project implements a Hybrid GraphRAG system that combines the semantic search capabilities of ChromaDB (Vector Database) with the structured relationship traversal of a Knowledge Graph (Neo4j, or an embedded NetworkX graph when Neo4j is not available). It extracts entities and relationships from uploaded documents using Large Language Models (LLMs), links every question to graph entities, follows their relationships across documents, and generates answers that cite both graph facts and source passages.

## Architecture
```mermaid
flowchart TD
    A[Documents] --> B[Loader + content hash]
    B --> C[Sentence-aware chunking]
    C --> D[Embeddings]
    C --> E[LLM entity & relationship extraction]
    E --> R[Entity resolution: Postgres = PostgreSQL]
    D --> F[Chroma vector DB]
    R --> G[Knowledge graph: Neo4j or NetworkX]

    H[User question] --> V[Vector search]
    H --> L[Entity linking]
    L --> M[Multi-hop graph expansion + chain fact ranking]
    V --> F
    L --> F
    M --> G
    V --> J[Reciprocal Rank Fusion]
    M --> J
    J --> K[LLM, streamed]
    K --> Q[Answer check: second LLM call]
    Q --> O[Answer + citations + reasoning subgraph]
```
Details: [docs/architecture.md](docs/architecture.md) · graph model: [docs/graph-schema.md](docs/graph-schema.md) · evaluation: [docs/evaluation.md](docs/evaluation.md)

## Features
- Multi-format ingestion (PDF, TXT, DOCX including tables, Markdown) with duplicate detection
- Sentence-aware chunking sized to the embedding model's 256-token window
- LLM-powered entity & relationship extraction (JSON mode, tolerant parser, per-chunk cache)
- Entity resolution with two simple name rules ("Postgres" → PostgreSQL, "Atlas" → Project Atlas), also across documents; every merge is printed
- Two graph backends behind one interface: **Neo4j** (Docker) and an **embedded NetworkX graph** (no setup) – selected automatically
- Hybrid retrieval: entity linking → multi-hop traversal → fact ranking with a verb bonus and a chain bonus → provenance chunks, fused with vector search (RRF)
- Grounded answers with `[F#]` fact and `[S#]` source citations; says so when the documents do not contain the answer
- Faithfulness: a strict prompt rule plus an answer check (second LLM call) that removes claims the context does not support
- Streaming answers (Server-Sent Events) in the API and the web page
- One-line provider switch: `LLM_PROVIDER="groq" | "openai" | "ollama"` (local model, no API key)
- Vector-only baseline mode + evaluation harness (66 questions, distractor documents, trap questions) and a retrieval-only check that needs no LLM
- React / Cytoscape.js UI: chat, reasoning subgraph with the cited path highlighted, full graph, entity explorer
- Rich CLI (`ingest`, `ask`, `evaluate`, ...), unit tests, Docker Compose

## Quick start (no Docker needed)
```bash
# 1. Backend
cd backend
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # LLM_PROVIDER="groq" + LLM_API_KEY, or LLM_PROVIDER="ollama" (no key)

python -m app.cli ingest ../data/documents      # build the vector index + knowledge graph
python -m app.cli ask "Who manages the person who designed the RMA Portal AI search feature?"
uvicorn app.main:app --port 8000                # REST API, docs at http://localhost:8000/docs

# 2. Frontend (second terminal)
cd frontend
npm install
npm run dev                                     # http://localhost:3000
```
Without Neo4j running, the system uses the embedded graph stored in `backend/data/graph/`. To use Neo4j locally, start it and set `NEO4J_URI` / `NEO4J_PASSWORD` in `backend/.env`.

### Docker Compose (with Neo4j)
```bash
docker-compose up --build
```
Frontend at `http://localhost:3000`, API at `http://localhost:8000/docs`, Neo4j Browser at `http://localhost:7474` (neo4j / graphrag_password). The LLM settings are read from `backend/.env`.

## Command-line interface
Run from `backend/`:

| Command | What it does |
|---|---|
| `python -m app.cli status` | configuration, graph backend and corpus statistics |
| `python -m app.cli ingest <files or folders> [--force]` | ingest documents (skips unchanged files) |
| `python -m app.cli ask "<question>" [--mode hybrid\|vector\|compare] [--top-k K]` | answer a question and show linked entities, graph facts, sources and timings |
| `python -m app.cli entities` / `neighbors "<entity>"` | inspect the knowledge graph |
| `python -m app.cli evaluate [--top-k K] [--systems vector,hybrid-v1,hybrid]` | Vector RAG vs the GraphRAG prototype vs the final GraphRAG on `eval/technova_extended.json` (66 questions) |
| `python -m app.cli retrieval [--top-k K] [--details]` | retrieval-only check, no LLM calls: is the answer in the context, is the needed chain among the first N facts |
| `python -m app.cli reset --yes` | delete all ingested data |

Add `--save-svg FILE` to any command to save its output as a terminal screenshot.

## REST API
| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/documents/upload` | upload and ingest a file of up to 20 MB (`?force=true` to re-process) |
| GET | `/api/v1/documents` | ingested documents |
| DELETE | `/api/v1/documents/{document_id}` | remove a document from both stores |
| POST | `/api/v1/chat/hybrid` | answer with vector + graph retrieval |
| POST | `/api/v1/chat/vector` | baseline: vector retrieval only |
| POST | `/api/v1/chat/stream?mode=hybrid\|vector` | the answer as Server-Sent Events (`context`, `token`…, `done`) |
| GET | `/api/v1/graph/stats`, `/graph/entities`, `/graph/full`, `/graph/subgraph/{entity}` | graph statistics and Cytoscape elements |
| GET | `/api/v1/status`, `/health` | component status |

## Configuration (`backend/.env`)
| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | – | shortcut: `groq`, `openai` or `ollama` fills in the URL and a default model |
| `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL` | – , `gpt-4o`, OpenAI | any OpenAI-compatible LLM (override the shortcut) |
| `LLM_MIN_INTERVAL` | 0 | seconds between LLM requests (use ~11 for long runs on Groq's free tier) |
| `FACT_RANKING` | `chain` | `chain` (verb + chain bonus) or `similarity` (prototype) |
| `STRICT_PROMPT` / `ANSWER_CHECK` | true / true | faithfulness rule in the prompt / second LLM call that checks the answer |
| `GRAPH_BACKEND` | `auto` | `auto` (Neo4j if reachable, else local), `neo4j`, `local` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 180 / 30 words | chunking |
| `VECTOR_TOP_K` | 5 | chunks from vector search (same chunk budget in both modes) |
| `GRAPH_MAX_DEPTH` / `GRAPH_MAX_FACTS` | 2 / 30 | graph traversal depth and number of facts in the prompt |

## Evaluation
`python -m app.cli evaluate --top-k 2` compares three systems on `backend/eval/technova_extended.json`: 66 questions over 8 documents (6 TechNova files plus 2 distractors). There are 19 direct, 33 multi-hop and 14 unanswerable questions, 11 of them traps that look answerable by joining facts that should not be joined. `python -m app.cli retrieval` checks retrieval without any LLM calls.

Results with `qwen/qwen3.8-27b` via Groq and the top-2 chunks:

| | Vector RAG | GraphRAG v1 (prototype) | GraphRAG final |
|---|---|---|---|
| Direct (19) | 18 | 19 | 19 |
| Multi-hop (33) | 18 | 28 | **31** |
| Traps (11) | **11** | 8 | 10 |
| **Overall (66)** | 50 | 57 | **63** |
| Multi-hop chain in the first 10 facts (no LLM) | – | 13/33 | **26/33** |

The graph makes multi-step answers possible but also invites wrong joins (the prototype fell for 3 traps); the strict prompt brings that back to 1. See [docs/evaluation.md](docs/evaluation.md).

## Tests
```bash
cd backend && python -m pytest -q      # 48 tests
```

## Future Improvements
- A public multi-hop benchmark (HotpotQA, MuSiQue) and an LLM judge next to the keyword scoring
- Letting the model choose which links to follow (Think-on-Graph) or Personalized PageRank (HippoRAG) to reach 3-hop facts without noise
- Embedding-based entity resolution (the name rules would merge "React" into "React Native")
- Checking each extracted fact against its chunk (one extraction error was found by hand)
- Testing the Neo4j entity merge (only the NetworkX store was tested in the final round)
