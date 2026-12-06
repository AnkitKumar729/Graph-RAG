# Evaluation Methodology

To evaluate this Hybrid GraphRAG system against a baseline Vector RAG, the same pipeline is run in two modes with the **same chunk budget**: `vector` (semantic search only) and `hybrid` (semantic search + knowledge-graph facts + graph-linked chunks, fused with Reciprocal Rank Fusion).

## Question Categories
1. **Semantic / direct:** "What is X?" (Vector RAG should perform well).
2. **Relationship:** "Who founded X?" (GraphRAG should perform well).
3. **Multi-hop:** "What is the primary product of the company founded by John Doe?" (GraphRAG excels here).
4. **Cross-document:** Synthesizing facts across multiple files.
5. **Unanswerable:** "What is the capital of Mars?" (System should correctly state lack of context).

## Metrics
- **Context Relevance:** Does the retrieved context contain the answer?
- **Answer Correctness:** Is the generated answer factually correct based on the context?
- **Hallucination Rate:** How often does the model invent facts?
- **Latency:** Time taken to retrieve and generate.

## Final benchmark (`backend/eval/technova_extended.json`)
66 questions over the 8 files in `data/documents/`:
- **19 direct** questions.
- **33 multi-hop** questions. Each one lists the chain of facts it needs (`path`, as entity pairs) for the LLM-free fact-ranking check.
- **14 unanswerable** questions, 11 of them `trap`s. A trap looks answerable if two facts are joined that should not be (e.g. "Which cloud provider hosts the QMS Portal?": only the Supplier Portal and BlueOrbit's Returns Hub have one).

Two of the files are distractors: another company with similar products and a named CEO, and a general article about the same technologies. The 21 questions of the course demo document are included unchanged (`"set": "original"`).

```bash
cd backend
python -m app.cli retrieval --top-k 2 --details                    # no LLM: answer in context? chain in first N facts?
LLM_MIN_INTERVAL=11 python -m app.cli evaluate --top-k 2            # Vector RAG vs GraphRAG v1 vs GraphRAG final
```
`evaluate` runs three systems: `vector` (baseline), `hybrid-v1` (the prototype: similarity ranking, basic prompt, no check) and `hybrid` (final: chain ranking, strict prompt, answer check). It also records the final answer before the check. Scoring: answerable questions need every expected keyword in the answer; unanswerable ones must say the documents do not contain the answer. Results are saved in `backend/eval/results/`.

## Results (qwen/qwen3.8-27b via Groq, top-2 chunks, local graph)
| | Vector RAG | GraphRAG v1 | GraphRAG final |
|---|---|---|---|
| Direct (19) | 18 | 19 | 19 |
| Multi-hop (33) | 18 | 28 | **31** |
| Unanswerable (14) | 14 | 10 | 13 |
| of which traps (11) | 11 | 8 | 10 |
| **Overall (66)** | 50 | 57 | **63** |
| Answer anywhere in the context, multi-hop, top-2 (no LLM) | 23/33 | 31/33 | 32/33 |
| Whole chain in the first 5 / 10 / 30 facts (no LLM) | – | 6 / 13 / 23 | **20 / 26 / 29** |

- On answerable questions every miss was an honest "I could not find this information".
- Vector RAG is safest on traps (it rarely sees two facts to join). The prototype fell for 3 traps (U3, U6, U10); the strict prompt brought the final version down to 1 (U10). U10 comes from an extraction error ("TechNova Data Platform -MONITORED_WITH-> Grafana", while the text says the *portals* are monitored), which the answer check cannot see.
- The answer check changed only M9 (it removed an unstated "backend engineer") and never made a correct answer wrong; on this data it gave no measurable gain.
- Both failures of the final version (M23, M25) are 3-hop chains whose last fact is beyond the 2-hop walk.
- Groq's free tier allows 200,000 tokens/day, so the run took two days (run it with `LLM_MIN_INTERVAL=11`).

## Limitations
66 questions over 8 short documents that I wrote myself show the mechanism, not production accuracy. Other limits: keyword scoring, one run at temperature 0, and one extraction error found by hand. A public multi-hop benchmark and an LLM judge with hand-checked samples are the next step.
