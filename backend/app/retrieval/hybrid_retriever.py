import time
import logging
from collections import defaultdict
from typing import Any, Dict, Iterator, List, Optional, Tuple
from app.core.config import settings
from app.vector_store.chroma_store import ChromaVectorStore
from app.retrieval.graph_retriever import GraphRetriever, GraphContext
from app.generation.llm import LLMService
from app.graph.visualization import facts_to_elements
from app.schemas.chat import ChatResponse, Source
from app.schemas.graph import GraphFact

logger = logging.getLogger(__name__)

RRF_K = 60  # standard Reciprocal Rank Fusion constant
NO_DOCUMENTS = "No documents have been ingested yet — upload a document first."

class HybridRAGService:
    """
    Combines Vector Retrieval and Knowledge Graph Retrieval for enhanced generation.

    mode="hybrid": vector chunks + graph facts + chunks reached through the graph (fused with RRF)
    mode="vector": plain vector RAG baseline, used to measure what the graph adds
    """
    def __init__(self, vector_store: ChromaVectorStore, graph_retriever: GraphRetriever, llm: LLMService):
        self.vector_store = vector_store
        self.graph_retriever = graph_retriever
        self.llm = llm

    def answer_question(self, query: str, mode: str = "hybrid") -> ChatResponse:
        started = time.perf_counter()
        response, context = self._retrieve(query, mode)

        # 4. Generate Answer
        if context is None:
            response.answer = NO_DOCUMENTS
        else:
            t = time.perf_counter()
            response.answer = self.llm.generate_answer(query, context)
            response.timings["generation_ms"] = _ms(t)
            self._check(query, context, response)
        return self._finish(response, started)

    def stream_answer(self, query: str, mode: str = "hybrid") -> Iterator[Dict[str, Any]]:
        """
        Same pipeline as answer_question, as a series of events for the streaming API:
        "context" (sources, facts and graph, before the answer exists), one "token" per piece of the
        answer while the model writes it, and "done" with the final response (after the answer check).
        """
        started = time.perf_counter()
        response, context = self._retrieve(query, mode)
        yield {"type": "context", "response": response.model_dump()}

        if context is None:
            response.answer = NO_DOCUMENTS
        else:
            t = time.perf_counter()
            pieces = []
            for piece in self.llm.stream_answer(query, context):
                pieces.append(piece)
                yield {"type": "token", "text": piece}
            response.answer = "".join(pieces).strip()
            response.timings["generation_ms"] = _ms(t)
            self._check(query, context, response)
        yield {"type": "done", "response": self._finish(response, started).model_dump()}

    def _retrieve(self, query: str, mode: str) -> Tuple[ChatResponse, Optional[str]]:
        """Steps 1-3: vector search, graph search and the combined context (None when nothing is ingested)."""
        timings: Dict[str, float] = {}

        # 1. Vector Retrieval
        t = time.perf_counter()
        vector_results = self.vector_store.search(query)
        timings["vector_retrieval_ms"] = _ms(t)

        # 2. Graph Retrieval
        graph = GraphContext()
        if mode == "hybrid":
            t = time.perf_counter()
            graph = self.graph_retriever.retrieve(query)
            timings["graph_retrieval_ms"] = _ms(t)

        # 3. Combine Context
        chunks = self._fuse(vector_results, graph.chunk_ids)
        facts = [fact.model_copy(update={"label": f"F{i}"}) for i, fact in enumerate(graph.facts, start=1)]
        for i, chunk in enumerate(chunks, start=1):
            chunk["label"] = f"S{i}"

        sources = [
            Source(
                document=chunk["metadata"].get("filename", "Unknown"),
                page=chunk["metadata"].get("page_number"),
                chunk_id=chunk["chunk_id"],
                label=chunk["label"],
                retrieval=chunk["retrieval"],
                score=chunk.get("score"),
                snippet=chunk["text"][:300]
            )
            for chunk in chunks
        ]
        response = ChatResponse(
            answer="",
            sources=sources,
            mode=mode,
            entities=[info["name"] for info in graph.entities.values()],
            graph_facts=facts,
            graph=facts_to_elements(facts, graph.entities),
            timings=timings
        )
        context = self._build_context(chunks, facts) if chunks or facts else None
        return response, context

    def _check(self, query: str, context: str, response: ChatResponse):
        """Optional second LLM call: removes claims that the context does not support."""
        if not settings.ANSWER_CHECK:
            return
        t = time.perf_counter()
        check = self.llm.check_answer(query, context, response.answer)
        if check is None:
            return
        response.timings["check_ms"] = _ms(t)
        response.check = check
        if not check.supported:
            response.answer = check.fixed_answer

    @staticmethod
    def _finish(response: ChatResponse, started: float) -> ChatResponse:
        response.timings["total_ms"] = _ms(started)
        logger.info("[%s] %d chunks, %d facts, %.0f ms", response.mode, len(response.sources),
                    len(response.graph_facts), response.timings["total_ms"])
        return response

    def _fuse(self, vector_results: List[Dict[str, Any]], graph_chunk_ids: List[str]) -> List[Dict[str, Any]]:
        """Reciprocal Rank Fusion of the vector ranking and the graph (provenance) ranking."""
        scores: Dict[str, float] = defaultdict(float)
        origins: Dict[str, set] = defaultdict(set)
        chunks: Dict[str, Dict[str, Any]] = {}

        for rank, result in enumerate(vector_results, start=1):
            scores[result["chunk_id"]] += 1.0 / (RRF_K + rank)
            origins[result["chunk_id"]].add("vector")
            chunks[result["chunk_id"]] = dict(result)

        for rank, chunk_id in enumerate(graph_chunk_ids[:settings.GRAPH_TOP_K], start=1):
            scores[chunk_id] += 1.0 / (RRF_K + rank)
            origins[chunk_id].add("graph")

        missing = [chunk_id for chunk_id in scores if chunk_id not in chunks]
        chunks.update(self.vector_store.get_chunks(missing))

        ranked = sorted((c for c in scores if c in chunks), key=lambda c: scores[c], reverse=True)
        fused = []
        for chunk_id in ranked[:settings.CONTEXT_MAX_CHUNKS]:
            chunk = chunks[chunk_id]
            chunk["retrieval"] = "+".join(o for o in ("vector", "graph") if o in origins[chunk_id])
            fused.append(chunk)
        return fused

    @staticmethod
    def _build_context(chunks: List[Dict[str, Any]], facts: List[GraphFact]) -> str:
        parts = []
        if facts:
            parts.append("KNOWLEDGE GRAPH FACTS (subject -[RELATION]-> object):")
            parts.extend(f"[{fact.label}] {fact.as_text()}" for fact in facts)
            parts.append("")
        parts.append("DOCUMENT EXCERPTS:")
        for chunk in chunks:
            meta = chunk["metadata"]
            where = meta.get("filename", "Unknown")
            if meta.get("page_number"):
                where += f", page {meta['page_number']}"
            parts.append(f"[{chunk['label']}] ({where})\n{chunk['text']}\n")
        return "\n".join(parts)


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)
