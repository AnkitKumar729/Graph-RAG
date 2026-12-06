"""
Shared service instances — initialized lazily on first access to avoid
blocking at import time (especially the sentence-transformers model download).
"""
import logging
from functools import lru_cache
from app.core.config import settings
from app.embeddings.embedder import EmbeddingService
from app.vector_store.chroma_store import ChromaVectorStore
from app.graph.neo4j_client import Neo4jGraphStore
from app.graph.local_graph import LocalGraphStore
from app.graph.entity_extractor import GraphExtractor
from app.graph.graph_builder import GraphBuilder
from app.retrieval.graph_retriever import GraphRetriever
from app.retrieval.hybrid_retriever import HybridRAGService
from app.generation.llm import LLMService
from app.ingestion.chunker import TextChunker
from app.services.ingestion import IngestionService

logger = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def get_embedder() -> EmbeddingService:
    return EmbeddingService()

@lru_cache(maxsize=1)
def get_vector_store() -> ChromaVectorStore:
    return ChromaVectorStore(get_embedder())

@lru_cache(maxsize=1)
def get_graph_store():
    """
    Neo4j when it is reachable (GRAPH_BACKEND=auto|neo4j), otherwise the embedded local graph,
    so the system also runs on a laptop without Docker.
    """
    backend = settings.GRAPH_BACKEND.lower()
    if backend in ("auto", "neo4j"):
        try:
            store = Neo4jGraphStore()
            logger.info("Knowledge graph backend: Neo4j at %s", settings.NEO4J_URI)
            return store
        except Exception as e:
            if backend == "neo4j":
                raise RuntimeError(f"Neo4j is not reachable at {settings.NEO4J_URI}: {e}") from e
            logger.warning("Neo4j not reachable at %s (%s) - using the embedded local graph instead.",
                           settings.NEO4J_URI, type(e).__name__)
    path = settings.resolve_path(settings.LOCAL_GRAPH_PATH)
    logger.info("Knowledge graph backend: local graph (%s)", path)
    return LocalGraphStore(path)

@lru_cache(maxsize=1)
def get_extractor() -> GraphExtractor:
    return GraphExtractor()

@lru_cache(maxsize=1)
def get_graph_builder() -> GraphBuilder:
    return GraphBuilder(get_graph_store(), get_extractor())

@lru_cache(maxsize=1)
def get_graph_retriever() -> GraphRetriever:
    return GraphRetriever(get_graph_store(), get_vector_store())

@lru_cache(maxsize=1)
def get_llm() -> LLMService:
    return LLMService()

@lru_cache(maxsize=1)
def get_hybrid_service() -> HybridRAGService:
    return HybridRAGService(get_vector_store(), get_graph_retriever(), get_llm())

@lru_cache(maxsize=1)
def get_chunker() -> TextChunker:
    return TextChunker()

@lru_cache(maxsize=1)
def get_ingestion_service() -> IngestionService:
    return IngestionService(get_chunker(), get_vector_store(), get_graph_builder())

def system_status() -> dict:
    """Component status and corpus statistics (used by /health, the UI header and the CLI)."""
    graph_store = get_graph_store()
    vector_store = get_vector_store()
    graph_stats = graph_store.stats()
    return {
        "llm": {"configured": settings.llm_configured, "model": settings.LLM_MODEL,
                "provider": settings.LLM_BASE_URL or "https://api.openai.com/v1", "local": settings.is_local_llm},
        "answering": {"fact_ranking": settings.FACT_RANKING, "strict_prompt": settings.STRICT_PROMPT,
                      "answer_check": settings.ANSWER_CHECK},
        "embedding_model": settings.EMBEDDING_MODEL,
        "graph_backend": graph_store.backend,
        "documents": len(vector_store.list_documents()),
        "chunks": vector_store.count(),
        "entities": graph_stats["entities"],
        "relationships": graph_stats["relationships"],
    }
