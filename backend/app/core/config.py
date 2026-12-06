from pathlib import Path
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The backend/ folder. Relative paths (.env, data folders) are resolved against it,
# so the API, the CLI and the tests work no matter which directory they are started from.
BACKEND_DIR = Path(__file__).resolve().parents[2]

# LLM_PROVIDER shortcuts: the endpoint and a default model for each provider
PROVIDERS = {
    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "qwen/qwen3.8-27b"},
    "ollama": {"base_url": "http://localhost:11434/v1", "model": "llama3.2:3b"},  # local model, no API key
}


class Settings(BaseSettings):
    API_V1_STR: str = "/api/v1"
    PROJECT_NAME: str = "GraphRAG"

    # LLM Settings (any OpenAI-compatible endpoint: OpenAI, Groq, Ollama, vLLM, ...)
    # LLM_PROVIDER="groq" or "ollama" fills in LLM_BASE_URL and LLM_MODEL when they are left empty.
    LLM_PROVIDER: str = ""
    LLM_API_KEY: str | None = None
    LLM_MODEL: str = ""
    LLM_BASE_URL: str | None = None
    LLM_MAX_RETRIES: int = 6  # automatic retries with back-off on rate limits (HTTP 429)
    LLM_TIMEOUT: float = 60.0
    # Seconds to keep between two LLM requests (0 = no wait). Free tiers count rejected requests too,
    # so spacing requests out (e.g. 11 s on Groq's free tier) is faster than retrying after rejections.
    LLM_MIN_INTERVAL: float = 0.0
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    # Extraction results are cached per chunk text + model; set to "" to disable
    EXTRACTION_CACHE_PATH: str = "./data/cache/extractions.jsonl"
    # Answers are cached per prompt as well (same question + same context -> same answer); "" disables
    ANSWER_CACHE_PATH: str = "./data/cache/answers.jsonl"

    # Knowledge-graph backend:
    #   "auto"  -> Neo4j when it is reachable, otherwise the embedded local graph
    #   "neo4j" -> Neo4j only (fail if it is not reachable)
    #   "local" -> embedded NetworkX graph persisted as JSON (no infrastructure needed)
    GRAPH_BACKEND: str = "auto"
    LOCAL_GRAPH_PATH: str = "./data/graph/knowledge_graph.json"

    # Neo4j Settings
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USERNAME: str = "neo4j"
    NEO4J_PASSWORD: str = "password"

    # Chroma Settings
    CHROMA_PATH: str = "./data/chroma"
    CHROMA_COLLECTION: str = "graphrag_chunks_v2"
    CHROMA_ENTITY_COLLECTION: str = "graphrag_entities"

    # Chunking. all-MiniLM-L6-v2 truncates its input at 256 word-pieces,
    # so chunks are kept below that to make sure the whole chunk is embedded.
    CHUNK_SIZE: int = 180     # words
    CHUNK_OVERLAP: int = 30   # words (whole sentences carried over)

    # Retrieval Settings
    VECTOR_TOP_K: int = 5          # chunks from semantic search
    GRAPH_MAX_DEPTH: int = 2       # hops explored from the entities found in the question
    GRAPH_MAX_FACTS: int = 30      # graph facts passed to the LLM (most relevant first)
    GRAPH_TOP_K: int = 3           # chunks pulled in through graph provenance (fused with RRF)
    CONTEXT_MAX_CHUNKS: int = 5    # chunks in the final context (same budget as vector-only mode)
    ENTITY_MATCH_THRESHOLD: float = 0.75  # cosine similarity for semantic entity linking

    # Answer quality (the defaults are the final version; the eval command switches them off for the comparison)
    FACT_RANKING: str = "chain"    # "chain": a fact that continues a relevant fact counts as relevant too
                                   # "similarity": each fact is scored on its own (first prototype)
    STRICT_PROMPT: bool = True     # the prompt forbids joining facts that the documents do not join
    ANSWER_CHECK: bool = True      # a second LLM call checks every claim of the answer against the context

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @model_validator(mode="after")
    def _apply_provider(self):
        preset = PROVIDERS.get(self.LLM_PROVIDER.strip().lower(), {})
        if not self.LLM_BASE_URL and preset:
            self.LLM_BASE_URL = preset["base_url"]
        if not self.LLM_MODEL:
            self.LLM_MODEL = preset.get("model", PROVIDERS["openai"]["model"])
        return self

    @property
    def is_local_llm(self) -> bool:
        """A model served on this machine (e.g. Ollama) needs no API key."""
        return any(host in (self.LLM_BASE_URL or "") for host in ("localhost", "127.0.0.1"))

    @property
    def llm_configured(self) -> bool:
        return bool(self.LLM_API_KEY) or self.is_local_llm

    def resolve_path(self, path: str) -> str:
        """Resolves a (possibly relative) data path against the backend folder."""
        p = Path(path)
        return str(p if p.is_absolute() else (BACKEND_DIR / p).resolve())


settings = Settings()
