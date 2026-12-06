import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.core.config import settings
from app.api import documents, chat, graph
from app.services.dependencies import (
    get_embedder, get_graph_store, get_hybrid_service, get_ingestion_service, system_status
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s - %(message)s")
logger = logging.getLogger("graphrag")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up the embedding model, vector store and graph store once at startup,
    # so the first user request is not slowed down by model loading.
    get_hybrid_service()
    get_ingestion_service()
    get_embedder().embed_text("warm-up")  # first encode call initialises the model on the device
    status = system_status()
    logger.info("Ready | LLM: %s (%s) | graph: %s | %d documents, %d chunks, %d entities, %d relationships",
                status["llm"]["model"], "configured" if status["llm"]["configured"] else "MOCK - no API key",
                status["graph_backend"], status["documents"], status["chunks"],
                status["entities"], status["relationships"])
    yield
    get_graph_store().close()

app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    docs_url="/docs",
    lifespan=lifespan
)

# No CORS on purpose: the web page reaches the API through the Vite proxy (same origin),
# and the API has no login, so no other website may read from it.

# Include routers
app.include_router(documents.router, prefix=f"{settings.API_V1_STR}/documents", tags=["documents"])
app.include_router(chat.router, prefix=f"{settings.API_V1_STR}/chat", tags=["chat"])
app.include_router(graph.router, prefix=f"{settings.API_V1_STR}/graph", tags=["graph"])

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get(f"{settings.API_V1_STR}/status")
def status():
    """Component status and corpus statistics (LLM, graph backend, counts)."""
    return system_status()
