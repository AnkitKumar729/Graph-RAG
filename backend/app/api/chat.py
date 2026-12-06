import json
import logging
from typing import Literal
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.schemas.chat import ChatRequest, ChatResponse
from app.generation.llm import LLMError
from app.services.dependencies import get_hybrid_service

logger = logging.getLogger(__name__)

router = APIRouter()

def _answer(query: str, mode: str) -> ChatResponse:
    try:
        return get_hybrid_service().answer_question(query.strip(), mode=mode)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.exception("Chat request failed")
        raise HTTPException(status_code=500, detail=f"Chat request failed: {e}")

@router.post("/hybrid", response_model=ChatResponse)
def chat_hybrid(request: ChatRequest):
    """Answers a query using both Vector and Graph retrieval."""
    return _answer(request.query, "hybrid")

@router.post("/vector", response_model=ChatResponse)
def chat_vector(request: ChatRequest):
    """Baseline: answers a query using vector retrieval only (for comparison)."""
    return _answer(request.query, "vector")

@router.post("/stream")
def chat_stream(request: ChatRequest, mode: Literal["hybrid", "vector"] = "hybrid"):
    """
    Streams the answer while the model writes it, as Server-Sent Events (one JSON object per `data:` line):
    `context` (sources, graph facts and reasoning graph), `token` (a piece of the answer),
    `done` (the final response, after the answer check) or `error`.
    """
    def events():
        try:
            for event in get_hybrid_service().stream_answer(request.query.strip(), mode=mode):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            logger.exception("Streaming chat request failed")
            message = str(e) if isinstance(e, LLMError) else f"Chat request failed: {e}"
            yield f"data: {json.dumps({'type': 'error', 'message': message})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
