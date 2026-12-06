import time
import threading
from openai import OpenAI
from app.core.config import settings

_lock = threading.Lock()
_last_request = 0.0


def wait_turn():
    """Keeps at least LLM_MIN_INTERVAL seconds between two LLM requests (a simple rate limiter)."""
    global _last_request
    if settings.LLM_MIN_INTERVAL <= 0:
        return
    with _lock:
        wait = _last_request + settings.LLM_MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()


def make_client() -> OpenAI:
    """OpenAI-compatible client for the configured provider (OpenAI, Groq, Ollama, ...)."""
    kwargs = {
        # Ollama ignores the key, but the client needs a non-empty value
        "api_key": settings.LLM_API_KEY or "not-needed",
        "max_retries": settings.LLM_MAX_RETRIES,
        "timeout": settings.LLM_TIMEOUT,
    }
    if settings.LLM_BASE_URL:
        kwargs["base_url"] = settings.LLM_BASE_URL
    return OpenAI(**kwargs)
