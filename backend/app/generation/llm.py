import re
import json
import hashlib
import logging
from typing import Iterator, Optional, Tuple
from openai import APIError
from app.core.cache import JsonlCache
from app.core.config import settings
from app.core.llm_client import make_client, wait_turn
from app.graph.entity_extractor import strip_reasoning
from app.schemas.chat import AnswerCheck

logger = logging.getLogger(__name__)

NOT_FOUND = "I could not find this information in the uploaded documents."

# The prompt of the first prototype
BASIC_PROMPT = (
    "You are GraphRAG, an assistant that answers questions strictly from the supplied context.\n"
    "The context may contain KNOWLEDGE GRAPH FACTS (relationships extracted from the documents, written as "
    "subject -[RELATION]-> object) and DOCUMENT EXCERPTS retrieved from the documents.\n"
    "Rules:\n"
    "1. Use only the context. If it does not contain the answer, reply: "
    f"\"{NOT_FOUND}\"\n"
    "2. For questions that need several steps, connect the facts step by step (A -> B -> C) and briefly show the chain.\n"
    "3. Cite the facts and excerpts you used in square brackets, e.g. [F2] or [S1].\n"
    "4. Be concise (at most 4 sentences). Do not invent information. Do not hallucinate."
)

# Final version: the same rules plus one that forbids joining facts the documents do not join.
# (In the prototype the graph version answered "the analytics module is part of the HRMS Portal and the
# HRMS Portal uses PostgreSQL, so the module uses PostgreSQL for analytics" - which the documents never say.)
STRICT_PROMPT = BASIC_PROMPT + (
    "\n5. Join facts only when the context states every link of the chain. Something true of a whole system "
    "(for example a portal or a company) is not automatically true of one of its parts, features or uses, and a "
    "fact about one product, person or company is not true of another one. If a link is missing, say that the "
    "documents do not state it."
)

CHECK_PROMPT = (
    "You are a careful fact checker for a question-answering system. You get the CONTEXT an answer was written "
    "from, the QUESTION and the ANSWER. Check every claim in the ANSWER against the CONTEXT.\n"
    "- A claim is supported if the context states it, directly or through a chain of facts in which every link is stated.\n"
    "- A claim is NOT supported if it is a guess: for example something true of a whole system (a portal, a company) "
    "given to one of its parts, features or uses, or a fact about one product, person or company given to another one.\n"
    "Return ONLY a JSON object: {\"supported\": true or false, \"problem\": \"<one short sentence naming the "
    "unsupported claim, empty if supported>\", \"fixed_answer\": \"<the answer without the unsupported claims, "
    "keeping the citations; if nothing supported is left, say that the documents do not contain this information>\"}"
)

# Answers that say the documents do not contain the information
REFUSAL = re.compile(
    r"could(?:n't| not) find|not (?:available|mentioned|specified|provided|stated|found|included|given|named)"
    r"|do(?:es)?(?:n't| not) (?:mention|specify|say|state|contain|provide|include|indicate|name)"
    r"|no (?:information|mention|data|details)|cannot (?:determine|find|answer)|unknown",
    re.IGNORECASE
)


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL.search(answer or ""))


class LLMError(Exception):
    """Raised when the LLM provider returns an error (bad key, unknown model, rate limit exhausted...)."""


def _visible(text: str) -> str:
    """The part of a streamed reply that can be shown: reasoning blocks removed, an unfinished one held back."""
    text = strip_reasoning(text)
    start = text.find("<think>")
    return text if start == -1 else text[:start].rstrip()


def _pieces(text: str) -> Iterator[str]:
    """Splits a ready answer into word-sized pieces, so cached and mock answers stream like live ones."""
    yield from re.findall(r"\S+\s*|\s+", text)


class LLMService:
    """
    Handles interactions with the LLM (OpenAI or compatible).
    """
    def __init__(self):
        self.client = make_client()
        self.model = settings.LLM_MODEL
        self.cache = JsonlCache(settings.resolve_path(settings.ANSWER_CACHE_PATH)) \
            if settings.ANSWER_CACHE_PATH else None

    @property
    def configured(self) -> bool:
        return settings.llm_configured

    # ---------------------------------------------------------------- helpers

    def _cache_key(self, system: str, user: str, max_tokens: int) -> str:
        return hashlib.sha256(f"{self.model}\n{max_tokens}\n{system}\n{user}".encode("utf-8")).hexdigest()

    def _complete(self, system: str, user: str, max_tokens: int, json_mode: bool = False) -> str:
        """One chat completion, served from the cache when the exact same request was made before."""
        key = self._cache_key(system, user, max_tokens)
        if self.cache and (cached := self.cache.get(key)) is not None:
            return cached
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        wait_turn()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.0,
                max_tokens=max_tokens,
                **kwargs
            )
        except APIError as e:
            logger.error("LLM request failed: %s", e)
            raise LLMError(f"LLM request failed ({self.model}): {e}") from e
        text = strip_reasoning(response.choices[0].message.content or "")
        if self.cache:
            self.cache.put(key, text)
        return text

    @staticmethod
    def _answer_prompts(query: str, context: str) -> Tuple[str, str]:
        system = STRICT_PROMPT if settings.STRICT_PROMPT else BASIC_PROMPT
        return system, f"Context:\n{context}\n\nQuestion: {query}"

    # ----------------------------------------------------------------- answer

    def generate_answer(self, query: str, context: str) -> str:
        """
        Generates an answer based on the provided context.
        """
        # If no API key is provided, return a mock response for testing purposes.
        if not self.configured:
            return f"[MOCK LLM] No LLM_API_KEY configured. Retrieved context for: '{query}'"
        system, user = self._answer_prompts(query, context)
        # Answers are short; 300 tokens also keeps within output-tokens-per-minute limits
        return self._complete(system, user, max_tokens=300)

    def stream_answer(self, query: str, context: str) -> Iterator[str]:
        """Like generate_answer, but yields the answer piece by piece while the model writes it."""
        if not self.configured:
            yield from _pieces(f"[MOCK LLM] No LLM_API_KEY configured. Retrieved context for: '{query}'")
            return
        system, user = self._answer_prompts(query, context)
        key = self._cache_key(system, user, 300)
        if self.cache and (cached := self.cache.get(key)) is not None:
            yield from _pieces(cached)
            return

        full, shown = "", ""
        wait_turn()
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.0,
                max_tokens=300,
                stream=True
            )
            for event in stream:
                if not event.choices:
                    continue
                full += event.choices[0].delta.content or ""
                visible = _visible(full)
                if len(visible) > len(shown) and visible.startswith(shown):
                    yield visible[len(shown):]
                    shown = visible
        except APIError as e:
            logger.error("LLM request failed: %s", e)
            raise LLMError(f"LLM request failed ({self.model}): {e}") from e

        final = strip_reasoning(full)
        if final.startswith(shown) and len(final) > len(shown):
            yield final[len(shown):]
        if self.cache:
            self.cache.put(key, final)

    # ------------------------------------------------------------------ check

    def check_answer(self, query: str, context: str, answer: str) -> Optional[AnswerCheck]:
        """
        Second look at the answer: a separate LLM call checks whether every claim is supported by the context.
        Unsupported claims are removed from the answer. Returns None when there is nothing to check.
        """
        if not self.configured or is_refusal(answer):
            return None
        user = f"CONTEXT:\n{context}\n\nQUESTION: {query}\n\nANSWER: {answer}"
        try:
            raw = self._complete(CHECK_PROMPT, user, max_tokens=250, json_mode=True)
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
            verdict = json.loads(text[text.find("{"):text.rfind("}") + 1])
        except (LLMError, ValueError) as e:
            logger.warning("Answer check skipped: %s", e)
            return None

        supported = verdict.get("supported")
        if isinstance(supported, str):
            supported = supported.strip().lower() == "true"
        if supported is not False:
            return AnswerCheck(supported=True)
        fixed = str(verdict.get("fixed_answer") or "").strip() or NOT_FOUND
        return AnswerCheck(supported=False, problem=str(verdict.get("problem") or "").strip(),
                           original_answer=answer, fixed_answer=fixed)
