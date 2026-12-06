import re
import json
import hashlib
import logging
from typing import Any, Dict, List, Optional
from openai import BadRequestError
from app.core.cache import JsonlCache
from app.core.config import settings
from app.core.llm_client import make_client, wait_turn
from app.schemas.graph import GraphExtraction, Entity, Relationship
from app.schemas.documents import Chunk
from app.graph.normalize import ENTITY_TYPES, clean_entity_name, entity_key, normalize_entity_type, normalize_relationship

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = f"""You are a knowledge-graph extraction engine. Read the text and extract the entities it mentions and the relationships the text explicitly states between them.

Return ONLY a compact JSON object with exactly this shape:
{{"entities": [["<entity name>", "<type>"], ...], "relationships": [["<source entity>", "<PREDICATE>", "<target entity>"], ...]}}

Rules:
- Entity names: the most complete proper name used in the text (e.g. "Rahul Sharma", "RMA Portal", "PostgreSQL"), without articles or descriptions.
- Types (one of {', '.join(ENTITY_TYPES)}): Organization = companies, teams, departments. Product = applications, portals, systems and features that are built. Technology = programming languages, frameworks, databases, tools. Concept = roles, ideas, processes.
- The source and target of every relationship must exactly match an entity name.
- PREDICATE is a short active-voice verb in UPPER_SNAKE_CASE, directed from source to target, e.g. WORKS_IN, REPORTS_TO, MANAGES, LEADS, DESIGNED, BUILT, USES, WRITTEN_IN, STORES_DATA_IN, PART_OF, IS_A, DEVELOPS.
- Extract only facts stated in the text. Do not guess or add outside knowledge. Do not repeat a relationship.

Example
Text: "Asha Rao leads the Data Team. The Data Team built the Sales Dashboard, which uses Redis."
Output: {{"entities": [["Asha Rao", "Person"], ["Data Team", "Organization"], ["Sales Dashboard", "Product"], ["Redis", "Technology"]], "relationships": [["Asha Rao", "LEADS", "Data Team"], ["Data Team", "BUILT", "Sales Dashboard"], ["Sales Dashboard", "USES", "Redis"]]}}"""


class ExtractionError(Exception):
    """Raised when the LLM response cannot be turned into a graph extraction."""


def strip_reasoning(text: str) -> str:
    """Removes <think>...</think> blocks that some reasoning models (e.g. Qwen3, DeepSeek-R1) emit."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    return re.sub(r"^.*?</think>", "", text, flags=re.DOTALL).strip()


def _first(item: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = item.get(key)
        if value not in (None, ""):
            return value
    return None


class ExtractionCache(JsonlCache):
    """
    Caches extractions by (model, prompt, chunk text), so re-ingesting a document
    (e.g. after a reset or when switching graph backend) costs no LLM calls or rate-limit budget.
    """
    def __init__(self, path: str):
        super().__init__(path, field="extraction")

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\n{SYSTEM_PROMPT}\n{text}".encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[GraphExtraction]:
        record = super().get(key)
        return GraphExtraction(**record) if record else None

    def put(self, key: str, extraction: GraphExtraction):
        super().put(key, extraction.model_dump())


class GraphExtractor:
    """
    Uses LLMs (OpenAI-compatible API) to extract structured entities and relationships from chunks.
    Phase 8 (Entity) and Phase 9 (Relationship) are combined here in a single JSON-mode call.
    """
    def __init__(self):
        self.client = make_client()
        self.model = settings.LLM_MODEL
        self.cache = ExtractionCache(settings.resolve_path(settings.EXTRACTION_CACHE_PATH)) \
            if settings.EXTRACTION_CACHE_PATH else None

    def extract(self, chunk: Chunk) -> GraphExtraction:
        if not settings.llm_configured:
            # Without an API key the graph stays empty (vector retrieval still works)
            return GraphExtraction()

        cache_key = ExtractionCache.key(self.model, chunk.text)
        if self.cache and (cached := self.cache.get(cache_key)) is not None:
            return cached

        wait_turn()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Text:\n{chunk.text}"}
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                # Below 1000 on purpose: providers such as Groq reserve max_tokens against an
                # output-tokens-per-minute budget (1000 on the free tier) and reject larger requests.
                max_tokens=900
            )
            content = response.choices[0].message.content or ""
        except BadRequestError as e:
            # JSON mode rejects output that was cut off at max_tokens; the partial output is still
            # returned as `failed_generation`, and every complete triple in it can be recovered.
            body = e.body if isinstance(e.body, dict) else {}
            content = body.get("failed_generation") or (body.get("error") or {}).get("failed_generation")
            if not content:
                raise
            logger.info("Recovering truncated extraction for chunk %s", chunk.chunk_id)

        extraction = self.parse(content)
        if self.cache:
            self.cache.put(cache_key, extraction)
        return extraction

    @staticmethod
    def _load_json(text: str) -> Dict[str, Any]:
        """json.loads with a fallback for output truncated mid-way: keep every complete element."""
        start = text.find("{")
        if start == -1:
            raise ExtractionError(f"No JSON object in LLM response: {text[:200]!r}")
        text = text[start:]
        try:
            return json.loads(text[:text.rfind("}") + 1])
        except json.JSONDecodeError:
            pass
        # Truncated: cut after the last complete array element and close the open brackets
        for end in (i + 1 for i in range(len(text) - 1, -1, -1) if text[i] == "]"):
            candidate = text[:end]
            stack, in_string, escaped = [], False, False
            for ch in candidate:
                if in_string:
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        in_string = False
                elif ch == '"':
                    in_string = True
                elif ch in "[{":
                    stack.append("]" if ch == "[" else "}")
                elif ch in "]}" and stack:
                    stack.pop()
            if in_string:
                continue
            try:
                return json.loads(candidate + "".join(reversed(stack)))
            except json.JSONDecodeError:
                continue
        raise ExtractionError(f"Invalid JSON from LLM: {text[:200]!r}")

    @staticmethod
    def parse(content: str) -> GraphExtraction:
        """
        Parses the LLM output into a GraphExtraction.
        Accepts the compact array format as well as common deviations (objects with
        `source_id`/`sourceId`, `type` instead of `relationship`, entity ids used as references,
        code fences, truncated output, ...).
        """
        text = strip_reasoning(content)
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
        data = GraphExtractor._load_json(text)
        if not isinstance(data, dict):
            raise ExtractionError("LLM response is not a JSON object")

        raw_entities = data.get("entities") or data.get("nodes") or []
        raw_relationships = data.get("relationships") or data.get("relations") or data.get("edges") or []

        entities: Dict[str, Entity] = {}   # entity key -> Entity
        id_to_name: Dict[str, str] = {}    # entity ids used as references by some models

        def add_entity(name: str, entity_type: str = None) -> str:
            name = clean_entity_name(str(name))
            key = entity_key(name)
            if not key:
                return ""
            if key not in entities:
                entities[key] = Entity(name=name, type=normalize_entity_type(entity_type))
            elif entities[key].type == "Concept" and entity_type:
                entities[key].type = normalize_entity_type(entity_type)
            return key

        for item in raw_entities if isinstance(raw_entities, list) else []:
            if isinstance(item, str):
                add_entity(item)
                continue
            if isinstance(item, list) and item:              # compact format: [name, type]
                add_entity(item[0], item[1] if len(item) > 1 else None)
                continue
            if not isinstance(item, dict):
                continue
            name = _first(item, "name", "entity", "label", "text", "id")
            if name is None:
                continue
            add_entity(name, _first(item, "type", "entity_type", "category", "label"))
            if item.get("id") is not None:
                id_to_name[str(item["id"])] = clean_entity_name(str(name))

        def resolve(name: str) -> str:
            """Maps a relationship endpoint to an extracted entity ("Priya" -> "Priya Mehta" if unique)."""
            name = id_to_name.get(str(name), str(name))
            key = entity_key(name)
            if key in entities or not key:
                return key if key in entities else ""
            candidates = [k for k in entities if re.search(rf"\b{re.escape(key)}\b", k)]
            if len(candidates) == 1:
                return candidates[0]
            return add_entity(name)  # endpoints always become nodes

        relationships: List[Relationship] = []
        seen = set()
        for item in raw_relationships if isinstance(raw_relationships, list) else []:
            if isinstance(item, list) and len(item) >= 3:    # compact format: [source, PREDICATE, target]
                source, predicate, target = item[0], item[1], item[2]
            elif isinstance(item, dict):
                source = _first(item, "source", "source_id", "sourceId", "head", "subject", "from", "source_entity")
                target = _first(item, "target", "target_id", "targetId", "tail", "object", "to", "target_entity")
                predicate = _first(item, "relationship", "type", "relation", "predicate", "label")
            else:
                continue
            if source is None or target is None:
                continue
            source_key, target_key = resolve(source), resolve(target)
            if not source_key or not target_key or source_key == target_key:
                continue
            rel_type = normalize_relationship(str(predicate or "RELATED_TO"))
            if (source_key, rel_type, target_key) in seen:
                continue
            seen.add((source_key, rel_type, target_key))
            relationships.append(Relationship(
                source=entities[source_key].name,
                relationship=rel_type,
                target=entities[target_key].name
            ))

        return GraphExtraction(entities=list(entities.values()), relationships=relationships)
