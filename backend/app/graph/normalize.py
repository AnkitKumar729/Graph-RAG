"""
Normalization helpers shared by the extractor, both graph stores and the retriever.

Entity names are mapped to a canonical key (so "The RMA Portal" and "RMA portal" become one node),
entity types to a fixed vocabulary and relationship names to safe UPPER_SNAKE_CASE identifiers.
Because types and relationship names are whitelisted/sanitized here, they are safe to use as
Neo4j labels and relationship types (which cannot be passed as query parameters).
"""
import re

ENTITY_TYPES = ["Person", "Organization", "Product", "Technology", "Concept", "Location", "Event"]

# Common labels returned by LLMs, mapped onto the fixed vocabulary above
_TYPE_ALIASES = {
    "person": "Person", "people": "Person", "employee": "Person", "individual": "Person", "human": "Person",
    "organization": "Organization", "organisation": "Organization", "company": "Organization",
    "team": "Organization", "department": "Organization", "group": "Organization",
    "institution": "Organization", "business": "Organization", "unit": "Organization",
    "product": "Product", "application": "Product", "app": "Product", "project": "Product",
    "system": "Product", "software": "Product", "portal": "Product", "service": "Product",
    "platform": "Product", "module": "Product", "feature": "Product", "website": "Product",
    "technology": "Technology", "tool": "Technology", "framework": "Technology", "library": "Technology",
    "database": "Technology", "language": "Technology", "programming language": "Technology",
    "programminglanguage": "Technology", "tech": "Technology", "model": "Technology",
    "location": "Location", "place": "Location", "city": "Location", "country": "Location", "region": "Location",
    "event": "Event", "meeting": "Event", "conference": "Event",
    "concept": "Concept", "topic": "Concept", "role": "Concept", "skill": "Concept", "process": "Concept",
}

# Only "the" is stripped: names such as "A Corp" or "An Post" legitimately start with a/an
_LEADING_ARTICLE = re.compile(r"^the\s+", re.IGNORECASE)


def entity_key(name: str) -> str:
    """Canonical matching key for an entity name: lowercase, no leading article/possessive/punctuation."""
    key = (name or "").strip().lower()
    key = re.sub(r"['’]s\b", "", key)             # possessive: "Rahul's" -> "rahul"
    key = _LEADING_ARTICLE.sub("", key)
    key = re.sub(r"[^\w\s\-+#./]", " ", key)      # keep names like c++, c#, node.js, ci/cd
    key = re.sub(r"\s+", " ", key).strip(" .-/")
    return key


def clean_entity_name(name: str) -> str:
    """Display name: trimmed, leading article removed, whitespace collapsed."""
    name = re.sub(r"\s+", " ", (name or "").strip())
    return _LEADING_ARTICLE.sub("", name).strip()


def normalize_entity_type(entity_type: str) -> str:
    raw = (entity_type or "").strip()
    if raw in ENTITY_TYPES:
        return raw
    lowered = re.sub(r"[_\-]+", " ", raw).lower().strip()
    if lowered in _TYPE_ALIASES:
        return _TYPE_ALIASES[lowered]
    # e.g. "Web Framework" -> "framework", "Software Team" -> "team"
    for word in reversed(lowered.split()):
        if word in _TYPE_ALIASES:
            return _TYPE_ALIASES[word]
    return "Concept"


# Structural relationships of the graph schema; LLM predicates must not collide with them
_RESERVED_RELATIONSHIPS = {"MENTIONS": "REFERS_TO", "CONTAINS": "INCLUDES"}


def normalize_relationship(relationship: str) -> str:
    """UPPER_SNAKE_CASE, letters/digits/underscores only, starting with a letter."""
    rel = re.sub(r"[^A-Za-z0-9]+", "_", (relationship or "").strip()).strip("_").upper()
    if not rel:
        return "RELATED_TO"
    if not rel[0].isalpha():
        rel = "REL_" + rel
    rel = rel[:60]
    return _RESERVED_RELATIONSHIPS.get(rel, rel)
