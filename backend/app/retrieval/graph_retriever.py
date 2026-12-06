import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List
from app.core.config import settings
from app.schemas.graph import GraphFact
from app.graph.normalize import entity_key
from app.vector_store.chroma_store import ChromaVectorStore

_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "for", "to", "by", "with", "and", "or", "is", "are", "was", "were",
    "be", "does", "do", "did", "what", "which", "who", "whom", "whose", "where", "when", "how", "why",
    "its", "it", "this", "that", "as", "at", "from", "use", "uses", "used", "using", "person",
    "me", "tell", "about", "there", "any", "all", "has", "have", "their", "his", "her", "work", "works", "s",
}

HOP_PENALTY = 0.05  # fact ranking: similarity penalty per hop away from the linked entities
VERB_BONUS = 0.2    # fact ranking ("chain"): the question uses the fact's verb, e.g. "designed" -> DESIGNED

# Verbs that describe the same link from the other side ("Who manages Rahul?" -> Rahul REPORTS_TO Priya)
_OPPOSITE_VERBS = {"manag": "report", "report": "manag", "part": "includ", "includ": "part"}
_RELATION_FILLERS = {"to", "in", "of", "by", "for", "with", "is", "a", "an", "the", "on", "at", "as", "from", "into"}


def _stem(word: str) -> str:
    """Very small stemmer: "manages", "managed", "manager" -> "manag"; "uses", "used" -> "use"."""
    for suffix in ("ing", "ed", "es", "er", "s", "d"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word


def _verb_match(question_stems: set, relationship: str) -> bool:
    """True if the question uses the verb of the relationship, or its opposite (manages <-> reports to)."""
    for word in relationship.lower().split("_"):
        if word in _RELATION_FILLERS:
            continue
        stem = _stem(word)
        if stem in question_stems or _OPPOSITE_VERBS.get(stem) in question_stems:
            return True
    return False

@dataclass
class GraphContext:
    entities: Dict[str, Dict[str, str]] = field(default_factory=dict)  # linked entity key -> {"name", "type", "match"}
    facts: List[GraphFact] = field(default_factory=list)
    chunk_ids: List[str] = field(default_factory=list)                 # chunks reached through the graph, best first

class GraphRetriever:
    """
    Handles querying the Knowledge Graph to retrieve context for RAG:
      1. entity linking   - which graph entities is the question about?
      2. graph expansion  - multi-hop neighbourhood of those entities (the reasoning paths)
      3. provenance       - the chunks the retrieved facts were extracted from
    """
    def __init__(self, graph_store, vector_store: ChromaVectorStore):
        self.graph = graph_store
        self.vector_store = vector_store

    def link_entities(self, query: str) -> Dict[str, Dict[str, str]]:
        known = self.graph.entities()
        if not known:
            return {}
        normalized_query = entity_key(query)
        linked: Dict[str, Dict[str, str]] = {}

        # 1. Exact mentions, longest names first ("RMA Portal" wins over "Portal")
        for key in sorted(known, key=len, reverse=True):
            if len(key) < 2 or any(key in other for other in linked):
                continue
            if re.search(rf"(?<!\w){re.escape(key)}(?!\w)", normalized_query):
                linked[key] = {**known[key], "match": "exact"}

        # 2. First or last name of a person ("Who does Arjun report to?" -> "Arjun Singh")
        tokens = set(re.findall(r"\w+", normalized_query))
        for key, info in known.items():
            if key in linked or info.get("type") != "Person":
                continue
            parts = key.split()
            if len(parts) > 1 and any(len(p) >= 3 and p not in _STOPWORDS and p in tokens for p in parts):
                linked[key] = {**info, "match": "partial"}

        # 3. Semantic match of question phrases against entity names ("Postgres" -> "PostgreSQL").
        #    Very short phrases ("AI", "QA") are too ambiguous to link semantically.
        phrases = [p for p in self._phrases(query) if len(p) >= 3]
        for match in self.vector_store.search_entities(phrases):
            key = match["key"]
            if match["score"] >= settings.ENTITY_MATCH_THRESHOLD and key in known and key not in linked:
                linked[key] = {**known[key], "match": f"semantic ({match['score']:.2f})"}

        return dict(list(linked.items())[:6])

    @staticmethod
    def _phrases(query: str) -> List[str]:
        """Candidate entity mentions: 1-3 word n-grams that do not start or end with a stopword."""
        words = re.findall(r"[\w\-+#.]+", query)
        phrases = []
        for n in (3, 2, 1):
            for i in range(len(words) - n + 1):
                gram = words[i:i + n]
                if gram[0].lower() in _STOPWORDS or gram[-1].lower() in _STOPWORDS:
                    continue
                phrases.append(" ".join(gram).strip(".?!,"))
        return [p for p in dict.fromkeys(phrases) if len(p) > 1][:40]

    def retrieve(self, query: str, max_depth: int = None) -> GraphContext:
        """
        Given a query, links it to graph entities, expands their multi-hop neighbourhood and
        ranks the chunks that support the retrieved facts.
        """
        linked = self.link_entities(query)
        if not linked:
            return GraphContext()

        keys = list(linked)
        candidates = self.graph.expand(keys, max_depth or settings.GRAPH_MAX_DEPTH, settings.GRAPH_MAX_FACTS * 8)
        facts = self._rank_facts(query, candidates)[:settings.GRAPH_MAX_FACTS]

        # Chunk ranking: chunks that state the retrieved facts (closer facts weigh more)
        # plus chunks that mention the linked entities directly.
        scores: Dict[str, float] = defaultdict(float)
        for fact in facts:
            for chunk_id in fact.chunk_ids:
                scores[chunk_id] += 1.0 / fact.hop
        for chunk_id, mentioned in self.graph.chunks_mentioning(keys).items():
            scores[chunk_id] += len(mentioned)

        ranked = sorted(scores, key=lambda c: scores[c], reverse=True)
        return GraphContext(entities=linked, facts=facts, chunk_ids=ranked)

    def _rank_facts(self, query: str, facts: List[GraphFact]) -> List[GraphFact]:
        """
        Query-aware ranking. Each fact is read as a sentence ("Rahul Sharma reports to Priya Mehta") and
        scored by its cosine similarity to the question, with a small penalty per extra hop.

        FACT_RANKING="chain" (final version) adds two simple rules for multi-hop questions:
          1. Verb bonus: a fact whose verb appears in the question gets a bonus ("Who manages the person
             who designed ...?" -> DESIGNED and REPORTS_TO, the opposite of "manages").
          2. Chain bonus: a fact that continues a relevant fact is relevant too. A fact at hop 2 gets the
             average of its own score and the score of the best hop-1 fact it continues from (if that is
             higher than its own), and the fact it continues from is kept next to it, so a chain is never
             cut in half.
        """
        if len(facts) <= 1:
            return facts
        sentences = [f"{f.source} {f.relationship.replace('_', ' ').lower()} {f.target}" for f in facts]
        vectors = self.vector_store.embedder.embed_texts([query] + sentences)
        question = vectors[0]
        similarity = [sum(q * v for q, v in zip(question, vector)) for vector in vectors[1:]]

        if settings.FACT_RANKING != "chain":
            scores = [similarity[i] - HOP_PENALTY * (fact.hop - 1) for i, fact in enumerate(facts)]
            order = sorted(range(len(facts)), key=lambda i: scores[i], reverse=True)
            return [facts[i] for i in order]

        # 1. Verb bonus
        question_stems = {_stem(w) for w in re.findall(r"[a-z]+", query.lower())}
        own = [similarity[i] + (VERB_BONUS if _verb_match(question_stems, f.relationship) else 0.0)
               for i, f in enumerate(facts)]

        # 2. Chain bonus, hop by hop: hop-2 facts borrow from hop-1 facts, hop-3 facts from hop-2 facts, ...
        chain_score = list(own)
        parent: Dict[int, int] = {}
        for i in sorted(range(len(facts)), key=lambda i: facts[i].hop):
            ends = {facts[i].source, facts[i].target}
            before = [j for j, f in enumerate(facts) if f.hop == facts[i].hop - 1 and ends & {f.source, f.target}]
            if before:
                best = max(before, key=lambda j: chain_score[j])
                parent[i] = best
                chain_score[i] = max(own[i], (own[i] + chain_score[best]) / 2)

        scores = [chain_score[i] - HOP_PENALTY * (fact.hop - 1) for i, fact in enumerate(facts)]
        ranked: List[int] = []
        for i in sorted(range(len(facts)), key=lambda i: scores[i], reverse=True):
            # Keep the chain together: the fact a chosen fact continues from comes first
            chain = []
            while i is not None and i not in ranked and i not in chain:
                chain.insert(0, i)
                i = parent.get(i)
            ranked.extend(chain)
        return [facts[i] for i in ranked]
