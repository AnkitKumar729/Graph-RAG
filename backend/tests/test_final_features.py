"""
Tests for the features added in the final phase: entity resolution, chain fact ranking,
the answer check, streaming and the LLM provider shortcut. None of them needs an API key.
Run from the backend/ folder:  python -m pytest -q
"""
import json
import pytest
from fastapi.testclient import TestClient
from app.core.config import Settings, settings
from app.generation.llm import LLMService, NOT_FOUND, is_refusal
from app.graph.graph_builder import GraphBuilder, same_entity
from app.graph.local_graph import LocalGraphStore
from app.retrieval.graph_retriever import GraphRetriever, _stem
from app.retrieval.hybrid_retriever import HybridRAGService
from app.schemas.chat import AnswerCheck
from app.schemas.graph import Entity, GraphExtraction, GraphFact, Relationship
from tests.test_pipeline import FakeVectorStore, make_chunk


# ------------------------------------------------------- entity resolution

@pytest.mark.parametrize("short, long", [
    ("rahul", "rahul sharma"), ("hrms", "hrms portal"), ("atlas", "project atlas"),
    ("kafka", "apache kafka"), ("postgres", "postgresql"),
])
def test_same_entity_accepts_short_forms(short, long):
    assert same_entity(short, long)


@pytest.mark.parametrize("short, long", [
    ("java", "javascript"),        # one-word prefix needs at least 5 letters
    ("portal", "rma portal"),      # too general on its own
    ("rma portal", "qms portal"),  # different words
    ("ai team", "ai search"),
    ("ai", "ai team"),             # too short
])
def test_same_entity_rejects_different_things(short, long):
    assert not same_entity(short, long)


def test_resolution_uses_names_from_earlier_documents():
    known = {"postgresql": {"name": "PostgreSQL", "type": "Technology"},
             "hrms portal": {"name": "HRMS Portal", "type": "Product"}}
    extraction = GraphExtraction(
        entities=[Entity(name="Attrition Dashboard", type="Product"), Entity(name="HRMS", type="Product"),
                  Entity(name="Postgres", type="Technology")],
        relationships=[Relationship(source="Attrition Dashboard", relationship="READS_FROM", target="HRMS"),
                       Relationship(source="HRMS", relationship="STORES_DATA_IN", target="Postgres")])
    resolved, renamed, merges = GraphBuilder._resolve_aliases(extraction, known)
    assert renamed == {"HRMS": "HRMS Portal", "Postgres": "PostgreSQL"}
    assert [(r.source, r.target) for r in resolved.relationships] == [
        ("Attrition Dashboard", "HRMS Portal"), ("HRMS Portal", "PostgreSQL")]
    assert merges == []


def test_resolution_merges_a_short_name_seen_first_into_the_full_name():
    known = {"atlas": {"name": "Atlas", "type": "Product"}}
    extraction = GraphExtraction(entities=[Entity(name="Project Atlas", type="Product"),
                                           Entity(name="Rahul Sharma", type="Person")])
    _, renamed, merges = GraphBuilder._resolve_aliases(extraction, known)
    assert renamed == {} and merges == [("atlas", "project atlas")]


def test_resolution_leaves_ambiguous_names_alone():
    known = {"rahul sharma": {"name": "Rahul Sharma", "type": "Person"},
             "rahul verma": {"name": "Rahul Verma", "type": "Person"}}
    extraction = GraphExtraction(entities=[Entity(name="Rahul", type="Person")])
    resolved, renamed, _ = GraphBuilder._resolve_aliases(extraction, known)
    assert renamed == {} and [e.name for e in resolved.entities] == ["Rahul"]


def test_local_graph_merge_moves_relationships_and_provenance(tmp_path):
    store = LocalGraphStore(str(tmp_path / "kg.json"))
    store.add_extraction(make_chunk("c1", "notes"), GraphExtraction(
        entities=[Entity(name="Atlas", type="Product"), Entity(name="Postgres", type="Technology")],
        relationships=[Relationship(source="Atlas", relationship="STORES_DATA_IN", target="Postgres")]))
    store.add_extraction(make_chunk("c2", "products"), GraphExtraction(
        entities=[Entity(name="Rahul Sharma", type="Person"), Entity(name="Project Atlas", type="Product")],
        relationships=[Relationship(source="Rahul Sharma", relationship="LEADS", target="Project Atlas")]))
    store.merge_entities("atlas", "project atlas")

    assert "atlas" not in store.entities()
    facts = {(f.source, f.relationship, f.target) for f in store.expand(["rahul sharma"], depth=2, limit=10)}
    assert facts == {("Rahul Sharma", "LEADS", "Project Atlas"), ("Project Atlas", "STORES_DATA_IN", "Postgres")}
    assert store.chunks_mentioning(["project atlas"]) == {"c1": ["project atlas"], "c2": ["project atlas"]}


# ------------------------------------------------------------ fact ranking

def test_stem():
    assert _stem("manages") == _stem("managed") == _stem("manager") == "manag"
    assert _stem("reports") == "report" and _stem("uses") == _stem("used") == "use"


def test_chain_ranking_keeps_the_chain_that_answers_the_question(monkeypatch):
    # All facts are equally similar to the question (fake embedder), so only the two rules decide.
    facts = [
        GraphFact(source="AI Search", relationship="PART_OF", target="RMA Portal", hop=1),
        GraphFact(source="Rahul Sharma", relationship="DESIGNED", target="AI Search", hop=1),
        GraphFact(source="RMA Portal", relationship="USES", target="Redis", hop=1),
        GraphFact(source="Redis", relationship="IS_A", target="Cache", hop=2),
        GraphFact(source="Rahul Sharma", relationship="WORKS_IN", target="AI Team", hop=2),
        GraphFact(source="Rahul Sharma", relationship="REPORTS_TO", target="Priya Mehta", hop=2),
    ]
    retriever = GraphRetriever(None, FakeVectorStore())
    question = "Who manages the person who designed the AI Search?"

    monkeypatch.setattr(settings, "FACT_RANKING", "similarity")
    old = [f.relationship for f in retriever._rank_facts(question, facts)]
    assert old.index("REPORTS_TO") > old.index("IS_A")       # first prototype: hop-2 facts in alphabetical luck

    monkeypatch.setattr(settings, "FACT_RANKING", "chain")
    new = [f.relationship for f in retriever._rank_facts(question, facts)]
    assert new[:2] == ["DESIGNED", "REPORTS_TO"]            # verb bonus ("designed", "manages" ~ reports to)
    assert new.index("REPORTS_TO") < new.index("IS_A")


# ------------------------------------------------------------ answer check

class FakeLLM(LLMService):
    """LLMService with the API call replaced, so prompts and parsing are tested without a key."""
    def __init__(self, reply: str):
        self.model, self.cache, self.reply, self.calls = "fake", None, reply, []

    @property
    def configured(self):
        return True

    def _complete(self, system, user, max_tokens, json_mode=False):
        self.calls.append(system)
        return self.reply


def test_check_replaces_an_unsupported_answer():
    llm = FakeLLM(json.dumps({"supported": False, "problem": "The analytics database is not named.",
                              "fixed_answer": "The documents do not name a database for analytics."}))
    check = llm.check_answer("Which database does the HRMS Portal use for analytics?", "context",
                             "It uses PostgreSQL for analytics [F1].")
    assert check == AnswerCheck(supported=False, problem="The analytics database is not named.",
                                original_answer="It uses PostgreSQL for analytics [F1].",
                                fixed_answer="The documents do not name a database for analytics.")


def test_check_keeps_supported_answers_and_skips_refusals():
    llm = FakeLLM('```json\n{"supported": true, "problem": "", "fixed_answer": ""}\n```')
    assert llm.check_answer("q", "context", "Priya Mehta [F2].") == AnswerCheck(supported=True)
    assert llm.check_answer("q", "context", NOT_FOUND) is None     # nothing to check
    assert len(llm.calls) == 1


def test_check_with_an_unreadable_reply_keeps_the_answer():
    assert FakeLLM("not json").check_answer("q", "context", "Priya Mehta [F2].") is None


def test_refusal_detection():
    assert is_refusal(NOT_FOUND)
    assert is_refusal("The documents do not name the CEO of TechNova Solutions.")
    assert not is_refusal("Priya Mehta manages Rahul Sharma [F1].")


# --------------------------------------------------------------- streaming

class FakeStreamingLLM:
    def stream_answer(self, query, context):
        yield from ["It uses ", "PostgreSQL ", "for analytics."]

    def check_answer(self, query, context, answer):
        return AnswerCheck(supported=False, problem="not stated", original_answer=answer, fixed_answer=NOT_FOUND)


class FakeSearch(FakeVectorStore):
    def search(self, query):
        return [{"chunk_id": "c1", "text": "HRMS Portal uses PostgreSQL.", "metadata": {"filename": "a.md"}, "score": 0.8}]


def test_stream_events_and_check(monkeypatch):
    monkeypatch.setattr(settings, "ANSWER_CHECK", True)
    service = HybridRAGService(FakeSearch(), None, FakeStreamingLLM())
    events = list(service.stream_answer("Which database is used for analytics?", mode="vector"))

    assert [e["type"] for e in events] == ["context", "token", "token", "token", "done"]
    assert events[0]["response"]["sources"][0]["label"] == "S1"           # sources arrive before the answer
    final = events[-1]["response"]
    assert final["answer"] == NOT_FOUND                                    # the check removed the claim
    assert final["check"]["original_answer"] == "It uses PostgreSQL for analytics."
    assert "check_ms" in final["timings"]


def test_stream_endpoint_sends_server_sent_events(monkeypatch):
    from app.main import app
    import app.api.chat as chat_api
    monkeypatch.setattr(settings, "ANSWER_CHECK", False)
    monkeypatch.setattr(chat_api, "get_hybrid_service", lambda: HybridRAGService(FakeSearch(), None, FakeStreamingLLM()))

    response = TestClient(app).post("/api/v1/chat/stream?mode=vector", json={"query": "Which database?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[len("data: "):]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["type"] == "done"
    assert events[-1]["response"]["answer"] == "It uses PostgreSQL for analytics."


def test_mock_mode_streams_word_by_word(monkeypatch):
    monkeypatch.setattr(settings, "LLM_API_KEY", None)
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://api.groq.com/openai/v1")
    llm = LLMService.__new__(LLMService)
    llm.cache = None
    pieces = list(llm.stream_answer("Which database?", "context"))
    assert len(pieces) > 3 and "".join(pieces).startswith("[MOCK LLM]")


# ---------------------------------------------------------------- provider

def test_ollama_shortcut_needs_no_api_key():
    local = Settings(_env_file=None, LLM_PROVIDER="ollama")
    assert local.LLM_BASE_URL == "http://localhost:11434/v1" and local.LLM_MODEL == "llama3.2:3b"
    assert local.llm_configured


def test_groq_shortcut_and_explicit_values_win():
    groq = Settings(_env_file=None, LLM_PROVIDER="groq", LLM_MODEL="my-model")
    assert groq.LLM_BASE_URL == "https://api.groq.com/openai/v1" and groq.LLM_MODEL == "my-model"
    assert not groq.llm_configured                    # Groq needs a key
    assert Settings(_env_file=None).LLM_MODEL == "gpt-4o"
