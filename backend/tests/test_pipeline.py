"""
Unit tests for the parts of the pipeline that do not need an LLM or Neo4j.
Run from the backend/ folder:  python -m pytest -q
"""
import json
import pytest
from app.schemas.documents import Chunk, DocumentMetadata
from app.schemas.graph import Entity, GraphExtraction, Relationship
from app.graph.entity_extractor import GraphExtractor, ExtractionError, strip_reasoning
from app.graph.graph_builder import GraphBuilder
from app.graph.local_graph import LocalGraphStore
from app.graph.normalize import entity_key, normalize_entity_type, normalize_relationship
from app.ingestion.chunker import TextChunker
from app.ingestion.loaders import DocumentLoader
from app.retrieval.graph_retriever import GraphRetriever
from app.retrieval.hybrid_retriever import HybridRAGService


def make_chunk(chunk_id="c1", document_id="doc1", text="text", filename="a.md"):
    return Chunk(chunk_id=chunk_id, document_id=document_id, text=text,
                 metadata=DocumentMetadata(filename=filename, file_type="md"))


# ------------------------------------------------------------- extraction

def test_parser_accepts_the_requested_schema():
    content = json.dumps({
        "entities": [{"name": "Rahul Sharma", "type": "Person"}, {"name": "AI Team", "type": "Team"}],
        "relationships": [{"source": "Rahul Sharma", "relationship": "works in", "target": "AI Team"}],
    })
    result = GraphExtractor.parse(content)
    assert {(e.name, e.type) for e in result.entities} == {("Rahul Sharma", "Person"), ("AI Team", "Organization")}
    assert [(r.source, r.relationship, r.target) for r in result.relationships] == [("Rahul Sharma", "WORKS_IN", "AI Team")]


def test_parser_handles_id_references_that_broke_the_original_extractor():
    # The exact shape returned by the LLM when the prompt did not specify a schema
    content = json.dumps({
        "entities": [{"id": "E1", "name": "Rahul Sharma", "type": "Person"},
                     {"id": "E2", "name": "Priya Mehta", "type": "Person"}],
        "relationships": [{"source_id": "E1", "target_id": "E2", "type": "REPORTS_TO"},
                          {"sourceId": "E2", "targetId": "E1", "type": "MANAGES"}],
    })
    result = GraphExtractor.parse(content)
    assert {(r.source, r.relationship, r.target) for r in result.relationships} == {
        ("Rahul Sharma", "REPORTS_TO", "Priya Mehta"), ("Priya Mehta", "MANAGES", "Rahul Sharma")}


def test_parser_strips_code_fences_and_reasoning_and_resolves_short_names():
    content = "<think>let me think</think>```json\n" + json.dumps({
        "entities": [{"name": "Priya Mehta", "type": "Person"}, {"name": "The AI Team", "type": "Organization"}],
        "relationships": [{"source": "Priya", "relationship": "MANAGES", "target": "AI Team"}],
    }) + "\n```"
    result = GraphExtractor.parse(content)
    assert {e.name for e in result.entities} == {"Priya Mehta", "AI Team"}
    assert [(r.source, r.target) for r in result.relationships] == [("Priya Mehta", "AI Team")]


def test_parser_accepts_compact_array_format():
    content = '{"entities": [["Arjun Singh", "Person"], ["QMS Portal", "Product"]], ' \
              '"relationships": [["Arjun Singh", "DESIGNED", "QMS Portal"]]}'
    result = GraphExtractor.parse(content)
    assert [(r.source, r.relationship, r.target) for r in result.relationships] == [("Arjun Singh", "DESIGNED", "QMS Portal")]


def test_parser_recovers_complete_triples_from_truncated_output():
    # Output cut off at max_tokens in the middle of the third relationship
    content = '{"entities": [["A Corp", "Organization"], ["B Tool", "Technology"], ["C Team", "Organization"]], ' \
              '"relationships": [["A Corp", "USES", "B Tool"], ["C Team", "PART_OF", "A Corp"], ["C Team", "US'
    result = GraphExtractor.parse(content)
    assert len(result.entities) == 3
    assert [(r.source, r.relationship, r.target) for r in result.relationships] == [
        ("A Corp", "USES", "B Tool"), ("C Team", "PART_OF", "A Corp")]


def test_parser_rejects_non_json():
    with pytest.raises(ExtractionError):
        GraphExtractor.parse("Sorry, I cannot help with that.")


def test_strip_reasoning():
    assert strip_reasoning("<think>a\nb</think>\nAnswer") == "Answer"
    assert strip_reasoning("reasoning without opening tag</think>Answer") == "Answer"
    assert strip_reasoning("Plain answer") == "Plain answer"


# ---------------------------------------------------------- normalization

def test_normalization():
    assert entity_key("The RMA Portal") == entity_key("rma  portal") == "rma portal"
    assert entity_key("Rahul's") == "rahul"
    assert entity_key("Node.js") == "node.js"
    assert normalize_entity_type("Programming Language") == "Technology"
    assert normalize_entity_type("web_framework") == "Technology"
    assert normalize_entity_type("something odd") == "Concept"
    assert normalize_relationship("reports to") == "REPORTS_TO"
    assert normalize_relationship("MENTIONS") == "REFERS_TO"          # reserved schema name
    assert normalize_relationship("1st-author; DROP") == "REL_1ST_AUTHOR_DROP"


# --------------------------------------------------------------- chunking

def test_chunker_keeps_sentences_whole_and_within_size():
    sentences = [f"Sentence number {i} talks about topic {i} in detail." for i in range(60)]
    chunker = TextChunker(chunk_size=40, chunk_overlap=10)
    chunks = chunker._chunk_text(" ".join(sentences))
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.split()) <= 40
        assert chunk.endswith(".")                         # no sentence cut in half
    # consecutive chunks overlap by whole sentences
    assert chunks[1].startswith(chunks[0].split(". ")[-1][:20])


def test_loader_ids_are_content_hashes():
    first = DocumentLoader.load_document(b"Alpha beta.", "a.txt")
    again = DocumentLoader.load_document(b"Alpha beta.", "renamed.txt")
    other = DocumentLoader.load_document(b"Something else.", "a.txt")
    assert first[0].id == again[0].id != other[0].id
    chunks = TextChunker().chunk_documents(first)
    assert chunks[0].chunk_id == f"{first[0].id}-p0-c0"     # deterministic -> idempotent upserts


# ------------------------------------------------------------ local graph

@pytest.fixture
def graph(tmp_path):
    store = LocalGraphStore(str(tmp_path / "kg.json"))
    store.add_extraction(make_chunk("c1", "people"), GraphExtraction(
        entities=[Entity(name="Rahul Sharma", type="Person"), Entity(name="Priya Mehta", type="Person"),
                  Entity(name="AI Team", type="Organization")],
        relationships=[Relationship(source="Rahul Sharma", relationship="REPORTS_TO", target="Priya Mehta"),
                       Relationship(source="Priya Mehta", relationship="MANAGES", target="AI Team")]))
    store.add_extraction(make_chunk("c2", "apps"), GraphExtraction(
        entities=[Entity(name="Rahul Sharma", type="Person"), Entity(name="AI Search", type="Product"),
                  Entity(name="RMA Portal", type="Product")],
        relationships=[Relationship(source="Rahul Sharma", relationship="DESIGNED", target="AI Search"),
                       Relationship(source="AI Search", relationship="PART_OF", target="RMA Portal")]))
    store.flush()
    return store


def test_multi_hop_expansion_keeps_direction_and_hop(graph):
    facts = {(f.source, f.relationship, f.target): f for f in graph.expand(["rma portal"], depth=3, limit=50)}
    assert facts[("AI Search", "PART_OF", "RMA Portal")].hop == 1
    assert facts[("Rahul Sharma", "DESIGNED", "AI Search")].hop == 2
    assert facts[("Rahul Sharma", "REPORTS_TO", "Priya Mehta")].hop == 3      # cross-document path
    assert facts[("Rahul Sharma", "DESIGNED", "AI Search")].chunk_ids == ["c2"]  # provenance
    assert all(f.hop <= 2 for f in graph.expand(["rma portal"], depth=2, limit=50))


def test_graph_persistence_and_stats(graph, tmp_path):
    reloaded = LocalGraphStore(str(tmp_path / "kg.json"))
    assert reloaded.stats() == {"documents": 2, "chunks": 2, "entities": 5, "relationships": 4}
    assert reloaded.chunks_mentioning(["rahul sharma"]) == {"c1": ["rahul sharma"], "c2": ["rahul sharma"]}


def test_delete_document_removes_provenance_and_orphans(graph):
    graph.delete_document("apps")
    assert graph.stats() == {"documents": 1, "chunks": 1, "entities": 3, "relationships": 2}
    assert "rma portal" not in graph.entities()


def test_builder_merges_first_names_into_known_people():
    known = {"rahul sharma": {"name": "Rahul Sharma", "type": "Person"}}
    extraction = GraphExtraction(
        entities=[Entity(name="Rahul", type="Person"), Entity(name="Priya Mehta", type="Person")],
        relationships=[Relationship(source="Rahul", relationship="REPORTS_TO", target="Priya Mehta")])
    resolved, renamed, merges = GraphBuilder._resolve_aliases(extraction, known)
    assert [(r.source, r.target) for r in resolved.relationships] == [("Rahul Sharma", "Priya Mehta")]


# --------------------------------------------------------------- retrieval

class FakeEmbedder:
    def embed_texts(self, texts):
        return [[1.0, 0.0] for _ in texts]   # all facts equally similar -> ranked by hop


class FakeVectorStore:
    embedder = FakeEmbedder()

    def __init__(self, chunks=None):
        self.chunks = chunks or {}

    def search_entities(self, texts):
        return []

    def get_chunks(self, ids):
        return {i: self.chunks[i] for i in ids if i in self.chunks}


def test_entity_linking_exact_and_first_name(graph):
    retriever = GraphRetriever(graph, FakeVectorStore())
    linked = retriever.link_entities("Who designed the AI search of the RMA Portal and whom does Rahul report to?")
    assert set(linked) == {"ai search", "rma portal", "rahul sharma"}
    assert linked["rahul sharma"]["match"] == "partial"


def test_retrieve_ranks_provenance_chunks(graph):
    context = GraphRetriever(graph, FakeVectorStore()).retrieve("Who manages the designer of the RMA Portal AI Search?")
    assert context.facts and context.chunk_ids[0] == "c2"


def test_rrf_fusion_marks_origins():
    chunk = lambda cid: {"chunk_id": cid, "text": cid, "metadata": {"filename": "f"}}
    service = HybridRAGService(FakeVectorStore({"g1": chunk("g1")}), None, None)
    vector_hits = [{**chunk("v1"), "score": 0.9}, {**chunk("g1"), "score": 0.5}, {**chunk("v2"), "score": 0.4}]
    fused = service._fuse(vector_hits, ["g1", "unknown"])
    assert [c["chunk_id"] for c in fused][:2] == ["g1", "v1"]       # found by both -> ranked first
    assert fused[0]["retrieval"] == "vector+graph" and fused[1]["retrieval"] == "vector"
