from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from app.schemas.graph import GraphFact

class Source(BaseModel):
    document: str
    page: Optional[int] = None
    chunk_id: str
    label: Optional[str] = None      # citation label used in the prompt, e.g. "S1"
    retrieval: str = "vector"        # "vector", "graph" or "vector+graph"
    score: Optional[float] = None    # cosine similarity to the question (vector hits)
    snippet: Optional[str] = None

class AnswerCheck(BaseModel):
    """Result of the second LLM call that checks the answer against the context."""
    supported: bool
    problem: str = ""                       # the unsupported claim, in one sentence
    original_answer: Optional[str] = None   # the answer before the unsupported claims were removed
    fixed_answer: Optional[str] = None

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)

class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    mode: str = "hybrid"                                      # "hybrid" or "vector"
    entities: List[str] = Field(default_factory=list)         # graph entities linked from the question
    graph_facts: List[GraphFact] = Field(default_factory=list)
    graph: List[Dict[str, Any]] = Field(default_factory=list) # Cytoscape.js elements of the reasoning subgraph
    timings: Dict[str, float] = Field(default_factory=dict)   # milliseconds per pipeline stage
    check: Optional[AnswerCheck] = None                        # None when the answer was not checked
