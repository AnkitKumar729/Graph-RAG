from pydantic import BaseModel, Field
from typing import List, Optional

class Entity(BaseModel):
    name: str = Field(description="The normalized name of the entity, e.g., 'PostgreSQL', 'Django', 'John Doe'")
    type: str = Field(description="The type of the entity, e.g., 'Technology', 'Person', 'Organization', 'Product', 'Concept', 'Location', 'Event'")

class Relationship(BaseModel):
    source: str = Field(description="The name of the source entity")
    relationship: str = Field(description="The type of relationship, UPPERCASE_WITH_UNDERSCORES, e.g., 'USES_DATABASE', 'WORKS_AT'")
    target: str = Field(description="The name of the target entity")

class GraphExtraction(BaseModel):
    entities: List[Entity] = Field(default_factory=list)
    relationships: List[Relationship] = Field(default_factory=list)

class GraphFact(BaseModel):
    """A directed (source)-[relationship]->(target) triple retrieved from the knowledge graph."""
    source: str
    relationship: str
    target: str
    source_type: Optional[str] = None
    target_type: Optional[str] = None
    hop: int = 1                                         # distance from the entities linked in the question
    chunk_ids: List[str] = Field(default_factory=list)   # provenance: chunks the fact was extracted from
    label: Optional[str] = None                          # citation label used in the prompt, e.g. "F1"

    def as_text(self) -> str:
        return f"{self.source} -[{self.relationship}]-> {self.target}"
