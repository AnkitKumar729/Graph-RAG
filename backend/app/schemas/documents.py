from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional
import uuid

class DocumentMetadata(BaseModel):
    filename: str
    file_type: str
    page_number: Optional[int] = None
    custom_meta: Dict[str, Any] = Field(default_factory=dict)

class Document(BaseModel):
    # For uploaded files this is a hash of the file content, shared by all pages of the file.
    # Re-uploading the same file therefore maps to the same id (no duplicate chunks).
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    metadata: DocumentMetadata

class Chunk(BaseModel):
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    text: str
    metadata: DocumentMetadata
    chunk_index: int = 0
