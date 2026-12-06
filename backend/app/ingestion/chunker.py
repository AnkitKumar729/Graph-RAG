import re
from typing import List
from app.core.config import settings
from app.schemas.documents import Document, Chunk

# Sentence ends (. ! ? followed by whitespace) and blank lines (paragraph breaks).
# Single newlines are NOT treated as boundaries because PDF text wraps lines mid-sentence.
_SENTENCE_BOUNDARY = re.compile(r'(?<=[.!?])\s+|\n\s*\n')

class TextChunker:
    """
    Splits documents into smaller chunks while preserving metadata.

    Chunks are built from whole sentences (up to `chunk_size` words) and consecutive
    chunks share up to `chunk_overlap` words of complete sentences, so no sentence is cut
    in half — which keeps both the embeddings and the LLM entity extraction coherent.
    """
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = settings.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap
        if self.chunk_overlap >= self.chunk_size:
            self.chunk_overlap = self.chunk_size // 4

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        chunks = []
        for doc in documents:
            page = doc.metadata.page_number or 0
            for idx, text_chunk in enumerate(self._chunk_text(doc.text)):
                chunks.append(
                    Chunk(
                        # Deterministic id: re-ingesting the same file overwrites instead of duplicating
                        chunk_id=f"{doc.id}-p{page}-c{idx}",
                        document_id=doc.id,
                        text=text_chunk,
                        metadata=doc.metadata,
                        chunk_index=idx
                    )
                )
        return chunks

    def _chunk_text(self, text: str) -> List[str]:
        # 1. Split into sentences; very long "sentences" (e.g. tables) are split into word windows
        units: List[List[str]] = []
        for sentence in _SENTENCE_BOUNDARY.split(text):
            words = sentence.split()
            if not words:
                continue
            if len(words) <= self.chunk_size:
                units.append(words)
            else:
                step = self.chunk_size - self.chunk_overlap
                for i in range(0, len(words), step):
                    units.append(words[i:i + self.chunk_size])
                    if i + self.chunk_size >= len(words):
                        break

        # 2. Pack sentences into chunks of at most chunk_size words
        chunks: List[str] = []
        current: List[List[str]] = []
        current_len = 0
        for unit in units:
            if current and current_len + len(unit) > self.chunk_size:
                chunks.append(" ".join(w for u in current for w in u))
                # Carry trailing whole sentences over as overlap
                overlap: List[List[str]] = []
                overlap_len = 0
                for prev in reversed(current):
                    if overlap_len + len(prev) > self.chunk_overlap:
                        break
                    overlap.insert(0, prev)
                    overlap_len += len(prev)
                # Never let the overlap push a chunk past the embedder's window
                if overlap_len + len(unit) > self.chunk_size:
                    overlap, overlap_len = [], 0
                current, current_len = overlap, overlap_len
            current.append(unit)
            current_len += len(unit)

        if current:
            chunks.append(" ".join(w for u in current for w in u))
        return chunks
