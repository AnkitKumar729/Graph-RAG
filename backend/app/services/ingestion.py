import time
from typing import Any, Callable, Dict, Optional
from app.ingestion.loaders import DocumentLoader
from app.ingestion.chunker import TextChunker
from app.vector_store.chroma_store import ChromaVectorStore
from app.graph.graph_builder import GraphBuilder

class IngestionService:
    """
    Document ingestion pipeline shared by the API and the CLI:
    load -> chunk -> LLM graph extraction -> knowledge graph -> embeddings -> vector store.
    """
    def __init__(self, chunker: TextChunker, vector_store: ChromaVectorStore, graph_builder: GraphBuilder):
        self.chunker = chunker
        self.vector_store = vector_store
        self.graph_builder = graph_builder

    def ingest(self, content: bytes, filename: str, force: bool = False,
               on_progress: Optional[Callable] = None) -> Dict[str, Any]:
        started = time.perf_counter()

        # 1. Load document pages / sections
        try:
            documents = DocumentLoader.load_document(content, filename)
        except Exception as e:  # damaged or locked files: each parser raises its own error types
            raise ValueError(f"Could not read {filename}: {e}") from e
        if not documents:
            raise ValueError("No text could be extracted from the document")
        document_id = documents[0].id

        # Identical content was already ingested -> nothing to do (unless forced)
        if self.vector_store.has_document(document_id):
            if not force:
                return {
                    "message": "Document already ingested (identical content) - skipped",
                    "filename": filename,
                    "document_id": document_id,
                    "skipped": True,
                }
            self.delete(document_id)

        # 2. Chunk
        chunks = self.chunker.chunk_documents(documents)

        # 3. Build Knowledge Graph (LLM extraction)
        graph = self.graph_builder.process_chunks(chunks, on_progress=on_progress)

        # 4. Store embeddings in Chroma (last, so a crash above leaves the document "not ingested")
        self.vector_store.add_chunks(chunks)
        self.vector_store.add_entities(graph["entity_index"])
        self.vector_store.delete_entities(graph["merged_keys"])

        return {
            "message": "Document processed successfully",
            "filename": filename,
            "document_id": document_id,
            "documents_extracted": len(documents),
            "chunks_created": len(chunks),
            "entities_extracted": graph["entities"],
            "relationships_extracted": graph["relationships"],
            "failed_chunks": graph["failed_chunks"],
            "aliases": graph["aliases"],
            "skipped": False,
            "seconds": round(time.perf_counter() - started, 2),
        }

    def delete(self, document_id: str):
        """Removes a document from both the vector store and the knowledge graph."""
        graph_store = self.graph_builder.graph_store
        entities_before = set(graph_store.entities())
        self.vector_store.collection.delete(where={"document_id": document_id})
        graph_store.delete_document(document_id)
        # search_entities returns one match per phrase, so a dead entity could hide a live one
        self.vector_store.delete_entities(entities_before - set(graph_store.entities()))
