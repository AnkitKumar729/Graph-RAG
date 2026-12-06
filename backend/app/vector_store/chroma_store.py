import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict, Any
from app.schemas.documents import Chunk
from app.core.config import settings
from app.embeddings.embedder import EmbeddingService

class ChromaVectorStore:
    """
    Manages vector storage and retrieval using ChromaDB.

    Two collections are kept:
      - chunks:   document chunks for semantic search
      - entities: names of knowledge-graph entities, used to link a question to graph nodes
    Both use cosine distance, so scores are reported as cosine similarity (1 - distance).
    """
    def __init__(self, embedder: EmbeddingService):
        # Initialize a persistent Chroma client
        self.client = chromadb.PersistentClient(
            path=settings.resolve_path(settings.CHROMA_PATH),
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self._get_collection(settings.CHROMA_COLLECTION)
        self.entity_collection = self._get_collection(settings.CHROMA_ENTITY_COLLECTION)
        self.embedder = embedder

    def _get_collection(self, name: str):
        return self.client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})

    # ------------------------------------------------------------------ chunks

    def has_document(self, document_id: str) -> bool:
        """True if chunks of this document (content hash) are already stored."""
        found = self.collection.get(where={"document_id": document_id}, limit=1, include=[])
        return bool(found["ids"])

    def add_chunks(self, chunks: List[Chunk]):
        """Embeds and upserts chunks (same chunk id -> overwritten, never duplicated)."""
        if not chunks:
            return

        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedder.embed_texts(texts)

        ids = [chunk.chunk_id for chunk in chunks]

        # Flatten metadata for Chroma (only strings, ints, floats allowed)
        metadatas = []
        for chunk in chunks:
            meta = {
                "document_id": chunk.document_id,
                "filename": chunk.metadata.filename,
                "file_type": chunk.metadata.file_type,
                "chunk_index": chunk.chunk_index,
            }
            if chunk.metadata.page_number is not None:
                meta["page_number"] = chunk.metadata.page_number
            metadatas.append(meta)

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )

    def search(self, query: str = None, top_k: int = None, query_embedding: List[float] = None) -> List[Dict[str, Any]]:
        """Searches for chunks semantically similar to the query (pass a pre-computed embedding to reuse it)."""
        if top_k is None:
            top_k = settings.VECTOR_TOP_K
        if query_embedding is None:
            query_embedding = self.embedder.embed_text(query)

        count = self.collection.count()
        if count == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count)
        )

        # Format results
        formatted_results = []
        for i in range(len(results['ids'][0])):
            distance = results['distances'][0][i]
            formatted_results.append({
                "chunk_id": results['ids'][0][i],
                "text": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "score": round(1.0 - distance, 4)
            })

        return formatted_results

    def get_chunks(self, chunk_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Fetches chunks by id (used for chunks reached through the knowledge graph)."""
        if not chunk_ids:
            return {}
        found = self.collection.get(ids=list(chunk_ids), include=["documents", "metadatas"])
        return {
            cid: {"chunk_id": cid, "text": text, "metadata": meta}
            for cid, text, meta in zip(found["ids"], found["documents"], found["metadatas"])
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        """One entry per ingested file, with its number of chunks and pages."""
        found = self.collection.get(include=["metadatas"])
        docs: Dict[str, Dict[str, Any]] = {}
        for meta in found["metadatas"]:
            doc = docs.setdefault(meta["document_id"], {
                "document_id": meta["document_id"],
                "filename": meta.get("filename"),
                "file_type": meta.get("file_type"),
                "chunks": 0,
                "pages": set(),
            })
            doc["chunks"] += 1
            if meta.get("page_number"):
                doc["pages"].add(meta["page_number"])
        return sorted(
            ({**doc, "pages": len(doc["pages"]) or 1} for doc in docs.values()),
            key=lambda d: d["filename"] or ""
        )

    def count(self) -> int:
        return self.collection.count()

    # ---------------------------------------------------------- entity index

    def add_entities(self, entities: Dict[str, Dict[str, str]]):
        """Upserts entity-name embeddings. `entities` maps normalized key -> {"name": ..., "type": ...}."""
        if not entities:
            return
        keys = list(entities)
        names = [entities[k]["name"] for k in keys]
        self.entity_collection.upsert(
            ids=keys,
            embeddings=self.embedder.embed_texts(names),
            documents=names,
            metadatas=[{"type": entities[k].get("type") or "Concept"} for k in keys]
        )

    def delete_entities(self, keys: List[str]):
        """Removes entities that are no longer in the graph (merged into another one or deleted with a document)."""
        if keys:
            self.entity_collection.delete(ids=list(keys))

    def search_entities(self, texts: List[str]) -> List[Dict[str, Any]]:
        """For each text (e.g. a phrase from the question) returns the closest entity and its similarity."""
        count = self.entity_collection.count()
        if count == 0 or not texts:
            return []
        results = self.entity_collection.query(
            query_embeddings=self.embedder.embed_texts(texts),
            n_results=1
        )
        matches = []
        for text, ids, names, distances in zip(texts, results["ids"], results["documents"], results["distances"]):
            if ids:
                matches.append({"text": text, "key": ids[0], "name": names[0], "score": round(1.0 - distances[0], 4)})
        return matches

    # ------------------------------------------------------------------ admin

    def reset(self):
        """Deletes all stored chunks and entity embeddings."""
        for name in (settings.CHROMA_COLLECTION, settings.CHROMA_ENTITY_COLLECTION):
            try:
                self.client.delete_collection(name)
            except Exception:
                pass
        self.collection = self._get_collection(settings.CHROMA_COLLECTION)
        self.entity_collection = self._get_collection(settings.CHROMA_ENTITY_COLLECTION)
