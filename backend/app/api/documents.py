import os
import logging
from fastapi import APIRouter, File, UploadFile, HTTPException
from app.ingestion.loaders import SUPPORTED_EXTENSIONS
from app.services.dependencies import get_ingestion_service, get_vector_store

logger = logging.getLogger(__name__)

router = APIRouter()

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # the file is held in memory and every chunk costs one LLM call
# shortcut: the server has already written the whole upload to a temp file when this limit is checked,
# so it protects memory and the LLM budget but not disk space; set a proxy body limit if this ever goes public

# Plain `def` endpoints: FastAPI runs them in a worker thread, so the slow parts
# (LLM extraction, embeddings) do not block the event loop for other requests.

@router.post("/upload")
def upload_document(file: UploadFile = File(...), force: bool = False):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    # Validate file extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File is larger than the {MAX_UPLOAD_BYTES // 1024 ** 2} MB limit")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        return get_ingestion_service().ingest(content, file.filename, force=force)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Ingestion failed for %s", file.filename)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")


@router.get("")
def list_documents():
    """Ingested documents with their number of chunks and pages."""
    return get_vector_store().list_documents()


@router.delete("/{document_id}")
def delete_document(document_id: str):
    """Removes a document from the vector store and the knowledge graph."""
    if not get_vector_store().has_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found")
    get_ingestion_service().delete(document_id)
    return {"message": "Document deleted", "document_id": document_id}
