import os
import hashlib
from typing import List
from io import BytesIO
import pymupdf as fitz  # PyMuPDF (fitz alias deprecated — use pymupdf)
import docx
from bs4 import BeautifulSoup
import markdown
from app.schemas.documents import Document, DocumentMetadata

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".md"}

class DocumentLoader:
    """
    Handles loading of different document formats and extracting text and metadata.
    Supported formats: .pdf, .txt, .docx, .md
    """

    @staticmethod
    def document_id(file_content: bytes) -> str:
        """Stable id derived from the file content — the same file always gets the same id."""
        return hashlib.sha256(file_content).hexdigest()[:16]

    @staticmethod
    def load_document(file_content: bytes, filename: str) -> List[Document]:
        """
        Main entry point for loading a document. Routes to specific loaders based on extension.
        Returns a list of Documents (e.g., one per page for PDFs, or one total for TXT).
        All Documents of one file share the same content-hash id.
        """
        ext = os.path.splitext(filename)[1].lower()

        if ext == '.pdf':
            documents = DocumentLoader._load_pdf(file_content, filename)
        elif ext == '.txt':
            documents = DocumentLoader._load_txt(file_content, filename)
        elif ext == '.docx':
            documents = DocumentLoader._load_docx(file_content, filename)
        elif ext == '.md':
            documents = DocumentLoader._load_markdown(file_content, filename)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

        doc_id = DocumentLoader.document_id(file_content)
        for document in documents:
            document.id = doc_id
        return documents

    @staticmethod
    def _decode(file_content: bytes) -> str:
        try:
            return file_content.decode("utf-8-sig")
        except UnicodeDecodeError:
            return file_content.decode("latin-1")

    @staticmethod
    def _load_pdf(file_content: bytes, filename: str) -> List[Document]:
        documents = []
        doc = fitz.open(stream=file_content, filetype="pdf")
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text").strip()

            if text:
                metadata = DocumentMetadata(
                    filename=filename,
                    file_type="pdf",
                    page_number=page_num + 1
                )
                documents.append(Document(text=text, metadata=metadata))
        doc.close()
        return documents

    @staticmethod
    def _load_txt(file_content: bytes, filename: str) -> List[Document]:
        text = DocumentLoader._decode(file_content).strip()
        metadata = DocumentMetadata(
            filename=filename,
            file_type="txt"
        )
        return [Document(text=text, metadata=metadata)] if text else []

    @staticmethod
    def _load_docx(file_content: bytes, filename: str) -> List[Document]:
        doc = docx.Document(BytesIO(file_content))
        parts = [para.text for para in doc.paragraphs]
        # Tables are not part of doc.paragraphs, so they are read separately (one line per row)
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        text = "\n".join(parts).strip()
        metadata = DocumentMetadata(
            filename=filename,
            file_type="docx"
        )
        return [Document(text=text, metadata=metadata)] if text else []

    @staticmethod
    def _load_markdown(file_content: bytes, filename: str) -> List[Document]:
        text_md = DocumentLoader._decode(file_content)
        # Convert MD to HTML and extract text
        html = markdown.markdown(text_md, extensions=["tables"])
        soup = BeautifulSoup(html, "html.parser")
        text = soup.get_text(separator="\n").strip()

        metadata = DocumentMetadata(
            filename=filename,
            file_type="md"
        )
        return [Document(text=text, metadata=metadata)] if text else []
