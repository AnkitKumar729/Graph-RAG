import os
import logging
from typing import List

# Keep model loading quiet (no download/progress bars in server and CLI output)
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from sentence_transformers import SentenceTransformer
from app.core.config import settings

logger = logging.getLogger(__name__)

class EmbeddingService:
    """
    Handles generation of vector embeddings for text.
    Uses sentence-transformers for local, fast, open-source embeddings.
    """
    def __init__(self):
        # Load the model specified in the config
        # "all-MiniLM-L6-v2" produces 384-dimensional vectors.
        try:
            # Use the locally cached copy first (fast start, works offline) ...
            self.model = SentenceTransformer(settings.EMBEDDING_MODEL, local_files_only=True)

        except Exception:
            # ... and download it from the Hugging Face Hub on first use.
            logger.info("Downloading embedding model %s ...", settings.EMBEDDING_MODEL)
            self.model = SentenceTransformer(settings.EMBEDDING_MODEL)

    @property
    def max_tokens(self) -> int:
        return self.model.max_seq_length

    def embed_text(self, text: str) -> List[float]:
        """Generate an embedding for a single piece of text."""
        # The model returns a numpy array, we convert to python list for generic DB insertion
        
        vector = self.model.encode(text, normalize_embeddings=True, show_progress_bar=False)
        return vector.tolist()

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts (batched for speed)."""
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()
