import logging
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)

class EmbeddingService:
    _instance: Optional['EmbeddingService'] = None
    _model = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(EmbeddingService, cls).__new__(cls)
        return cls._instance

    def load_model(self, model_name: str = "all-MiniLM-L6-v2"):
        if self._model is None:
            logger.info(f"Loading embedding model {model_name} (this may take a while on first run)...")
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name)
            logger.info("Embedding model loaded.")

    def embed(self, text: str) -> np.ndarray:
        if self._model is None:
            from app.core.exceptions import ModelNotLoadedError
            raise ModelNotLoadedError("Embedding model not loaded. Call load_model() first.")
        # L2-normalize embeddings before inserting to FAISS so inner-product search is cosine similarity.
        vector = self._model.encode(text, normalize_embeddings=True)
        return np.array(vector, dtype=np.float32)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from app.core.exceptions import ModelNotLoadedError
            raise ModelNotLoadedError("Embedding model not loaded. Call load_model() first.")
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return np.array(vectors, dtype=np.float32)
