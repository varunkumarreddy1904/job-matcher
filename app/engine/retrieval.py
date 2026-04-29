import os
import faiss
import numpy as np
import logging
from app.config import settings

logger = logging.getLogger(__name__)

import threading

class FaissIndexManager:
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))
        self.index_path = settings.faiss_index_path
        self.dirty = False
        self._lock = threading.Lock()

    def add(self, candidate_id: int, vector: np.ndarray):
        if len(vector.shape) == 1:
            vector = np.expand_dims(vector, axis=0)
        
        ids = np.array([candidate_id], dtype=np.int64)
        with self._lock:
            self.index.add_with_ids(vector, ids)
            self.dirty = True

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        with self._lock:
            if self.index.ntotal == 0:
                return []
            
            if len(query.shape) == 1:
                query = np.expand_dims(query, axis=0)
                
            distances, indices = self.index.search(query, k)
            
            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx != -1:
                    results.append((int(idx), float(dist)))
                    
            return results

    def save(self):
        with self._lock:
            if self.dirty and self.index.ntotal > 0:
                os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
                faiss.write_index(self.index, self.index_path)
                self.dirty = False
                logger.info(f"Saved FAISS index to {self.index_path}")

    def load(self):
        with self._lock:
            if os.path.exists(self.index_path):
                try:
                    self.index = faiss.read_index(self.index_path)
                    self.dirty = False
                    logger.info(f"Loaded FAISS index from {self.index_path} with {self.index.ntotal} vectors")
                except Exception as e:
                    logger.error(f"Failed to load FAISS index: {e}")
                    self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(self.dimension))
            else:
                logger.info(f"No existing FAISS index found at {self.index_path}, starting fresh")

    def reload_from_path(self, path: str) -> None:
        new_index = faiss.read_index(path)
        with self._lock:
            self.index = new_index
            self.dirty = False
        logger.info(f"Hot-reloaded FAISS index from {path} with {new_index.ntotal} vectors")

    def size(self) -> int:
        with self._lock:
            return self.index.ntotal

faiss_manager = FaissIndexManager()
