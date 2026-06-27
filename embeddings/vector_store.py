"""Vector store module for NeoGPT.

Provides FAISS-based vector storage with CRUD operations and similarity search.
"""

import asyncio
import json
import pickle
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from config import get_settings
from utils.logger import get_logger, LoggerMixin

logger = get_logger(__name__)


class VectorStore(LoggerMixin):
    """FAISS-based vector store for embeddings.
    
    Supports:
    - CRUD operations
    - Similarity search
    - Persistence
    - Multiple index types
    """
    
    def __init__(
        self,
        dimension: int | None = None,
        index_type: str = "FlatIP",
        save_path: str | Path | None = None,
        normalize: bool = True,
    ):
        """Initialize vector store.
        
        Args:
            dimension: Embedding dimension
            index_type: FAISS index type ("FlatIP", "FlatL2", "IVF", "HNSW")
            save_path: Path for persistence
            normalize: Whether to normalize vectors
        """
        settings = get_settings()
        
        self.dimension = dimension or settings.vector_store.dimension
        self.index_type = index_type
        self.save_path = Path(save_path or settings.vector_store.save_path)
        self.normalize = normalize
        
        self.save_path.mkdir(parents=True, exist_ok=True)
        
        self._index: faiss.Index | None = None
        self._id_map: dict[int, str] = {}
        self._reverse_map: dict[str, int] = {}
        self._next_id = 0
        self._lock = asyncio.Lock()
        
        self._init_index()
    
    def _init_index(self) -> None:
        """Initialize FAISS index based on index type."""
        if self.index_type == "FlatIP":
            self._index = faiss.IndexFlatIP(self.dimension)
        elif self.index_type == "FlatL2":
            self._index = faiss.IndexFlatL2(self.dimension)
        elif self.index_type == "IVF":
            nlist = min(100, max(10, self._next_id // 39))
            quantizer = faiss.IndexFlatL2(self.dimension)
            self._index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
        elif self.index_type == "HNSW":
            self._index = faiss.IndexHNSWFlat(self.dimension, 32)
        elif self.index_type == "HNSWSQ":
            self._index = faiss.IndexHNSWSQ(
                self.dimension, faiss.ScalarQuantizer.QT_8bit, 32
            )
        else:
            logger.warning(f"Unknown index type: {self.index_type}, using FlatIP")
            self._index = faiss.IndexFlatIP(self.dimension)
        
        logger.info(f"Initialized FAISS index: {self.index_type}, dimension={self.dimension}")
    
    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        """Normalize vectors to unit length.
        
        Args:
            vectors: Input vectors
            
        Returns:
            Normalized vectors
        """
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return vectors / norms
    
    async def add(
        self,
        vectors: np.ndarray,
        ids: list[str] | None = None,
        texts: list[str] | None = None,
    ) -> list[int]:
        """Add vectors to the store.
        
        Args:
            vectors: Array of vectors (n_vectors, dimension)
            ids: Optional list of string IDs
            texts: Optional list of original texts
            
        Returns:
            List of internal indices
        """
        async with self._lock:
            if vectors.ndim == 1:
                vectors = vectors.reshape(1, -1)
            
            if self.normalize:
                vectors = self._normalize(vectors.astype(np.float32))
            else:
                vectors = vectors.astype(np.float32)
            
            indices = []
            for i, vector in enumerate(vectors):
                idx = self._next_id
                self._id_map[idx] = ids[i] if ids else str(idx)
                self._reverse_map[self._id_map[idx]] = idx
                indices.append(idx)
                self._next_id += 1
            
            self._index.add(vectors)
            
            if texts:
                self._save_texts(indices, texts)
            
            logger.debug(f"Added {len(vectors)} vectors, total: {self._index.ntotal}")
            return indices
    
    def _save_texts(self, indices: list[int], texts: list[str]) -> None:
        """Save original texts for retrieved indices.
        
        Args:
            indices: Internal indices
            texts: Original texts
        """
        texts_path = self.save_path / "texts.json"
        
        all_texts = {}
        if texts_path.exists():
            with open(texts_path) as f:
                all_texts = json.load(f)
        
        for idx, text in zip(indices, texts):
            all_texts[str(idx)] = text
        
        with open(texts_path, "w") as f:
            json.dump(all_texts, f)
    
    async def search(
        self,
        query_vector: np.ndarray,
        k: int = 5,
        threshold: float | None = None,
    ) -> list[tuple[str, float, int]]:
        """Search for nearest neighbors.
        
        Args:
            query_vector: Query vector
            k: Number of results
            threshold: Minimum similarity threshold
            
        Returns:
            List of (id, score, index) tuples
        """
        async with self._lock:
            if query_vector.ndim == 1:
                query_vector = query_vector.reshape(1, -1)
            
            if self.normalize:
                query_vector = self._normalize(query_vector.astype(np.float32))
            else:
                query_vector = query_vector.astype(np.float32)
            
            k = min(k, self._index.ntotal)
            if k <= 0:
                return []
            
            distances, indices = self._index.search(query_vector, k)
            
            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx < 0:
                    continue
                
                score = float(dist)
                if threshold and score < threshold:
                    continue
                
                doc_id = self._id_map.get(int(idx), str(idx))
                results.append((doc_id, score, int(idx)))
            
            return results
    
    async def search_batch(
        self,
        query_vectors: np.ndarray,
        k: int = 5,
        threshold: float | None = None,
    ) -> list[list[tuple[str, float, int]]]:
        """Batch search for nearest neighbors.
        
        Args:
            query_vectors: Array of query vectors
            k: Number of results per query
            threshold: Minimum similarity threshold
            
        Returns:
            List of result lists, one per query
        """
        async with self._lock:
            if query_vectors.ndim == 1:
                query_vectors = query_vectors.reshape(1, -1)
            
            if self.normalize:
                query_vectors = self._normalize(query_vectors.astype(np.float32))
            else:
                query_vectors = query_vectors.astype(np.float32)
            
            k = min(k, self._index.ntotal)
            if k <= 0:
                return [[] for _ in query_vectors]
            
            distances, indices = self._index.search(query_vectors, k)
            
            all_results = []
            for dists, idxs in zip(distances, indices):
                results = []
                for dist, idx in zip(dists, idxs):
                    if idx < 0:
                        continue
                    
                    score = float(dist)
                    if threshold and score < threshold:
                        continue
                    
                    doc_id = self._id_map.get(int(idx), str(idx))
                    results.append((doc_id, score, int(idx)))
                all_results.append(results)
            
            return all_results
    
    async def delete(self, ids: list[str]) -> int:
        """Delete vectors by ID.
        
        Note: FAISS doesn't support efficient deletion. This marks IDs as deleted.
        
        Args:
            ids: List of IDs to delete
            
        Returns:
            Number of deleted vectors
        """
        async with self._lock:
            deleted = 0
            for id in ids:
                if id in self._reverse_map:
                    idx = self._reverse_map[id]
                    del self._id_map[idx]
                    del self._reverse_map[id]
                    deleted += 1
            
            logger.debug(f"Marked {deleted} vectors for deletion")
            return deleted
    
    async def update(
        self,
        ids: list[str],
        vectors: np.ndarray,
    ) -> int:
        """Update vectors by ID.
        
        Note: FAISS doesn't support efficient updates. Vectors are re-added.
        
        Args:
            ids: List of IDs to update
            vectors: New vectors
            
        Returns:
            Number of updated vectors
        """
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        
        await self.delete(ids)
        return len(await self.add(vectors, ids))
    
    async def get_vector(self, id: str) -> np.ndarray | None:
        """Get vector by ID.
        
        Args:
            id: Vector ID
            
        Returns:
            Vector or None if not found
        """
        async with self._lock:
            if id not in self._reverse_map:
                return None
            
            idx = self._reverse_map[id]
            return None
    
    async def get_text(self, id: str) -> str | None:
        """Get original text by ID.
        
        Args:
            id: Vector ID
            
        Returns:
            Original text or None
        """
        texts_path = self.save_path / "texts.json"
        
        if not texts_path.exists():
            return None
        
        with open(texts_path) as f:
            texts = json.load(f)
        
        for idx_str, text in texts.items():
            if idx_str in self._reverse_map:
                if self._id_map.get(int(idx_str)) == id:
                    return text
        
        return None
    
    def count(self) -> int:
        """Get total number of vectors.
        
        Returns:
            Number of vectors
        """
        if self._index is None:
            return 0
        return self._index.ntotal
    
    async def save(self, name: str = "index") -> None:
        """Save index and metadata to disk.
        
        Args:
            name: Name for the saved files
        """
        async with self._lock:
            base_path = self.save_path / name
            base_path.mkdir(parents=True, exist_ok=True)
            
            if self._index is not None:
                index_path = base_path / "index.faiss"
                faiss.write_index(self._index, str(index_path))
            
            metadata = {
                "dimension": self.dimension,
                "index_type": self.index_type,
                "next_id": self._next_id,
                "id_map": self._id_map,
                "reverse_map": self._reverse_map,
            }
            
            metadata_path = base_path / "metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(metadata, f)
            
            logger.info(f"Saved index to {base_path}")
    
    async def load(self, name: str = "index") -> bool:
        """Load index and metadata from disk.
        
        Args:
            name: Name of the saved files
            
        Returns:
            True if loaded successfully
        """
        base_path = self.save_path / name
        
        index_path = base_path / "index.faiss"
        metadata_path = base_path / "metadata.json"
        
        if not index_path.exists() or not metadata_path.exists():
            logger.warning(f"No saved index found at {base_path}")
            return False
        
        async with self._lock:
            self._index = faiss.read_index(str(index_path))
            
            with open(metadata_path) as f:
                metadata = json.load(f)
            
            self.dimension = metadata.get("dimension", self.dimension)
            self.index_type = metadata.get("index_type", self.index_type)
            self._next_id = metadata.get("next_id", 0)
            self._id_map = metadata.get("id_map", {})
            self._reverse_map = metadata.get("reverse_map", {})
            
            logger.info(f"Loaded index from {base_path}")
            return True
    
    async def clear(self) -> None:
        """Clear all vectors and reset the index."""
        async with self._lock:
            self._init_index()
            self._id_map.clear()
            self._reverse_map.clear()
            self._next_id = 0
            
            texts_path = self.save_path / "texts.json"
            if texts_path.exists():
                texts_path.unlink()
            
            logger.info("Vector store cleared")
    
    def get_stats(self) -> dict[str, Any]:
        """Get vector store statistics.
        
        Returns:
            Dictionary of statistics
        """
        return {
            "dimension": self.dimension,
            "index_type": self.index_type,
            "total_vectors": self.count(),
            "save_path": str(self.save_path),
        }


class VectorStoreManager:
    """Manager for multiple vector stores."""
    
    def __init__(self, base_path: str | Path | None = None):
        """Initialize vector store manager.
        
        Args:
            base_path: Base path for all stores
        """
        settings = get_settings()
        self.base_path = Path(base_path or settings.vector_store.save_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        
        self._stores: dict[str, VectorStore] = {}
        self._lock = asyncio.Lock()
    
    async def get_store(
        self,
        name: str,
        dimension: int | None = None,
        index_type: str = "FlatIP",
    ) -> VectorStore:
        """Get or create a vector store.
        
        Args:
            name: Store name
            dimension: Embedding dimension
            index_type: FAISS index type
            
        Returns:
            VectorStore instance
        """
        async with self._lock:
            if name not in self._stores:
                store_path = self.base_path / name
                settings = get_settings()
                
                self._stores[name] = VectorStore(
                    dimension=dimension or settings.vector_store.dimension,
                    index_type=index_type,
                    save_path=store_path,
                )
                
                await self._stores[name].load()
            
            return self._stores[name]
    
    async def delete_store(self, name: str) -> bool:
        """Delete a vector store.
        
        Args:
            name: Store name
            
        Returns:
            True if deleted
        """
        async with self._lock:
            if name in self._stores:
                del self._stores[name]
                
                store_path = self.base_path / name
                if store_path.exists():
                    import shutil
                    shutil.rmtree(store_path)
                
                return True
            return False
    
    async def list_stores(self) -> list[str]:
        """List all available stores.
        
        Returns:
            List of store names
        """
        return [p.name for p in self.base_path.iterdir() if p.is_dir()]
    
    async def save_all(self) -> None:
        """Save all open stores."""
        for name, store in self._stores.items():
            await store.save(name)
    
    async def close_all(self) -> None:
        """Close all stores and clear memory."""
        await self.save_all()
        self._stores.clear()


_global_manager: VectorStoreManager | None = None


async def get_vector_store_manager() -> VectorStoreManager:
    """Get global vector store manager.
    
    Returns:
        VectorStoreManager instance
    """
    global _global_manager
    
    if _global_manager is None:
        _global_manager = VectorStoreManager()
    
    return _global_manager
