"""Embedding cache for NeoGPT.

Provides in-memory and disk caching for embeddings.
"""

import asyncio
import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingCache:
    """LRU cache for embeddings with optional disk persistence."""
    
    def __init__(
        self,
        max_size: int = 10000,
        disk_cache_path: str | Path | None = None,
        ttl: int = 86400 * 7,
    ):
        """Initialize embedding cache.
        
        Args:
            max_size: Maximum number of cached embeddings
            disk_cache_path: Path for disk cache (optional)
            ttl: Time-to-live in seconds for disk cache
        """
        self.max_size = max_size
        self.ttl = ttl
        
        self._memory_cache: dict[str, np.ndarray] = {}
        self._access_order: list[str] = []
        self._lock = asyncio.Lock()
        
        self._hits = 0
        self._misses = 0
        
        if disk_cache_path:
            self.disk_cache_path = Path(disk_cache_path)
            self.disk_cache_path.mkdir(parents=True, exist_ok=True)
        else:
            self.disk_cache_path = None
    
    def _hash_key(self, text: str) -> str:
        """Generate hash key for text.
        
        Args:
            text: Input text
            
        Returns:
            Hash string
        """
        return hashlib.sha256(text.encode()).hexdigest()
    
    async def get(self, text: str) -> np.ndarray | None:
        """Get embedding from cache.
        
        Args:
            text: Input text
            
        Returns:
            Cached embedding or None
        """
        key = self._hash_key(text)
        
        async with self._lock:
            if key in self._memory_cache:
                self._access_order.remove(key)
                self._access_order.append(key)
                self._hits += 1
                return self._memory_cache[key].copy()
        
        if self.disk_cache_path:
            disk_result = await self._get_from_disk(key)
            if disk_result is not None:
                async with self._lock:
                    await self._add_to_memory(key, disk_result)
                return disk_result
        
        self._misses += 1
        return None
    
    async def _get_from_disk(self, key: str) -> np.ndarray | None:
        """Get embedding from disk cache.
        
        Args:
            key: Hash key
            
        Returns:
            Cached embedding or None
        """
        if not self.disk_cache_path:
            return None
        
        cache_file = self.disk_cache_path / f"{key}.npy"
        
        if not cache_file.exists():
            return None
        
        try:
            import time
            mtime = cache_file.stat().st_mtime
            if time.time() - mtime > self.ttl:
                cache_file.unlink()
                return None
            
            return np.load(cache_file)
        except Exception as e:
            logger.warning(f"Failed to load from disk cache: {e}")
            return None
    
    async def set(self, text: str, embedding: np.ndarray) -> None:
        """Store embedding in cache.
        
        Args:
            text: Input text
            embedding: Embedding vector
        """
        key = self._hash_key(text)
        
        async with self._lock:
            await self._add_to_memory(key, embedding)
        
        if self.disk_cache_path:
            await self._save_to_disk(key, embedding)
    
    async def _add_to_memory(self, key: str, embedding: np.ndarray) -> None:
        """Add embedding to memory cache.
        
        Args:
            key: Hash key
            embedding: Embedding vector
        """
        if key in self._memory_cache:
            self._access_order.remove(key)
        elif len(self._memory_cache) >= self.max_size:
            oldest_key = self._access_order.pop(0)
            del self._memory_cache[oldest_key]
        
        self._memory_cache[key] = embedding.copy()
        self._access_order.append(key)
    
    async def _save_to_disk(self, key: str, embedding: np.ndarray) -> None:
        """Save embedding to disk cache.
        
        Args:
            key: Hash key
            embedding: Embedding vector
        """
        if not self.disk_cache_path:
            return
        
        cache_file = self.disk_cache_path / f"{key}.npy"
        
        try:
            np.save(cache_file, embedding)
        except Exception as e:
            logger.warning(f"Failed to save to disk cache: {e}")
    
    async def delete(self, text: str) -> bool:
        """Delete embedding from cache.
        
        Args:
            text: Input text
            
        Returns:
            True if deleted
        """
        key = self._hash_key(text)
        
        async with self._lock:
            if key in self._memory_cache:
                del self._memory_cache[key]
                self._access_order.remove(key)
                
                if self.disk_cache_path:
                    cache_file = self.disk_cache_path / f"{key}.npy"
                    if cache_file.exists():
                        cache_file.unlink()
                
                return True
        
        return False
    
    async def clear(self) -> None:
        """Clear all cached embeddings."""
        async with self._lock:
            self._memory_cache.clear()
            self._access_order.clear()
            self._hits = 0
            self._misses = 0
        
        if self.disk_cache_path and self.disk_cache_path.exists():
            for cache_file in self.disk_cache_path.glob("*.npy"):
                cache_file.unlink()
        
        logger.info("Embedding cache cleared")
    
    def size(self) -> int:
        """Get current cache size."""
        return len(self._memory_cache)
    
    def get_stats(self) -> dict[str, Any]:
        """Get cache statistics.
        
        Returns:
            Dictionary of cache statistics
        """
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        
        disk_size = 0
        if self.disk_cache_path and self.disk_cache_path.exists():
            disk_size = sum(f.stat().st_size for f in self.disk_cache_path.glob("*.npy"))
        
        return {
            "memory_size": len(self._memory_cache),
            "max_size": self.max_size,
            "disk_size_bytes": disk_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": hit_rate,
        }
    
    async def load_disk_cache(self) -> int:
        """Load disk cache into memory.
        
        Returns:
            Number of embeddings loaded
        """
        if not self.disk_cache_path or not self.disk_cache_path.exists():
            return 0
        
        count = 0
        async with self._lock:
            for cache_file in self.disk_cache_path.glob("*.npy"):
                try:
                    embedding = np.load(cache_file)
                    key = cache_file.stem
                    self._memory_cache[key] = embedding
                    self._access_order.append(key)
                    count += 1
                except Exception as e:
                    logger.warning(f"Failed to load {cache_file}: {e}")
        
        while len(self._memory_cache) > self.max_size:
            oldest_key = self._access_order.pop(0)
            del self._memory_cache[oldest_key]
        
        logger.info(f"Loaded {count} embeddings from disk cache")
        return count
    
    async def save_disk_cache(self) -> int:
        """Save memory cache to disk.
        
        Returns:
            Number of embeddings saved
        """
        if not self.disk_cache_path:
            return 0
        
        count = 0
        async with self._lock:
            for key, embedding in self._memory_cache.items():
                try:
                    cache_file = self.disk_cache_path / f"{key}.npy"
                    np.save(cache_file, embedding)
                    count += 1
                except Exception as e:
                    logger.warning(f"Failed to save {key} to disk: {e}")
        
        logger.info(f"Saved {count} embeddings to disk cache")
        return count


class EmbeddingDatabase:
    """Database for managing embedding collections."""
    
    def __init__(self, cache: EmbeddingCache):
        """Initialize embedding database.
        
        Args:
            cache: EmbeddingCache instance
        """
        self.cache = cache
    
    async def add_embedding(
        self,
        collection: str,
        text: str,
        embedding: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Add embedding to a collection.
        
        Args:
            collection: Collection name
            text: Original text
            embedding: Embedding vector
            metadata: Optional metadata
            
        Returns:
            Embedding ID
        """
        import uuid
        embedding_id = str(uuid.uuid4())
        
        await self.cache.set(text, embedding)
        
        return embedding_id
    
    async def search(
        self,
        collection: str,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search embeddings in a collection.
        
        Args:
            collection: Collection name
            query: Query text
            top_k: Number of results
            
        Returns:
            List of search results with metadata
        """
        return []


def create_cache(
    cache_type: str = "memory",
    max_size: int = 10000,
    cache_path: str | Path | None = None,
) -> EmbeddingCache:
    """Factory function to create an embedding cache.
    
    Args:
        cache_type: Type of cache ("memory" or "disk")
        max_size: Maximum cache size
        cache_path: Path for disk cache
        
    Returns:
        EmbeddingCache instance
    """
    if cache_type == "disk" and cache_path:
        return EmbeddingCache(max_size=max_size, disk_cache_path=cache_path)
    return EmbeddingCache(max_size=max_size)
