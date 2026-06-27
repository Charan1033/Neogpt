"""Embedding generator for NeoGPT.

Provides async embedding generation with batch processing and caching.
"""

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tenacity import retry as async_retry, stop_after_attempt, wait_exponential

from config import get_settings
from embeddings.cache import EmbeddingCache
from utils.logger import get_logger, LoggerMixin

logger = get_logger(__name__)


class EmbeddingGenerator(LoggerMixin):
    """Async embedding generator with batch processing and caching."""
    
    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        cache_size: int = 10000,
        batch_size: int = 32,
    ):
        """Initialize embedding generator.
        
        Args:
            model_name: Sentence-transformers model name
            device: Device to use ("cuda", "cpu", or "mps")
            cache_size: Size of the embedding cache
            batch_size: Batch size for inference
        """
        settings = get_settings()
        
        self.model_name = model_name or settings.embeddings.model_name
        self.device = device or self._get_device()
        self.batch_size = batch_size or settings.embeddings.batch_size
        self.cache = EmbeddingCache(max_size=cache_size)
        
        self._model: SentenceTransformer | None = None
        self._embedding_dim: int | None = None
        self._initialized = False
        self._lock = asyncio.Lock()
    
    def _get_device(self) -> str:
        """Get appropriate device for embedding model.
        
        Returns:
            Device string
        """
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    
    async def initialize(self) -> None:
        """Initialize the embedding model."""
        if self._initialized:
            return
        
        async with self._lock:
            if self._initialized:
                return
            
            self.logger.info(f"Loading embedding model: {self.model_name}")
            
            loop = asyncio.get_event_loop()
            self._model = await loop.run_in_executor(
                None,
                lambda: SentenceTransformer(self.model_name, device=self.device),
            )
            
            self._embedding_dim = self._model.get_sentence_embedding_dimension()
            self._initialized = True
            
            self.logger.info(
                f"Embedding model loaded: {self.model_name}, "
                f"dimension: {self._embedding_dim}, device: {self.device}"
            )
    
    @property
    def embedding_dim(self) -> int:
        """Get embedding dimension."""
        if self._embedding_dim is None:
            raise RuntimeError("Embedding model not initialized")
        return self._embedding_dim
    
    @async_retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    async def generate_embedding(self, text: str, normalize: bool = True) -> np.ndarray:
        """Generate embedding for a single text.
        
        Args:
            text: Input text
            normalize: Whether to normalize the embedding
            
        Returns:
            Embedding vector
        """
        await self.initialize()
        
        cached = await self.cache.get(text)
        if cached is not None:
            return cached
        
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None,
            lambda: self._model.encode(
                text,
                normalize_embeddings=normalize,
                show_progress_bar=False,
            ),
        )
        
        embedding = np.array(embedding)
        await self.cache.set(text, embedding)
        
        return embedding
    
    async def generate_embeddings(
        self,
        texts: list[str],
        normalize: bool = True,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Generate embeddings for multiple texts.
        
        Args:
            texts: List of input texts
            normalize: Whether to normalize embeddings
            show_progress: Whether to show progress bar
            
        Returns:
            Array of embeddings
        """
        await self.initialize()
        
        uncached_texts: list[str] = []
        uncached_indices: list[int] = []
        results = [None] * len(texts)
        
        for i, text in enumerate(texts):
            cached = await self.cache.get(text)
            if cached is not None:
                results[i] = cached
            else:
                uncached_texts.append(text)
                uncached_indices.append(i)
        
        if uncached_texts:
            loop = asyncio.get_event_loop()
            
            all_embeddings = []
            for i in range(0, len(uncached_texts), self.batch_size):
                batch = uncached_texts[i:i + self.batch_size]
                embeddings = await loop.run_in_executor(
                    None,
                    lambda b=batch: self._model.encode(
                        b,
                        normalize_embeddings=normalize,
                        show_progress_bar=show_progress,
                        batch_size=self.batch_size,
                    ),
                )
                all_embeddings.append(embeddings)
            
            embeddings_array = np.vstack(all_embeddings)
            
            for idx, emb in zip(uncached_indices, embeddings_array):
                results[idx] = emb
                await self.cache.set(texts[idx], emb)
        
        return np.vstack(results)
    
    async def compute_similarity(
        self,
        text1: str,
        text2: str,
        method: str = "cosine",
    ) -> float:
        """Compute similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            method: Similarity method ("cosine", "dot")
            
        Returns:
            Similarity score
        """
        emb1 = await self.generate_embedding(text1, normalize=True)
        emb2 = await self.generate_embedding(text2, normalize=True)
        
        if method == "cosine":
            return float(np.dot(emb1, emb2))
        elif method == "dot":
            return float(np.dot(emb1, emb2))
        else:
            raise ValueError(f"Unknown similarity method: {method}")
    
    async def find_similar(
        self,
        query: str,
        texts: list[str],
        top_k: int = 5,
        threshold: float = 0.0,
    ) -> list[tuple[int, float]]:
        """Find most similar texts to a query.
        
        Args:
            query: Query text
            texts: List of candidate texts
            top_k: Number of top results to return
            threshold: Minimum similarity threshold
            
        Returns:
            List of (index, similarity_score) tuples
        """
        query_emb = await self.generate_embedding(query, normalize=True)
        text_embs = await self.generate_embeddings(texts, normalize=True)
        
        similarities = np.dot(text_embs, query_emb)
        
        if threshold > 0:
            mask = similarities >= threshold
            indices = np.where(mask)[0]
            scores = similarities[mask]
        else:
            indices = np.argsort(similarities)[::-1][:top_k]
            scores = similarities[indices]
        
        return [(int(idx), float(score)) for idx, score in zip(indices, scores) if score >= threshold][:top_k]
    
    async def clear_cache(self) -> None:
        """Clear the embedding cache."""
        await self.cache.clear()
        self.logger.info("Embedding cache cleared")
    
    async def close(self) -> None:
        """Close the embedding model and release resources."""
        if self._model is not None:
            del self._model
            self._model = None
            self._initialized = False
            self.logger.info("Embedding model closed")
    
    def get_cache_stats(self) -> dict[str, Any]:
        """Get cache statistics.
        
        Returns:
            Dictionary of cache statistics
        """
        return self.cache.get_stats()


_global_generator: EmbeddingGenerator | None = None


async def get_embedding_generator() -> EmbeddingGenerator:
    """Get global embedding generator instance.
    
    Returns:
        EmbeddingGenerator instance
    """
    global _global_generator
    
    if _global_generator is None:
        settings = get_settings()
        _global_generator = EmbeddingGenerator(
            model_name=settings.embeddings.model_name,
            batch_size=settings.embeddings.batch_size,
        )
        await _global_generator.initialize()
    
    return _global_generator


async def close_embedding_generator() -> None:
    """Close global embedding generator."""
    global _global_generator
    
    if _global_generator is not None:
        await _global_generator.close()
        _global_generator = None
