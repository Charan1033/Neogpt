"""Embeddings module for NeoGPT.

Provides embedding generation, caching, and batch processing.
"""

from embeddings.generator import EmbeddingGenerator, get_embedding_generator
from embeddings.cache import EmbeddingCache
from embeddings.model import EmbeddingModel

__all__ = [
    "EmbeddingGenerator",
    "get_embedding_generator",
    "EmbeddingCache",
    "EmbeddingModel",
]
