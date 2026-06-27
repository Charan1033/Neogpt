"""Retriever for RAG pipeline.

Provides hybrid retrieval combining semantic and keyword search.
"""

import asyncio
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from embeddings import EmbeddingGenerator
from embeddings.vector_store import VectorStore, VectorStoreManager
from tokenizer import load_tokenizer
from utils.logger import get_logger, LoggerMixin

logger = get_logger(__name__)


class Retriever(ABC):
    """Abstract base class for retrievers."""
    
    @abstractmethod
    async def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search for relevant documents.
        
        Args:
            query: Query string
            top_k: Number of results
            
        Returns:
            List of search results
        """
        pass
    
    @abstractmethod
    async def add_documents(
        self,
        documents: list[dict[str, Any]],
    ) -> None:
        """Add documents to the index.
        
        Args:
            documents: List of document dictionaries with 'text' key
        """
        pass


class VectorRetriever(Retriever):
    """Vector-based semantic retriever."""
    
    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        vector_store: VectorStore | None = None,
    ):
        """Initialize vector retriever.
        
        Args:
            embedding_generator: Embedding generator
            vector_store: Vector store instance
        """
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store or VectorStore(
            dimension=embedding_generator.embedding_dim
        )
        self._documents: dict[int, dict[str, Any]] = {}
        self._lock = asyncio.Lock()
    
    async def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search using vector similarity."""
        query_embedding = await self.embedding_generator.generate_embedding(query)
        
        results = await self.vector_store.search(
            query_vector=query_embedding,
            k=top_k,
        )
        
        search_results = []
        for doc_id, score, _ in results:
            idx = int(doc_id.split("_")[-1]) if "_" in doc_id else int(doc_id)
            if idx in self._documents:
                doc = self._documents[idx].copy()
                doc["score"] = score
                search_results.append(doc)
        
        return search_results
    
    async def add_documents(
        self,
        documents: list[dict[str, Any]],
    ) -> None:
        """Add documents to the index."""
        async with self._lock:
            texts = [doc["text"] for doc in documents]
            
            embeddings = await self.embedding_generator.generate_embeddings(texts)
            
            ids = [f"doc_{self.vector_store.count() + i}" for i in range(len(documents))]
            
            await self.vector_store.add(
                vectors=embeddings,
                ids=ids,
                texts=texts,
            )
            
            for i, doc in enumerate(documents):
                self._documents[self.vector_store.count() - len(documents) + i] = doc


class KeywordRetriever(Retriever):
    """BM25-based keyword retriever."""
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
    ):
        """Initialize keyword retriever.
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._documents: list[dict[str, Any]] = []
        self._bm25: Any = None
        self._tokenizer = None
    
    def _initialize_bm25(self) -> None:
        """Initialize BM25 model."""
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            logger.warning("rank_bm25 not installed, using fallback")
            return
        
        if not self._documents:
            return
        
        tokenized_docs = [self._tokenize(doc["text"]) for doc in self._documents]
        self._bm25 = BM25Okapi(tokenized_docs)
    
    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text."""
        if self._tokenizer is None:
            self._tokenizer = load_tokenizer()
        
        tokens = self._tokenizer.encode(text, add_special_tokens=False)
        return [str(t) for t in tokens]
    
    async def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search using BM25."""
        if self._bm25 is None:
            self._initialize_bm25()
        
        if self._bm25 is None:
            return []
        
        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)
        
        doc_scores = list(enumerate(scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for idx, score in doc_scores[:top_k]:
            if score > 0:
                doc = self._documents[idx].copy()
                doc["score"] = float(score)
                results.append(doc)
        
        return results
    
    async def add_documents(
        self,
        documents: list[dict[str, Any]],
    ) -> None:
        """Add documents to the index."""
        self._documents.extend(documents)
        self._bm25 = None


class HybridRetriever(Retriever):
    """Hybrid retriever combining vector and keyword search."""
    
    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        vector_weight: float = 0.7,
        keyword_weight: float = 0.3,
    ):
        """Initialize hybrid retriever.
        
        Args:
            embedding_generator: Embedding generator
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            vector_weight: Weight for vector search
            keyword_weight: Weight for keyword search
        """
        self.embedding_generator = embedding_generator
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight
        
        self._vector_store: VectorStore | None = None
        self._documents: list[dict[str, Any]] = []
        self._initialized = False
    
    async def _ensure_initialized(self) -> None:
        """Ensure vector store is initialized."""
        if self._vector_store is None:
            self._vector_store = VectorStore(
                dimension=self.embedding_generator.embedding_dim
            )
            await self._vector_store.load()
            self._initialized = True
    
    async def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search using hybrid retrieval."""
        await self._ensure_initialized()
        
        vector_results = await self._vector_search(query, top_k * 2) if self._vector_store.count() > 0 else []
        keyword_results = await self._keyword_search(query, top_k * 2)
        
        combined_scores: dict[str, dict[str, Any]] = {}
        
        for result in vector_results:
            doc_id = result.get("id", result.get("text", ""))
            if doc_id:
                if doc_id not in combined_scores:
                    combined_scores[doc_id] = {
                        "text": result.get("text", ""),
                        "source": result.get("source", "vector"),
                        "metadata": result.get("metadata", {}),
                        "vector_score": 0.0,
                        "keyword_score": 0.0,
                        "score": 0.0,
                    }
                combined_scores[doc_id]["vector_score"] = result.get("score", 0.0)
        
        for result in keyword_results:
            doc_id = result.get("id", result.get("text", ""))
            if doc_id:
                if doc_id not in combined_scores:
                    combined_scores[doc_id] = {
                        "text": result.get("text", ""),
                        "source": result.get("source", "keyword"),
                        "metadata": result.get("metadata", {}),
                        "vector_score": 0.0,
                        "keyword_score": 0.0,
                        "score": 0.0,
                    }
                combined_scores[doc_id]["keyword_score"] = result.get("score", 0.0)
        
        for doc_id, combined in combined_scores.items():
            max_vector = max(r.get("score", 0) for r in vector_results) if vector_results else 1.0
            max_keyword = max(r.get("score", 0) for r in keyword_results) if keyword_results else 1.0
            
            normalized_vector = combined["vector_score"] / max_vector if max_vector > 0 else 0.0
            normalized_keyword = combined["keyword_score"] / max_keyword if max_keyword > 0 else 0.0
            
            combined["score"] = (
                self.vector_weight * normalized_vector +
                self.keyword_weight * normalized_keyword
            )
        
        results = list(combined_scores.values())
        results.sort(key=lambda x: x["score"], reverse=True)
        
        return results[:top_k]
    
    async def _vector_search(
        self,
        query: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Perform vector search."""
        if self._vector_store is None or self._vector_store.count() == 0:
            return []
        
        query_embedding = await self.embedding_generator.generate_embedding(query)
        
        results = await self._vector_store.search(
            query_vector=query_embedding,
            k=top_k,
        )
        
        search_results = []
        for doc_id, score, _ in results:
            idx = int(doc_id.split("_")[-1]) if "_" in doc_id else int(doc_id)
            if idx < len(self._documents):
                doc = self._documents[idx].copy()
                doc["score"] = score
                doc["id"] = doc_id
                search_results.append(doc)
        
        return search_results
    
    async def _keyword_search(
        self,
        query: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Perform keyword search using simple TF-IDF."""
        if not self._documents:
            return []
        
        from collections import Counter
        import re
        
        def tokenize(text: str) -> list[str]:
            text = text.lower()
            text = re.sub(r"[^\w\s]", " ", text)
            return text.split()
        
        query_tokens = set(tokenize(query))
        
        results = []
        for i, doc in enumerate(self._documents):
            doc_tokens = tokenize(doc["text"])
            doc_token_counts = Counter(doc_tokens)
            
            score = sum(doc_token_counts.get(t, 0) for t in query_tokens)
            
            if score > 0:
                doc_result = doc.copy()
                doc_result["score"] = float(score)
                doc_result["id"] = f"doc_{i}"
                results.append(doc_result)
        
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
    
    async def add_documents(
        self,
        documents: list[dict[str, Any]],
    ) -> None:
        """Add documents to the index."""
        await self._ensure_initialized()
        
        if not documents:
            return
        
        texts = [doc["text"] for doc in documents]
        
        embeddings = await self.embedding_generator.generate_embeddings(texts)
        
        start_idx = len(self._documents)
        ids = [f"doc_{start_idx + i}" for i in range(len(documents))]
        
        await self._vector_store.add(
            vectors=embeddings,
            ids=ids,
            texts=texts,
        )
        
        for doc in documents:
            self._documents.append(doc)
    
    async def clear(self) -> None:
        """Clear the index."""
        if self._vector_store:
            await self._vector_store.clear()
        self._documents.clear()
        self._initialized = False
