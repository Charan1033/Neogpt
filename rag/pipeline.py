"""RAG pipeline implementation for NeoGPT.

Provides complete retrieval-augmented generation with hybrid search and reranking.
"""

import asyncio
from dataclasses import dataclass
from typing import Any

import numpy as np

from config import get_settings
from embeddings import get_embedding_generator, EmbeddingGenerator
from rag.retriever import HybridRetriever, Retriever
from rag.reranker import CrossEncoderReranker, Reranker
from utils.logger import get_logger, LoggerMixin

logger = get_logger(__name__)


@dataclass
class RetrievalResult:
    """Result from retrieval."""
    text: str
    source: str
    score: float
    metadata: dict[str, Any] | None = None


@dataclass
class RAGResult:
    """Result from RAG pipeline."""
    context: str
    sources: list[RetrievalResult]
    query: str
    retrieval_time_ms: float
    rerank_time_ms: float


class RAGPipeline(LoggerMixin):
    """Retrieval-Augmented Generation pipeline."""
    
    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        top_k: int | None = None,
        rerank_top_k: int | None = None,
        min_score: float | None = None,
        max_context_length: int | None = None,
    ):
        """Initialize RAG pipeline.
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            top_k: Number of initial retrieved results
            rerank_top_k: Number of results after reranking
            min_score: Minimum relevance score
            max_context_length: Maximum context length in tokens
        """
        settings = get_settings()
        
        self.chunk_size = chunk_size or settings.rag.chunk_size
        self.chunk_overlap = chunk_overlap or settings.rag.chunk_overlap
        self.top_k = top_k or settings.rag.top_k
        self.rerank_top_k = rerank_top_k or settings.rag.rerank_top_k
        self.min_score = min_score or settings.rag.min_score
        self.max_context_length = max_context_length or settings.rag.max_context_length
        
        self._retriever: HybridRetriever | None = None
        self._reranker: CrossEncoderReranker | None = None
        self._embedding_generator: EmbeddingGenerator | None = None
    
    async def initialize(self) -> None:
        """Initialize pipeline components."""
        if self._embedding_generator is None:
            self._embedding_generator = await get_embedding_generator()
        
        if self._retriever is None:
            self._retriever = HybridRetriever(
                embedding_generator=self._embedding_generator,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        
        if self._reranker is None:
            self._reranker = CrossEncoderReranker()
    
    async def retrieve(
        self,
        query: str,
        documents: list[str] | None = None,
        use_rerank: bool = True,
    ) -> RAGResult:
        """Retrieve relevant context for a query.
        
        Args:
            query: Query string
            documents: Optional documents to search
            use_rerank: Whether to use reranking
            
        Returns:
            RAGResult with context and sources
        """
        await self.initialize()
        
        import time
        start_retrieval = time.perf_counter()
        
        if documents:
            chunks = self._chunk_documents(documents)
            
            for chunk in chunks:
                await self._retriever.add_documents([chunk])
            
            retrieval_results = await self._retriever.search(
                query=query,
                top_k=self.top_k,
            )
        else:
            retrieval_results = await self._retriever.search(
                query=query,
                top_k=self.top_k,
            )
        
        retrieval_time = (time.perf_counter() - start_retrieval) * 1000
        
        start_rerank = time.perf_counter()
        
        if use_rerank and retrieval_results and self._reranker:
            reranked = await self._reranker.rerank(
                query=query,
                results=retrieval_results,
                top_k=self.rerank_top_k,
            )
            retrieval_results = reranked
        
        rerank_time = (time.perf_counter() - start_rerank) * 1000
        
        sources = [
            RetrievalResult(
                text=r["text"],
                source=r.get("source", ""),
                score=r["score"],
                metadata=r.get("metadata"),
            )
            for r in retrieval_results
            if r["score"] >= self.min_score
        ]
        
        context = self._build_context(sources)
        
        return RAGResult(
            context=context,
            sources=sources,
            query=query,
            retrieval_time_ms=retrieval_time,
            rerank_time_ms=rerank_time,
        )
    
    def _chunk_documents(
        self,
        documents: list[str],
    ) -> list[str]:
        """Chunk documents into smaller pieces.
        
        Args:
            documents: List of document texts
            
        Returns:
            List of text chunks
        """
        from tokenizer import load_tokenizer
        
        tokenizer = load_tokenizer()
        chunks = []
        
        for doc in documents:
            doc_chunks = tokenizer.split_into_chunks(
                doc,
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
            )
            chunks.extend(doc_chunks)
        
        return chunks
    
    def _build_context(self, sources: list[RetrievalResult]) -> str:
        """Build context string from sources.
        
        Args:
            sources: List of retrieval results
            
        Returns:
            Context string
        """
        if not sources:
            return ""
        
        context_parts = []
        
        for i, source in enumerate(sources):
            context_parts.append(f"[Source {i+1}]\n{source.text}")
        
        context = "\n\n".join(context_parts)
        
        if len(context) > self.max_context_length * 4:
            context = context[:self.max_context_length * 4]
        
        return context
    
    async def add_documents(
        self,
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> int:
        """Add documents to the index.
        
        Args:
            documents: List of document texts
            metadatas: Optional metadata for each document
            
        Returns:
            Number of chunks added
        """
        await self.initialize()
        
        chunks = self._chunk_documents(documents)
        metadatas = metadatas or [{}] * len(chunks)
        
        chunks_with_meta = []
        for i, chunk in enumerate(chunks):
            meta = {}
            if i < len(metadatas):
                meta = metadatas[i]
            meta["chunk_index"] = i
            chunks_with_meta.append({
                "text": chunk,
                "metadata": meta,
            })
        
        await self._retriever.add_documents(chunks_with_meta)
        
        return len(chunks)
    
    async def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Search for relevant documents.
        
        Args:
            query: Query string
            top_k: Number of results
            
        Returns:
            List of search results
        """
        await self.initialize()
        
        top_k = top_k or self.top_k
        
        results = await self._retriever.search(query, top_k)
        
        return [
            {
                "text": r["text"],
                "score": r["score"],
                "source": r.get("source", ""),
                "metadata": r.get("metadata"),
            }
            for r in results
        ]
    
    async def clear(self) -> None:
        """Clear the index."""
        if self._retriever:
            await self._retriever.clear()


_global_pipeline: RAGPipeline | None = None


async def get_rag_pipeline() -> RAGPipeline:
    """Get global RAG pipeline instance.
    
    Returns:
        RAGPipeline instance
    """
    global _global_pipeline
    
    if _global_pipeline is None:
        _global_pipeline = RAGPipeline()
        await _global_pipeline.initialize()
    
    return _global_pipeline
