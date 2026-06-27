"""Reranker for RAG pipeline.

Provides cross-encoder based reranking for better context selection.
"""

import asyncio
from abc import ABC, abstractmethod
from typing import Any

from utils.logger import get_logger, LoggerMixin

logger = get_logger(__name__)


class Reranker(ABC):
    """Abstract base class for rerankers."""
    
    @abstractmethod
    async def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Rerank search results.
        
        Args:
            query: Query string
            results: List of search results
            top_k: Number of top results to return
            
        Returns:
            Reranked list of results
        """
        pass


class CrossEncoderReranker(Reranker):
    """Cross-encoder based reranker."""
    
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
        batch_size: int = 8,
    ):
        """Initialize cross-encoder reranker.
        
        Args:
            model_name: Cross-encoder model name
            device: Device to use
            batch_size: Batch size for inference
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model: Any = None
    
    async def _get_model(self):
        """Get or load the model."""
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder
            
            if self.device is None:
                if torch.cuda.is_available():
                    self.device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    self.device = "mps"
                else:
                    self.device = "cpu"
            
            self._model = CrossEncoder(
                self.model_name,
                max_length=512,
                device=self.device,
            )
            
            logger.info(f"Loaded cross-encoder model: {self.model_name}")
        
        return self._model
    
    async def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Rerank results using cross-encoder.
        
        Args:
            query: Query string
            results: List of search results
            top_k: Number of top results
            
        Returns:
            Reranked results
        """
        if not results:
            return []
        
        model = await self._get_model()
        
        pairs = [(query, result["text"]) for result in results]
        
        loop = asyncio.get_event_loop()
        scores = await loop.run_in_executor(
            None,
            lambda: model.predict(pairs, batch_size=self.batch_size),
        )
        
        if isinstance(scores, list):
            scores = scores
        else:
            scores = scores.tolist()
        
        for result, score in zip(results, scores):
            result["rerank_score"] = float(score)
        
        reranked = sorted(results, key=lambda x: x.get("rerank_score", 0), reverse=True)
        
        return self._remove_duplicates(reranked, top_k)
    
    def _remove_duplicates(
        self,
        results: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Remove duplicate results based on text similarity.
        
        Args:
            results: List of results
            top_k: Number of results to return
            
        Returns:
            Deduplicated results
        """
        unique_results = []
        seen_texts: set[str] = set()
        
        for result in results:
            text = result["text"].lower().strip()
            
            is_duplicate = False
            for seen in seen_texts:
                if self._text_similarity(text, seen) > 0.9:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_results.append(result)
                seen_texts.add(text)
            
            if len(unique_results) >= top_k:
                break
        
        return unique_results
    
    def _text_similarity(self, text1: str, text2: str) -> float:
        """Calculate simple text similarity.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score
        """
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1 & words2
        union = words1 | words2
        
        return len(intersection) / len(union)


class SemanticReranker(Reranker):
    """Semantic similarity based reranker."""
    
    def __init__(
        self,
        embedding_generator: Any | None = None,
    ):
        """Initialize semantic reranker.
        
        Args:
            embedding_generator: Embedding generator
        """
        self.embedding_generator = embedding_generator
        self._initialized = False
    
    async def _ensure_initialized(self) -> None:
        """Ensure embedding generator is initialized."""
        if self.embedding_generator is None and not self._initialized:
            from embeddings import get_embedding_generator
            self.embedding_generator = await get_embedding_generator()
            self._initialized = True
    
    async def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Rerank using semantic similarity.
        
        Args:
            query: Query string
            results: List of results
            top_k: Number of top results
            
        Returns:
            Reranked results
        """
        if not results:
            return []
        
        await self._ensure_initialized()
        
        texts = [result["text"] for result in results]
        
        similarities = await self.embedding_generator.find_similar(
            query=query,
            texts=texts,
            top_k=len(results),
        )
        
        result_map = {result["text"]: result for result in results}
        
        reranked = []
        for text, score in similarities:
            if text in result_map:
                result = result_map[text].copy()
                result["rerank_score"] = score
                reranked.append(result)
        
        return reranked[:top_k]


class DiversityReranker(Reranker):
    """Reranker that promotes diversity in results."""
    
    def __init__(
        self,
        base_reranker: Reranker | None = None,
        diversity_weight: float = 0.3,
    ):
        """Initialize diversity reranker.
        
        Args:
            base_reranker: Base reranker to use
            diversity_weight: Weight for diversity score
        """
        self.base_reranker = base_reranker or CrossEncoderReranker()
        self.diversity_weight = diversity_weight
    
    async def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Rerank with diversity consideration.
        
        Args:
            query: Query string
            results: List of results
            top_k: Number of top results
            
        Returns:
            Diverse reranked results
        """
        if not results:
            return []
        
        reranked = await self.base_reranker.rerank(query, results, len(results))
        
        diverse_results = []
        seen_topics: set[str] = set()
        
        for result in reranked:
            topic = self._extract_topic(result["text"])
            
            if topic not in seen_topics or len(diverse_results) < top_k // 2:
                diverse_results.append(result)
                seen_topics.add(topic)
            
            if len(diverse_results) >= top_k:
                break
        
        for result in reranked:
            if result not in diverse_results and len(diverse_results) < top_k:
                diverse_results.append(result)
        
        return diverse_results[:top_k]
    
    def _extract_topic(self, text: str) -> str:
        """Extract main topic from text."""
        words = text.lower().split()
        
        stopwords = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
                     "of", "with", "by", "from", "as", "is", "was", "are", "were", "been",
                     "be", "have", "has", "had", "do", "does", "did", "will", "would",
                     "could", "should", "may", "might", "must", "shall", "can", "need"}
        
        content_words = [w for w in words if w not in stopwords and len(w) > 3]
        
        return " ".join(content_words[:5])


class EnsembleReranker(Reranker):
    """Ensemble of multiple rerankers."""
    
    def __init__(
        self,
        rerankers: list[Reranker],
        weights: list[float] | None = None,
    ):
        """Initialize ensemble reranker.
        
        Args:
            rerankers: List of rerankers
            weights: Optional weights for each reranker
        """
        self.rerankers = rerankers
        self.weights = weights or [1.0 / len(rerankers)] * len(rerankers)
    
    async def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Rerank using ensemble of rerankers.
        
        Args:
            query: Query string
            results: List of results
            top_k: Number of top results
            
        Returns:
            Ensemble reranked results
        """
        if not results:
            return []
        
        all_scores: list[dict[str, float]] = []
        
        for reranker in self.rerankers:
            reranked = await reranker.rerank(query, results, len(results))
            
            scores = {}
            for result in reranked:
                text = result["text"]
                scores[text] = result.get("rerank_score", 0)
            
            all_scores.append(scores)
        
        combined_scores: dict[str, float] = {}
        for scores in all_scores:
            for text, score in scores.items():
                if text not in combined_scores:
                    combined_scores[text] = 0.0
                combined_scores[text] += score * self.weights[all_scores.index(scores)]
        
        result_map = {result["text"]: result for result in results}
        
        scored_results = []
        for text, score in combined_scores.items():
            if text in result_map:
                result = result_map[text].copy()
                result["rerank_score"] = score
                scored_results.append(result)
        
        scored_results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        
        return scored_results[:top_k]
