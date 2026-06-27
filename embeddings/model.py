"""Embedding model wrapper for NeoGPT.

Provides unified interface for embedding models.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from utils.logger import LoggerMixin


@dataclass
class EmbeddingResult:
    """Result of embedding generation."""
    embedding: np.ndarray
    model_name: str
    dimension: int
    token_count: int | None = None
    metadata: dict[str, Any] | None = None


class EmbeddingModel(LoggerMixin):
    """Base class for embedding models."""
    
    def __init__(self, model_name: str):
        """Initialize embedding model.
        
        Args:
            model_name: Name of the embedding model
        """
        self.model_name = model_name
    
    async def embed(self, text: str) -> EmbeddingResult:
        """Generate embedding for a single text.
        
        Args:
            text: Input text
            
        Returns:
            Embedding result
        """
        raise NotImplementedError
    
    async def embed_batch(self, texts: list[str]) -> list[EmbeddingResult]:
        """Generate embeddings for multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of embedding results
        """
        raise NotImplementedError
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        raise NotImplementedError
    
    async def similarity(
        self,
        text1: str,
        text2: str,
    ) -> float:
        """Compute similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score
        """
        emb1 = await self.embed(text1)
        emb2 = await self.embed(text2)
        
        norm1 = np.linalg.norm(emb1.embedding)
        norm2 = np.linalg.norm(emb2.embedding)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(np.dot(emb1.embedding, emb2.embedding) / (norm1 * norm2))


class SentenceTransformerEmbedding(EmbeddingModel):
    """Embedding model using sentence-transformers."""
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        normalize: bool = True,
    ):
        """Initialize sentence-transformer embedding model.
        
        Args:
            model_name: Model name from sentence-transformers
            device: Device to use
            normalize: Whether to normalize embeddings
        """
        super().__init__(model_name)
        self.device = device
        self.normalize = normalize
        self._model = None
    
    async def _get_model(self):
        """Get or load the model."""
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            
            if self.device is None:
                if torch.cuda.is_available():
                    self.device = "cuda"
                elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    self.device = "mps"
                else:
                    self.device = "cpu"
            
            self._model = SentenceTransformer(self.model_name, device=self.device)
        
        return self._model
    
    async def embed(self, text: str) -> EmbeddingResult:
        """Generate embedding for a single text."""
        import asyncio
        model = await self._get_model()
        
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None,
            lambda: model.encode(text, normalize_embeddings=self.normalize)
        )
        
        return EmbeddingResult(
            embedding=np.array(embedding),
            model_name=self.model_name,
            dimension=len(embedding),
            metadata={"normalize": self.normalize},
        )
    
    async def embed_batch(self, texts: list[str]) -> list[EmbeddingResult]:
        """Generate embeddings for multiple texts."""
        import asyncio
        model = await self._get_model()
        
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: model.encode(texts, normalize_embeddings=self.normalize, batch_size=32)
        )
        
        return [
            EmbeddingResult(
                embedding=np.array(emb),
                model_name=self.model_name,
                dimension=len(emb),
                metadata={"normalize": self.normalize},
            )
            for emb in embeddings
        ]
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(self.model_name)
            return model.get_sentence_embedding_dimension()
        
        return self._model.get_sentence_embedding_dimension()


class HuggingFaceEmbedding(EmbeddingModel):
    """Embedding model using HuggingFace transformers."""
    
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        pooling: str = "mean",
    ):
        """Initialize HuggingFace embedding model.
        
        Args:
            model_name: HuggingFace model name
            pooling: Pooling strategy ("mean", "cls", "max")
        """
        super().__init__(model_name)
        self.pooling = pooling
        self._tokenizer = None
        self._model = None
    
    async def _get_tokenizer_and_model(self):
        """Get or load tokenizer and model."""
        if self._tokenizer is None or self._model is None:
            import torch
            from transformers import AutoTokenizer, AutoModel
            
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
            
            if torch.cuda.is_available():
                self._model = self._model.cuda()
    
    async def _pool_embeddings(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> np.ndarray:
        """Pool hidden states to get sentence embeddings."""
        import torch
        
        if self.pooling == "cls":
            return hidden_states[:, 0].cpu().numpy()
        elif self.pooling == "mean":
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            return (sum_embeddings / sum_mask).cpu().numpy()
        elif self.pooling == "max":
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            hidden_states[mask_expanded == 0] = -1e9
            return torch.max(hidden_states, dim=1)[0].cpu().numpy()
        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling}")
    
    async def embed(self, text: str) -> EmbeddingResult:
        """Generate embedding for a single text."""
        import asyncio
        import torch
        
        await self._get_tokenizer_and_model()
        
        loop = asyncio.get_event_loop()
        
        def encode_text():
            inputs = self._tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self._model(**inputs)
            
            return self._pool_embeddings(
                outputs.last_hidden_state,
                inputs["attention_mask"],
            )
        
        embedding = await loop.run_in_executor(None, encode_text)
        
        return EmbeddingResult(
            embedding=embedding[0],
            model_name=self.model_name,
            dimension=len(embedding[0]),
            token_count=len(self._tokenizer.encode(text)),
            metadata={"pooling": self.pooling},
        )
    
    async def embed_batch(self, texts: list[str]) -> list[EmbeddingResult]:
        """Generate embeddings for multiple texts."""
        import asyncio
        import torch
        
        await self._get_tokenizer_and_model()
        
        loop = asyncio.get_event_loop()
        
        def encode_texts():
            inputs = self._tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self._model(**inputs)
            
            embeddings = self._pool_embeddings(
                outputs.last_hidden_state,
                inputs["attention_mask"],
            )
            
            return [
                EmbeddingResult(
                    embedding=emb,
                    model_name=self.model_name,
                    dimension=len(emb),
                    metadata={"pooling": self.pooling},
                )
                for emb in embeddings
            ]
        
        return await loop.run_in_executor(None, encode_texts)
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(self.model_name)
        return config.hidden_size


def create_embedding_model(
    model_type: str = "sentence-transformers",
    **kwargs,
) -> EmbeddingModel:
    """Factory function to create an embedding model.
    
    Args:
        model_type: Type of model ("sentence-transformers" or "huggingface")
        **kwargs: Additional arguments for the model
        
    Returns:
        EmbeddingModel instance
    """
    if model_type == "sentence-transformers":
        return SentenceTransformerEmbedding(**kwargs)
    elif model_type == "huggingface":
        return HuggingFaceEmbedding(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
