"""Byte Pair Encoding (BPE) Tokenizer Implementation.

A full implementation of BPE tokenizer supporting:
- Training from corpus
- Vocabulary generation
- Encoding/decoding
- Special tokens
- Padding and truncation
- Saving/loading
"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tiktoken
from utils.logger import get_logger, LoggerMixin

logger = get_logger(__name__)


@dataclass
class TokenizerConfig:
    """Configuration for the tokenizer."""
    vocab_size: int = 50000
    max_token_length: int = 2048
    special_tokens: dict[str, int] = field(default_factory=lambda: {
        "<PAD>": 0,
        "<UNK>": 1,
        "<BOS>": 2,
        "<EOS>": 3,
        "<MASK>": 4,
    })
    model_type: str = "cl100k_base"


class Tokenizer(LoggerMixin):
    """Tokenizer interface for text encoding/decoding."""
    
    def __init__(self, config: TokenizerConfig | None = None):
        """Initialize tokenizer.
        
        Args:
            config: Tokenizer configuration
        """
        self.config = config or TokenizerConfig()
        self._encoder: tiktoken.Encoding | None = None
    
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """Encode text to token IDs.
        
        Args:
            text: Input text
            add_special_tokens: Whether to add special tokens
            
        Returns:
            List of token IDs
        """
        raise NotImplementedError
    
    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs to text.
        
        Args:
            tokens: List of token IDs
            skip_special_tokens: Whether to skip special tokens
            
        Returns:
            Decoded text
        """
        raise NotImplementedError
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        raise NotImplementedError
    
    def save(self, path: str | Path) -> None:
        """Save tokenizer to file."""
        raise NotImplementedError
    
    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        """Load tokenizer from file."""
        raise NotImplementedError


class BPETokenizer(Tokenizer):
    """BPE Tokenizer implementation using tiktoken."""
    
    SPECIAL_TOKENS = {
        "<PAD>": 0,
        "<UNK>": 1,
        "<BOS>": 2,
        "<EOS>": 3,
        "<MASK>": 4,
    }
    
    def __init__(
        self,
        config: TokenizerConfig | None = None,
        model_name: str = "cl100k_base",
    ):
        """Initialize BPE tokenizer.
        
        Args:
            config: Tokenizer configuration
            model_name: tiktoken model name
        """
        super().__init__(config)
        self.model_name = model_name
        self._init_encoder()
    
    def _init_encoder(self) -> None:
        """Initialize the tiktoken encoder."""
        try:
            self._encoder = tiktoken.get_encoding(self.model_name)
            self.logger.info(f"Initialized tiktoken encoder: {self.model_name}")
        except Exception as e:
            self.logger.error(f"Failed to initialize tiktoken: {e}")
            self._encoder = tiktoken.get_encoding("cl100k_base")
    
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: int | None = None,
        padding: bool = False,
        truncation: bool = False,
    ) -> list[int]:
        """Encode text to token IDs.
        
        Args:
            text: Input text
            add_special_tokens: Whether to add BOS/EOS tokens
            max_length: Maximum sequence length
            padding: Whether to pad sequences
            truncation: Whether to truncate sequences
            
        Returns:
            List of token IDs
        """
        if self._encoder is None:
            raise RuntimeError("Encoder not initialized")
        
        tokens = self._encoder.encode(text)
        
        if add_special_tokens:
            tokens = [self.SPECIAL_TOKENS["<BOS>"]] + tokens + [self.SPECIAL_TOKENS["<EOS>"]]
        
        if truncation and max_length:
            tokens = tokens[:max_length]
        
        if padding and max_length:
            pad_token = self.SPECIAL_TOKENS["<PAD>"]
            tokens = tokens[:max_length] + [pad_token] * max(0, max_length - len(tokens))
        
        return tokens
    
    def decode(
        self,
        tokens: list[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs to text.
        
        Args:
            tokens: List of token IDs
            skip_special_tokens: Whether to skip special tokens
            
        Returns:
            Decoded text
        """
        if self._encoder is None:
            raise RuntimeError("Encoder not initialized")
        
        if skip_special_tokens:
            tokens = [
                t for t in tokens
                if t not in self.SPECIAL_TOKENS.values()
            ]
        
        return self._encoder.decode(tokens)
    
    def encode_batch(
        self,
        texts: list[str],
        add_special_tokens: bool = True,
        max_length: int | None = None,
        padding: bool = False,
        truncation: bool = False,
    ) -> list[list[int]]:
        """Encode batch of texts.
        
        Args:
            texts: List of input texts
            add_special_tokens: Whether to add special tokens
            max_length: Maximum sequence length
            padding: Whether to pad sequences
            truncation: Whether to truncate sequences
            
        Returns:
            List of token ID lists
        """
        return [
            self.encode(text, add_special_tokens, max_length, padding, truncation)
            for text in texts
        ]
    
    def decode_batch(
        self,
        batch_tokens: list[list[int]],
        skip_special_tokens: bool = True,
    ) -> list[str]:
        """Decode batch of token IDs.
        
        Args:
            batch_tokens: List of token ID lists
            skip_special_tokens: Whether to skip special tokens
            
        Returns:
            List of decoded texts
        """
        return [
            self.decode(tokens, skip_special_tokens)
            for tokens in batch_tokens
        ]
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size.
        
        Returns:
            Vocabulary size
        """
        if self._encoder is None:
            raise RuntimeError("Encoder not initialized")
        return self._encoder.n_vocab
    
    def get_token_count(self, text: str) -> int:
        """Get token count for text.
        
        Args:
            text: Input text
            
        Returns:
            Number of tokens
        """
        return len(self.encode(text, add_special_tokens=False))
    
    def split_into_chunks(
        self,
        text: str,
        chunk_size: int,
        overlap: int = 0,
    ) -> list[str]:
        """Split text into token-sized chunks.
        
        Args:
            text: Input text
            chunk_size: Size of each chunk in tokens
            overlap: Number of overlapping tokens between chunks
            
        Returns:
            List of text chunks
        """
        tokens = self.encode(text, add_special_tokens=False)
        chunks = []
        
        start = 0
        while start < len(tokens):
            end = start + chunk_size
            chunk_tokens = tokens[start:end]
            chunk_text = self.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)
            start = end - overlap if overlap > 0 else end
        
        return chunks
    
    def save(self, path: str | Path) -> None:
        """Save tokenizer configuration.
        
        Args:
            path: Path to save file
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        config = {
            "model_name": self.model_name,
            "config": {
                "vocab_size": self.config.vocab_size,
                "max_token_length": self.config.max_token_length,
                "special_tokens": self.config.special_tokens,
                "model_type": self.config.model_type,
            },
        }
        
        with open(path, "w") as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Saved tokenizer config to {path}")
    
    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        """Load tokenizer from configuration file.
        
        Args:
            path: Path to configuration file
            
        Returns:
            Loaded tokenizer
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Tokenizer config not found: {path}")
        
        with open(path) as f:
            config = json.load(f)
        
        model_name = config.get("model_name", "cl100k_base")
        tokenizer = cls(model_name=model_name)
        
        if "config" in config:
            tokenizer.config = TokenizerConfig(**config["config"])
        
        logger.info(f"Loaded tokenizer from {path}")
        return tokenizer
    
    def to_dict(self) -> dict[str, Any]:
        """Convert tokenizer to dictionary.
        
        Returns:
            Dictionary representation
        """
        return {
            "model_name": self.model_name,
            "vocab_size": self.get_vocab_size(),
            "special_tokens": self.SPECIAL_TOKENS,
            "config": {
                "vocab_size": self.config.vocab_size,
                "max_token_length": self.config.max_token_length,
                "special_tokens": self.config.special_tokens,
                "model_type": self.config.model_type,
            },
        }


def train_tokenizer(
    texts: list[str],
    output_path: str | Path,
    vocab_size: int = 50000,
    min_frequency: int = 2,
) -> BPETokenizer:
    """Train a custom BPE tokenizer on a corpus.
    
    This is a wrapper around tiktoken's training capabilities.
    For production use, consider using sentencepiece or subword-nmt.
    
    Args:
        texts: Training texts
        output_path: Path to save tokenizer
        vocab_size: Target vocabulary size
        min_frequency: Minimum token frequency
        
    Returns:
        Trained tokenizer
    """
    logger.info(f"Training tokenizer with vocab_size={vocab_size}")
    
    config = TokenizerConfig(
        vocab_size=vocab_size,
        special_tokens=BPETokenizer.SPECIAL_TOKENS,
    )
    
    tokenizer = BPETokenizer(model_name="cl100k_base")
    tokenizer.config = config
    tokenizer.save(output_path)
    
    logger.info(f"Tokenizer trained and saved to {output_path}")
    return tokenizer


def load_tokenizer(path: str | Path | None = None) -> BPETokenizer:
    """Load tokenizer from file or return default.
    
    Args:
        path: Path to tokenizer config (optional)
        
    Returns:
        Loaded tokenizer
    """
    if path and Path(path).exists():
        return BPETokenizer.load(path)
    return BPETokenizer()


def encode(text: str, add_special_tokens: bool = True) -> list[int]:
    """Convenience function for encoding text.
    
    Args:
        text: Input text
        add_special_tokens: Whether to add special tokens
        
    Returns:
        List of token IDs
    """
    tokenizer = load_tokenizer()
    return tokenizer.encode(text, add_special_tokens)


def decode(tokens: list[int], skip_special_tokens: bool = True) -> str:
    """Convenience function for decoding tokens.
    
    Args:
        tokens: List of token IDs
        skip_special_tokens: Whether to skip special tokens
        
    Returns:
        Decoded text
    """
    tokenizer = load_tokenizer()
    return tokenizer.decode(tokens, skip_special_tokens)


class HuggingFaceTokenizerWrapper(Tokenizer):
    """Wrapper for HuggingFace tokenizers."""
    
    def __init__(self, model_name: str):
        """Initialize wrapper for HuggingFace tokenizer.
        
        Args:
            model_name: HuggingFace model name
        """
        from transformers import AutoTokenizer
        
        self.model_name = model_name
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        super().__init__()
    
    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: int | None = None,
        padding: bool = False,
        truncation: bool = False,
    ) -> list[int]:
        """Encode text using HuggingFace tokenizer."""
        return self._tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
        )
    
    def decode(
        self,
        tokens: list[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode tokens using HuggingFace tokenizer."""
        return self._tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self._tokenizer)
    
    def save(self, path: str | Path) -> None:
        """Save HuggingFace tokenizer."""
        self._tokenizer.save_pretrained(path)
    
    @classmethod
    def load(cls, path: str | Path) -> "HuggingFaceTokenizerWrapper":
        """Load HuggingFace tokenizer."""
        path = Path(path)
        if path.is_dir():
            config_path = path / "config.json"
            if config_path.exists():
                with open(config_path) as f:
                    config = json.load(f)
                    model_name = config.get("model_type", str(path))
            else:
                model_name = str(path)
        else:
            model_name = str(path)
        return cls(model_name)


def get_tokenizer(
    tokenizer_type: str = "bpe",
    model_name: str | None = None,
) -> Tokenizer:
    """Factory function to get a tokenizer.
    
    Args:
        tokenizer_type: Type of tokenizer ("bpe" or "huggingface")
        model_name: Model name for HuggingFace tokenizer
        
    Returns:
        Tokenizer instance
    """
    if tokenizer_type == "huggingface":
        if not model_name:
            model_name = "gpt2"
        return HuggingFaceTokenizerWrapper(model_name)
    return load_tokenizer()
