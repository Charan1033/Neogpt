"""Dataset module for NeoGPT training.

Provides dataset classes for streaming and batch processing.
"""

import json
import os
from pathlib import Path
from typing import Any, Iterator

import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.datapipes.iter.grouping import SHARDING_STRATEGY

from tokenizer import load_tokenizer
from utils.logger import get_logger

logger = get_logger(__name__)


class TextDataset(Dataset):
    """Dataset for text data."""
    
    def __init__(
        self,
        file_path: str | Path,
        tokenizer: Any | None = None,
        max_length: int = 2048,
        stride: int = 512,
    ):
        """Initialize dataset.
        
        Args:
            file_path: Path to text file or JSON file
            tokenizer: Tokenizer to use
            max_length: Maximum sequence length
            stride: Stride for sliding window
        """
        self.file_path = Path(file_path)
        self.max_length = max_length
        self.stride = stride
        self.tokenizer = tokenizer or load_tokenizer()
        
        self.texts = self._load_texts()
        self.encodings = self._tokenize()
        
        logger.info(f"Loaded dataset with {len(self.encodings['input_ids'])} samples")
    
    def _load_texts(self) -> list[str]:
        """Load texts from file."""
        texts = []
        
        if self.file_path.suffix == ".json":
            with open(self.file_path) as f:
                data = json.load(f)
                if isinstance(data, list):
                    texts = [item.get("text", item.get("content", "")) for item in data]
                elif isinstance(data, dict) and "texts" in data:
                    texts = data["texts"]
        else:
            with open(self.file_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        texts.append(line)
        
        return texts
    
    def _tokenize(self) -> dict[str, Any]:
        """Tokenize all texts."""
        encodings = {
            "input_ids": [],
            "attention_mask": [],
        }
        
        for text in self.texts:
            tokens = self.tokenizer.encode(
                text,
                add_special_tokens=True,
                max_length=self.max_length,
                truncation=True,
            )
            
            encodings["input_ids"].append(tokens)
            encodings["attention_mask"].append([1] * len(tokens))
        
        return encodings
    
    def __len__(self) -> int:
        return len(self.encodings["input_ids"])
    
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": torch.tensor(self.encodings["input_ids"][idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.encodings["attention_mask"][idx], dtype=torch.long),
        }
        
        labels = self.encodings["input_ids"][idx].copy()
        item["labels"] = torch.tensor(labels, dtype=torch.long)
        
        return item


class StreamingDataset(Dataset):
    """Streaming dataset for large files."""
    
    def __init__(
        self,
        file_paths: list[str | Path],
        tokenizer: Any | None = None,
        max_length: int = 2048,
        stride: int = 512,
    ):
        """Initialize streaming dataset.
        
        Args:
            file_paths: List of file paths
            tokenizer: Tokenizer to use
            max_length: Maximum sequence length
            stride: Stride for sliding window
        """
        self.file_paths = [Path(p) for p in file_paths]
        self.max_length = max_length
        self.stride = stride
        self.tokenizer = tokenizer or load_tokenizer()
        
        self._samples: list[dict[str, Any]] = []
        self._load_samples()
    
    def _load_samples(self) -> None:
        """Load samples lazily."""
        pass
    
    def _generate_samples(self) -> Iterator[dict[str, Any]]:
        """Generate samples on-the-fly."""
        for file_path in self.file_paths:
            if file_path.suffix == ".json":
                with open(file_path) as f:
                    for line in f:
                        try:
                            item = json.loads(line.strip())
                            text = item.get("text", item.get("content", ""))
                            if text:
                                yield self._tokenize_item(text)
                        except json.JSONDecodeError:
                            continue
            else:
                buffer = []
                with open(file_path) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            buffer.append(line)
                            
                            if len(buffer) >= 10:
                                text = " ".join(buffer)
                                yield self._tokenize_item(text)
                                buffer = []
                    
                    if buffer:
                        text = " ".join(buffer)
                        yield self._tokenize_item(text)
    
    def _tokenize_item(self, text: str) -> dict[str, Any]:
        """Tokenize a single item."""
        tokens = self.tokenizer.encode(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            truncation=True,
        )
        
        return {
            "input_ids": tokens,
            "attention_mask": [1] * len(tokens),
            "labels": tokens.copy(),
        }
    
    def __len__(self) -> int:
        return len(self._samples)
    
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx >= len(self._samples):
            raise IndexError
        
        sample = self._samples[idx]
        return {
            "input_ids": torch.tensor(sample["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(sample["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(sample["labels"], dtype=torch.long),
        }


class ConcatDataset(Dataset):
    """Dataset that concatenates multiple datasets."""
    
    def __init__(self, datasets: list[Dataset]):
        """Initialize concatenated dataset.
        
        Args:
            datasets: List of datasets to concatenate
        """
        self.datasets = datasets
        self.cumulative_sizes = self._get_cumulative_sizes()
    
    def _get_cumulative_sizes(self) -> list[int]:
        """Get cumulative sizes for indexing."""
        sizes = []
        total = 0
        for dataset in self.datasets:
            total += len(dataset)
            sizes.append(total)
        return sizes
    
    def __len__(self) -> int:
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0
    
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        dataset_idx = 0
        for i, size in enumerate(self.cumulative_sizes):
            if idx < size:
                dataset_idx = i
                break
        
        if dataset_idx > 0:
            idx = idx - self.cumulative_sizes[dataset_idx - 1]
        
        return self.datasets[dataset_idx][idx]


class DataCollator:
    """Data collator for batching."""
    
    def __init__(
        self,
        tokenizer: Any | None = None,
        max_length: int = 2048,
        padding: bool = True,
        label_pad_token_id: int = -100,
    ):
        """Initialize data collator.
        
        Args:
            tokenizer: Tokenizer to use
            max_length: Maximum sequence length
            padding: Whether to pad sequences
            label_pad_token_id: Token ID for padding labels
        """
        self.tokenizer = tokenizer or load_tokenizer()
        self.max_length = max_length
        self.padding = padding
        self.label_pad_token_id = label_pad_token_id
    
    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Collate batch."""
        input_ids = []
        attention_masks = []
        labels = []
        
        for item in batch:
            input_ids.append(item["input_ids"])
            attention_masks.append(item.get("attention_mask", [1] * len(item["input_ids"])))
            labels.append(item.get("labels", item["input_ids"]))
        
        max_len = min(max(len(ids) for ids in input_ids), self.max_length)
        
        padded_input_ids = []
        padded_attention_masks = []
        padded_labels = []
        
        for ids, mask, label in zip(input_ids, attention_masks, labels):
            padding_length = max_len - len(ids)
            
            padded_ids = ids + [self.tokenizer.config.special_tokens.get("<PAD>", 0)] * padding_length
            padded_mask = mask + [0] * padding_length
            padded_label = label + [self.label_pad_token_id] * padding_length
            
            padded_input_ids.append(padded_ids[:self.max_length])
            padded_attention_masks.append(padded_mask[:self.max_length])
            padded_labels.append(padded_label[:self.max_length])
        
        return {
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_attention_masks, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 4,
    collate_fn: DataCollator | None = None,
    pin_memory: bool = True,
) -> DataLoader:
    """Create a dataloader.
    
    Args:
        dataset: Dataset to load
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of workers
        collate_fn: Collate function
        pin_memory: Whether to pin memory
        
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
    )


def load_conversation_dataset(
    file_path: str | Path,
    tokenizer: Any | None = None,
    max_length: int = 2048,
) -> Dataset:
    """Load dataset from conversation format.
    
    Args:
        file_path: Path to conversation JSON file
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        
    Returns:
        Dataset instance
    """
    path = Path(file_path)
    
    texts = []
    
    if path.suffix == ".json":
        with open(path) as f:
            data = json.load(f)
            
            if isinstance(data, list):
                for conversation in data:
                    if "messages" in conversation:
                        text = "\n\n".join(
                            f"{msg.get('role', 'user')}: {msg.get('content', '')}"
                            for msg in conversation["messages"]
                        )
                        texts.append(text)
    
    from tokenizer import load_tokenizer as get_tokenizer
    tok = tokenizer or get_tokenizer()
    
    encodings = {
        "input_ids": [],
        "attention_mask": [],
    }
    
    for text in texts:
        tokens = tok.encode(
            text,
            add_special_tokens=True,
            max_length=max_length,
            truncation=True,
        )
        encodings["input_ids"].append(tokens)
        encodings["attention_mask"].append([1] * len(tokens))
    
    class ConversationDataset(Dataset):
        def __len__(self):
            return len(encodings["input_ids"])
        
        def __getitem__(self, idx):
            return {
                "input_ids": torch.tensor(encodings["input_ids"][idx], dtype=torch.long),
                "attention_mask": torch.tensor(encodings["attention_mask"][idx], dtype=torch.long),
                "labels": torch.tensor(encodings["input_ids"][idx], dtype=torch.long),
            }
    
    return ConversationDataset()
