"""Training module for NeoGPT.

Provides complete training pipeline with mixed precision, gradient checkpointing, and more.
"""

from training.trainer import Trainer, get_trainer
from training.dataset import Dataset, StreamingDataset
from training.config import TrainingConfig

__all__ = [
    "Trainer",
    "get_trainer",
    "Dataset",
    "StreamingDataset",
    "TrainingConfig",
]
