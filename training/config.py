"""Training configuration for NeoGPT."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    
    model_name: str = "gpt2"
    model_path: str | None = None
    
    data_dir: str = "./data"
    train_file: str = "train.json"
    val_file: str = "val.json"
    
    output_dir: str = "./output"
    log_dir: str = "./logs"
    checkpoint_dir: str = "./checkpoints"
    
    batch_size: int = 8
    eval_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    max_seq_length: int = 2048
    stride: int = 512
    
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    
    num_epochs: int = 3
    max_steps: int = -1
    warmup_steps: int = 500
    save_steps: int = 1000
    eval_steps: int = 1000
    logging_steps: int = 100
    
    max_grad_norm: float = 1.0
    use_gradient_checkpointing: bool = False
    mixed_precision: str = "auto"
    
    num_workers: int = 4
    prefetch_factor: int = 2
    pin_memory: bool = True
    persistent_workers: bool = True
    
    evaluation_strategy: str = "steps"
    save_strategy: str = "steps"
    logging_strategy: str = "steps"
    
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    
    resume_from_checkpoint: str | None = None
    report_to: list[str] = field(default_factory=lambda: ["tensorboard"])
    
    device: str = "cuda"
    distributed: bool = False
    local_rank: int = -1
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_name": self.model_name,
            "model_path": self.model_path,
            "data_dir": self.data_dir,
            "train_file": self.train_file,
            "val_file": self.val_file,
            "output_dir": self.output_dir,
            "batch_size": self.batch_size,
            "eval_batch_size": self.eval_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "max_seq_length": self.max_seq_length,
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "max_steps": self.max_steps,
            "warmup_steps": self.warmup_steps,
            "save_steps": self.save_steps,
            "eval_steps": self.eval_steps,
            "max_grad_norm": self.max_grad_norm,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "mixed_precision": self.mixed_precision,
            "device": self.device,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingConfig":
        """Create from dictionary."""
        return cls(**data)
