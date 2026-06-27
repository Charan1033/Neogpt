"""Training trainer for NeoGPT.

Provides complete training pipeline with gradient accumulation, mixed precision,
checkpointing, and distributed training support.
"""

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config import get_settings
from utils.logger import get_logger, LoggerMixin

logger = get_logger(__name__)


@dataclass
class TrainingMetrics:
    """Training metrics container."""
    epoch: int = 0
    step: int = 0
    loss: float = 0.0
    learning_rate: float = 0.0
    train_loss: float = 0.0
    val_loss: float = 0.0
    gradient_norm: float = 0.0
    elapsed_time: float = 0.0
    tokens_per_second: float = 0.0
    steps_per_second: float = 0.0


class Trainer(LoggerMixin):
    """Trainer for language model training."""
    
    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        gradient_accumulation_steps: int = 1,
        max_grad_norm: float = 1.0,
        mixed_precision: bool = True,
        gradient_checkpointing: bool = False,
        log_dir: str = "./logs",
        checkpoint_dir: str = "./checkpoints",
        save_steps: int = 1000,
        eval_steps: int = 1000,
        max_steps: int = -1,
        num_epochs: int = 3,
        device: str = "cuda",
        local_rank: int = -1,
    ):
        """Initialize trainer.
        
        Args:
            model: Model to train
            train_dataloader: Training data loader
            val_dataloader: Validation data loader
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            gradient_accumulation_steps: Gradient accumulation steps
            max_grad_norm: Maximum gradient norm
            mixed_precision: Use mixed precision training
            gradient_checkpointing: Use gradient checkpointing
            log_dir: Directory for logs
            checkpoint_dir: Directory for checkpoints
            save_steps: Steps between checkpoints
            eval_steps: Steps between evaluations
            max_steps: Maximum training steps (-1 for full epochs)
            num_epochs: Number of epochs
            device: Device to train on
            local_rank: Local rank for distributed training
        """
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.mixed_precision = mixed_precision
        self.gradient_checkpointing = gradient_checkpointing
        self.log_dir = Path(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_steps = save_steps
        self.eval_steps = eval_steps
        self.max_steps = max_steps
        self.num_epochs = num_epochs
        self.device = device
        self.local_rank = local_rank
        
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        if optimizer is None:
            self.optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=2e-5,
                betas=(0.9, 0.999),
                eps=1e-8,
            )
        else:
            self.optimizer = optimizer
        
        self.scheduler = scheduler
        self.scaler = GradScaler() if mixed_precision else None
        
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        
        self.metrics = TrainingMetrics()
        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        
        if gradient_checkpointing:
            self._enable_gradient_checkpointing()
    
    def _enable_gradient_checkpointing(self) -> None:
        """Enable gradient checkpointing to save memory."""
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        else:
            for module in self.model.modules():
                if hasattr(module, "gradient_checkpointing"):
                    module.gradient_checkpointing = True
        self.logger.info("Gradient checkpointing enabled")
    
    def train(self) -> dict[str, Any]:
        """Run full training loop.
        
        Returns:
            Final training metrics
        """
        self.logger.info("Starting training")
        
        self.model.train()
        
        for epoch in range(self.num_epochs):
            self.epoch = epoch
            self.logger.info(f"Epoch {epoch + 1}/{self.num_epochs}")
            
            epoch_metrics = self._train_epoch()
            
            if self.val_dataloader:
                val_metrics = self._evaluate()
                self.logger.info(f"Validation loss: {val_metrics['loss']:.4f}")
                
                if val_metrics["loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["loss"]
                    self._save_checkpoint("best")
            
            self._save_checkpoint(f"epoch-{epoch}")
        
        self.writer.close()
        
        return {
            "best_val_loss": self.best_val_loss,
            "total_steps": self.global_step,
        }
    
    def _train_epoch(self) -> dict[str, Any]:
        """Train for one epoch."""
        total_loss = 0.0
        num_batches = 0
        epoch_start = time.time()
        
        self.model.zero_grad()
        
        for step, batch in enumerate(self.train_dataloader):
            if self.max_steps > 0 and self.global_step >= self.max_steps:
                break
            
            loss = self._training_step(batch)
            
            total_loss += loss
            num_batches += 1
            
            if step % 100 == 0:
                self.logger.info(
                    f"Step {step}/{len(self.train_dataloader)} | "
                    f"Loss: {loss:.4f} | "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.2e}"
                )
            
            if (self.global_step + 1) % self.save_steps == 0:
                self._save_checkpoint(f"step-{self.global_step}")
            
            if (self.global_step + 1) % self.eval_steps == 0 and self.val_dataloader:
                val_metrics = self._evaluate()
                self.logger.info(f"Validation loss: {val_metrics['loss']:.4f}")
                self.model.train()
        
        epoch_time = time.time() - epoch_start
        
        return {
            "loss": total_loss / num_batches if num_batches > 0 else 0.0,
            "epoch_time": epoch_time,
        }
    
    def _training_step(self, batch: dict[str, Any]) -> float:
        """Single training step."""
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch.get("attention_mask")
        labels = batch.get("labels", input_ids)
        
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        labels = labels.to(self.device)
        
        if self.mixed_precision:
            with autocast():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss / self.gradient_accumulation_steps
            
            self.scaler.scale(loss).backward()
        else:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / self.gradient_accumulation_steps
            loss.backward()
        
        if (self.global_step + 1) % self.gradient_accumulation_steps == 0:
            if self.mixed_precision:
                self.scaler.unscale_(self.optimizer)
            
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.max_grad_norm,
            )
            
            if self.mixed_precision:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            
            if self.scheduler:
                self.scheduler.step()
            
            self.optimizer.zero_grad()
            
            self._log_metrics({"grad_norm": grad_norm})
        
        self.global_step += 1
        
        return loss.item() * self.gradient_accumulation_steps
    
    def _evaluate(self) -> dict[str, Any]:
        """Evaluate on validation set."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_dataloader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch.get("attention_mask")
                labels = batch.get("labels", input_ids)
                
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                labels = labels.to(self.device)
                
                if self.mixed_precision:
                    with autocast():
                        outputs = self.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                        )
                else:
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                
                total_loss += outputs.loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        return {"loss": avg_loss}
    
    def _log_metrics(self, additional_metrics: dict[str, Any] | None = None) -> None:
        """Log metrics to tensorboard."""
        metrics = {
            "train/loss": self.metrics.loss,
            "train/learning_rate": self.optimizer.param_groups[0]["lr"],
        }
        
        if additional_metrics:
            metrics.update(additional_metrics)
        
        for key, value in metrics.items():
            self.writer.add_scalar(key, value, self.global_step)
    
    def _save_checkpoint(self, name: str) -> None:
        """Save training checkpoint."""
        checkpoint = {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
        }
        
        if self.scheduler:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        
        if self.scaler:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()
        
        checkpoint_path = self.checkpoint_dir / f"checkpoint-{name}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        self.logger.info(f"Saved checkpoint to {checkpoint_path}")
    
    def load_checkpoint(self, path: str) -> None:
        """Load training checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        
        if self.scheduler and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        if self.scaler and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        
        self.logger.info(f"Loaded checkpoint from {path}")
    
    def save_model(self, path: str) -> None:
        """Save final model."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save(self.model.state_dict(), path)
        self.logger.info(f"Saved model to {path}")


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.0,
        mode: str = "min",
    ):
        """Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait
            min_delta: Minimum change to qualify as improvement
            mode: "min" or "max"
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        """Check if training should stop.
        
        Args:
            score: Current validation score
            
        Returns:
            True if should stop
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == "min":
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        
        return False


class LearningRateScheduler:
    """Custom learning rate scheduler."""
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        num_warmup_steps: int = 500,
        num_training_steps: int = 10000,
        scheduler_type: str = "cosine",
    ):
        """Initialize scheduler.
        
        Args:
            optimizer: Optimizer
            num_warmup_steps: Warmup steps
            num_training_steps: Total training steps
            scheduler_type: Type of scheduler
        """
        self.optimizer = optimizer
        self.num_warmup_steps = num_warmup_steps
        self.num_training_steps = num_training_steps
        self.scheduler_type = scheduler_type
        self.current_step = 0
    
    def step(self) -> None:
        """Step the scheduler."""
        self.current_step += 1
        
        if self.scheduler_type == "linear":
            lr = self._get_linear_schedule()
        elif self.scheduler_type == "cosine":
            lr = self._get_cosine_schedule()
        elif self.scheduler_type == "constant":
            lr = self._get_constant_schedule()
        else:
            lr = self._get_linear_schedule()
        
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
    
    def _get_linear_schedule(self) -> float:
        """Linear schedule with warmup."""
        if self.current_step < self.num_warmup_steps:
            return self._get_warmup_lr()
        
        progress = (self.current_step - self.num_warmup_steps) / max(1, self.num_training_steps - self.num_warmup_steps)
        return max(0.0, 1.0 - progress)
    
    def _get_cosine_schedule(self) -> float:
        """Cosine schedule with warmup."""
        if self.current_step < self.num_warmup_steps:
            return self._get_warmup_lr()
        
        progress = (self.current_step - self.num_warmup_steps) / max(1, self.num_training_steps - self.num_warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    
    def _get_constant_schedule(self) -> float:
        """Constant schedule."""
        if self.current_step < self.num_warmup_steps:
            return self._get_warmup_lr()
        return 1.0
    
    def _get_warmup_lr(self) -> float:
        """Warmup learning rate."""
        return float(self.current_step) / float(max(1, self.num_warmup_steps))


import math


def get_trainer(
    model: nn.Module,
    train_dataloader: DataLoader,
    **kwargs,
) -> Trainer:
    """Factory function to create trainer.
    
    Args:
        model: Model to train
        train_dataloader: Training data loader
        **kwargs: Additional trainer arguments
        
    Returns:
        Trainer instance
    """
    return Trainer(model=model, train_dataloader=train_dataloader, **kwargs)
