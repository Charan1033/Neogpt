"""GPT-style language model implementation.

A decoder-only transformer with multi-head self-attention, feed-forward layers,
and various decoding strategies.
"""

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from utils.logger import get_logger, LoggerMixin

logger = get_logger(__name__)


@dataclass
class GPTConfig:
    """Configuration for GPT model."""
    vocab_size: int = 50257
    max_position_embeddings: int = 2048
    n_positions: int = 2048
    n_ctx: int = 2048
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    n_inner: int | None = None
    activation_function: str = "gelu"
    dropout: float = 0.0
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    layer_norm_epsilon: float = 1e-5
    initializer_range: float = 0.02
    scale_attn_weights: bool = True
    scale_attn_by_inverse_layer_idx: bool = False
    initial_norm: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 3


@dataclass
class GenerationResult:
    """Result from text generation."""
    text: str
    tokens: list[int]
    logprobs: list[float] | None = None
    completion_length: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class LayerNorm(nn.Module):
    """Layer normalization with optional bias."""
    
    def __init__(self, normalized_shape: int, eps: float = 1e-5, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape)) if bias else None
        self.eps = eps
        self.normalized_shape = (normalized_shape,)
    
    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)


class Conv1D(nn.Module):
    """1D convolution for linear layers."""
    
    def __init__(self, nf: int, nx: int):
        super().__init__()
        self.nf = nf
        self.weight = nn.Parameter(torch.empty(nx, nf))
        self.bias = nn.Parameter(torch.zeros(nf))
        nn.init.normal_(self.weight, std=0.02)
    
    def forward(self, x: Tensor) -> Tensor:
        size_out = x.size()[:-1] + (self.nf,)
        x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        return x.view(size_out)


class Attention(nn.Module):
    """Multi-head self-attention."""
    
    def __init__(self, config: GPTConfig, is_cross_attention: bool = False):
        super().__init__()
        max_positions = config.max_position_embeddings
        
        self.register_buffer(
            "bias",
            torch.tril(torch.ones((max_positions, max_positions), dtype=torch.bool)).view(
                1, 1, max_positions, max_positions
            ),
        )
        self.register_buffer("masked_bias", torch.tensor(-1e4))
        
        self.embed_dim = config.n_embd
        self.num_heads = config.n_head
        self.head_dim = self.embed_dim // self.num_heads
        self.split_size = self.embed_dim
        
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads "
                f"(got {self.embed_dim} and {self.num_heads})"
            )
        
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        if is_cross_attention:
            self.c_attn = Conv1D(self.embed_dim * 2, self.embed_dim)
            self.c_enc_dec = Conv1D(self.embed_dim, self.embed_dim)
        else:
            self.c_attn = Conv1D(self.embed_dim * 3, self.embed_dim)
        
        self.c_proj = Conv1D(self.embed_dim, self.embed_dim)
        
        self.attn_dropout = nn.Dropout(config.attention_dropout)
        self.resid_dropout = nn.Dropout(config.residual_dropout)
        
        self.config = config
    
    def _attn(self, query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Compute attention scores and apply mask."""
        attn_weights = torch.matmul(query, key.transpose(-1, -2))
        
        attn_weights = attn_weights / math.sqrt(value.size(-1))
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        
        attn_output = torch.matmul(attn_weights, value)
        
        return attn_output, attn_weights
    
    def merge_heads(self, x: Tensor) -> Tensor:
        """Merge attention heads."""
        x = x.permute(0, 2, 1, 3).contiguous()
        new_shape = x.size()[:-2] + (x.size(-2) * x.size(-1),)
        return x.view(new_shape)
    
    def split_heads(self, x: Tensor, is_cross_attention: bool = False) -> Tensor:
        """Split attention heads."""
        new_shape = x.size()[:-1] + (self.num_heads, self.head_dim)
        x = x.view(new_shape)
        if is_cross_attention:
            return x.permute(0, 2, 1, 3)
        return x.permute(0, 2, 1, 3)
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        layer_past: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
        encoder_hidden_states: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, tuple[Tensor, Tensor] | None]:
        """Forward pass for attention."""
        is_cross_attention = encoder_hidden_states is not None
        
        if is_cross_attention:
            query = self.split_heads(self.c_attn(hidden_states))
            key, value = self.split_heads(self.c_enc_dec(encoder_hidden_states), is_cross_attention=True).chunk(2, dim=-1)
            attention_mask = None
        else:
            query, key, value = self.split_heads(self.c_attn(hidden_states)).chunk(3, dim=-1)
        
        if layer_past is not None:
            past_key, past_value = layer_past
            key = torch.cat((past_key, key), dim=-2)
            value = torch.cat((past_value, value), dim=-2)
        
        if use_cache:
            present = (key, value)
        else:
            present = None
        
        attn_output, attn_weights = self._attn(query, key, value, attention_mask)
        
        attn_output = self.merge_heads(attn_output)
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)
        
        return attn_output, attn_weights, present


class MLP(nn.Module):
    """MLP with GELU activation."""
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        n_state = config.n_inner or 4 * config.n_embd
        
        self.c_fc = Conv1D(n_state, config.n_embd)
        self.c_proj = Conv1D(config.n_embd, n_state)
        self.act = F.gelu
        self.dropout = nn.Dropout(config.residual_dropout)
    
    def forward(self, x: Tensor) -> Tensor:
        x = self.c_fc(x)
        x = self.act(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """Transformer block with attention and MLP."""
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn = Attention(config)
        self.ln_2 = LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.mlp = MLP(config)
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        layer_past: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, Tensor | None, tuple[Tensor, Tensor] | None]:
        """Forward pass for transformer block."""
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)
        
        attn_output, present, kv_cache = self.attn(
            hidden_states,
            attention_mask=attention_mask,
            layer_past=layer_past,
            use_cache=use_cache,
        )
        
        hidden_states = residual + attn_output
        
        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        mlp_output = self.mlp(hidden_states)
        hidden_states = residual + mlp_output
        
        if layer_past is not None:
            kv_cache = (layer_past[0], layer_past[1], present[0], present[1])
        
        return hidden_states, None, kv_cache


class GPTModel(nn.Module, LoggerMixin):
    """GPT-style decoder-only transformer model."""
    
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            "wpe": nn.Embedding(config.max_position_embeddings, config.n_embd),
            "drop": nn.Dropout(config.dropout),
            "h": nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            "ln_f": LayerNorm(config.n_embd, eps=config.layer_norm_epsilon),
        })
        
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        self.apply(self._init_weights)
        
        logger.info(f"Initialized GPT model: {config.n_layer} layers, {config.n_embd} embedding dim")
    
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize weights."""
        if isinstance(module, (nn.Linear, Conv1D)):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, LayerNorm):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()
    
    def get_position_ids(self, input_ids: Tensor) -> Tensor:
        """Get position IDs for input."""
        batch_size, seq_len = input_ids.shape
        position_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        return position_ids
    
    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        token_type_ids: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: tuple | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, Tensor | None, tuple | None]:
        """Forward pass."""
        input_shape = input_ids.size()
        input_ids = input_ids.view(-1, input_shape[-1])
        batch_size = input_ids.shape[0]
        
        if position_ids is None:
            position_ids = self.get_position_ids(input_ids)
        
        past_length = 0
        past_key_values = past_key_values or []
        
        if past_key_values:
            past_length = past_key_values[0][0].size(-2)
        
        if position_ids.device == torch.device("meta"):
            position_ids = torch.arange(past_length, input_shape[-1] + past_length, dtype=torch.long)
            position_ids = position_ids.view(1, -1).expand(input_shape[0], -1)
        
        device = input_ids.device
        
        attention_mask = torch.ones((batch_size, input_shape[-1] + past_length), device=device)
        
        if past_key_values:
            attention_mask = attention_mask[:, past_length:]
        
        attention_mask = attention_mask[:, None, None, :]
        attention_mask = attention_mask.to(dtype=next(self.parameters()).dtype)
        attention_mask = (1.0 - attention_mask) * -10000.0
        
        token_embeddings = self.transformer.wte(input_ids)
        position_embeddings = self.transformer.wpe(position_ids)
        
        hidden_states = token_embeddings + position_embeddings
        hidden_states = self.transformer.drop(hidden_states)
        
        presents = [] if use_cache else None
        kv_cache = None
        
        for i, block in enumerate(self.transformer.h):
            past_layer = past_key_values[i] if i < len(past_key_values) else None
            
            hidden_states, _, kv_cache = block(
                hidden_states,
                attention_mask=attention_mask,
                layer_past=past_layer,
                use_cache=use_cache,
            )
            
            if use_cache:
                presents.append(kv_cache)
        
        hidden_states = self.transformer.ln_f(hidden_states)
        
        lm_logits = self.lm_head(hidden_states)
        
        return lm_logits, presents, hidden_states
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_length: int = 100,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        num_beams: int = 1,
        do_sample: bool = True,
        pad_token_id: int | None = None,
        eos_token_id: int | None = None,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Generate text using the model."""
        batch_size = input_ids.shape[0]
        device = input_ids.device
        
        pad_token_id = pad_token_id or self.config.pad_token_id
        eos_token_id = eos_token_id or self.config.eos_token_id
        
        past_key_values = None
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        for _ in range(max_length):
            outputs = self.forward(
                input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            
            logits, present, _ = outputs
            past_key_values = present
            
            next_token_logits = logits[:, -1, :] / temperature
            
            if top_k is not None and top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
            
            if top_p is not None and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = float('-inf')
            
            if not do_sample:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            
            finished = finished | (next_token.squeeze(-1) == eos_token_id)
            
            if finished.all():
                break
        
        return input_ids
    
    def count_parameters(self, trainable_only: bool = False) -> int:
        """Count model parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
    
    def get_num_params(self, trainable_only: bool = False) -> int:
        """Get number of parameters."""
        return self.count_parameters(trainable_only)


class ModelLoader:
    """Load and save model checkpoints."""
    
    @staticmethod
    def load(
        model_name: str = "gpt2",
        device: str = "cuda",
        dtype: str = "float32",
    ) -> tuple[nn.Module, GPTConfig]:
        """Load a pre-trained model.
        
        Args:
            model_name: Model name or path
            device: Device to load on
            dtype: Data type (float32, float16, bfloat16)
            
        Returns:
            Tuple of (model, config)
        """
        from transformers import GPT2LMHeadModel, GPT2Config
        
        logger.info(f"Loading model: {model_name}")
        
        config = GPT2Config.from_pretrained(model_name)
        gpt_config = GPTConfig(
            vocab_size=config.vocab_size,
            max_position_embeddings=config.max_position_embeddings,
            n_embd=config.n_embd,
            n_layer=config.n_layer,
            n_head=config.n_head,
            n_inner=config.n_inner,
        )
        
        model = GPT2LMHeadModel.from_pretrained(model_name, config=config)
        
        if dtype == "float16":
            model = model.half()
        elif dtype == "bfloat16":
            model = model.bfloat16()
        
        model = model.to(device)
        model.eval()
        
        logger.info(f"Loaded {model_name} on {device}")
        
        return model, gpt_config
    
    @staticmethod
    def save(model: nn.Module, path: str) -> None:
        """Save model checkpoint.
        
        Args:
            model: Model to save
            path: Path to save to
        """
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        
        torch.save(model.state_dict(), path)
        logger.info(f"Saved model to {path}")
    
    @staticmethod
    def load_checkpoint(path: str, device: str = "cuda") -> dict[str, Any]:
        """Load model checkpoint.
        
        Args:
            path: Path to checkpoint
            device: Device to load on
            
        Returns:
            State dict
        """
        checkpoint = torch.load(path, map_location=device)
        logger.info(f"Loaded checkpoint from {path}")
        return checkpoint
