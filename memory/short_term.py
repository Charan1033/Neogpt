"""Short-term memory for NeoGPT.

Provides working memory for current conversation context.
"""

from dataclasses import dataclass, field
from typing import Any

from utils.logger import LoggerMixin


@dataclass
class MemoryItem:
    """A single memory item."""
    role: str
    content: str
    timestamp: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class ShortTermMemory(LoggerMixin):
    """Short-term memory for conversation context.
    
    Maintains recent conversation history and provides context for the model.
    """
    
    def __init__(self, max_items: int = 10, max_tokens: int = 4096):
        """Initialize short-term memory.
        
        Args:
            max_items: Maximum number of items to retain
            max_tokens: Maximum tokens in memory
        """
        self.max_items = max_items
        self.max_tokens = max_tokens
        self._items: list[MemoryItem] = []
        self._token_count = 0
    
    def add(
        self,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add a message to short-term memory.
        
        Args:
            role: Message role (user, assistant, system)
            content: Message content
            metadata: Optional metadata
        """
        item = MemoryItem(
            role=role,
            content=content,
            metadata=metadata or {},
        )
        
        self._items.append(item)
        
        self._enforce_limits()
    
    def get_context(self, max_items: int | None = None) -> list[MemoryItem]:
        """Get recent context items.
        
        Args:
            max_items: Maximum items to return (None for all)
            
        Returns:
            List of recent memory items
        """
        if max_items is None:
            return list(self._items)
        
        return list(self._items[-max_items:])
    
    def get_conversation_string(self, max_items: int | None = None) -> str:
        """Get conversation as formatted string.
        
        Args:
            max_items: Maximum items to include
            
        Returns:
            Formatted conversation string
        """
        items = self.get_context(max_items)
        
        parts = []
        for item in items:
            parts.append(f"{item.role}: {item.content}")
        
        return "\n".join(parts)
    
    def clear(self) -> None:
        """Clear all short-term memory."""
        self._items.clear()
        self._token_count = 0
    
    def _enforce_limits(self) -> None:
        """Enforce memory limits by removing old items."""
        while len(self._items) > self.max_items:
            self._items.pop(0)
    
    def count(self) -> int:
        """Get number of items in memory."""
        return len(self._items)
    
    def get_last(self, n: int = 1) -> list[MemoryItem]:
        """Get last n items.
        
        Args:
            n: Number of items
            
        Returns:
            List of last items
        """
        return list(self._items[-n:])
    
    def get_all(self) -> list[MemoryItem]:
        """Get all items."""
        return list(self._items)
    
    def remove_last(self) -> MemoryItem | None:
        """Remove and return the last item."""
        if self._items:
            return self._items.pop()
        return None
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "max_items": self.max_items,
            "max_tokens": self.max_tokens,
            "items": [
                {
                    "role": item.role,
                    "content": item.content,
                    "timestamp": item.timestamp,
                    "metadata": item.extra_data,
                }
                for item in self._items
            ],
        }


class ConversationBuffer:
    """Buffer for managing conversation context.
    
    Provides sliding window context management with token-aware trimming.
    """
    
    def __init__(
        self,
        max_tokens: int = 4096,
        system_message: str | None = None,
    ):
        """Initialize conversation buffer.
        
        Args:
            max_tokens: Maximum tokens in buffer
            system_message: Optional system message to prepend
        """
        self.max_tokens = max_tokens
        self.system_message = system_message
        self._messages: list[dict[str, str]] = []
        self._tokenizer = None
    
    def _get_tokenizer(self):
        """Get tokenizer lazily."""
        if self._tokenizer is None:
            from tokenizer import load_tokenizer
            self._tokenizer = load_tokenizer()
        return self._tokenizer
    
    def add_message(self, role: str, content: str) -> None:
        """Add a message to the buffer.
        
        Args:
            role: Message role
            content: Message content
        """
        self._messages.append({"role": role, "content": content})
        self._trim()
    
    def _count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        tokenizer = self._get_tokenizer()
        return tokenizer.get_token_count(text)
    
    def _trim(self) -> None:
        """Trim messages to stay within token limit."""
        if self.system_message:
            system_tokens = self._count_tokens(self.system_message)
        else:
            system_tokens = 0
        
        available_tokens = self.max_tokens - system_tokens
        
        total_tokens = system_tokens
        for msg in self._messages:
            total_tokens += self._count_tokens(msg["content"])
        
        while total_tokens > available_tokens and len(self._messages) > 1:
            removed = self._messages.pop(0)
            total_tokens -= self._count_tokens(removed["content"])
    
    def get_messages(self) -> list[dict[str, str]]:
        """Get all messages."""
        messages = []
        
        if self.system_message:
            messages.append({"role": "system", "content": self.system_message})
        
        messages.extend(self._messages)
        
        return messages
    
    def clear(self) -> None:
        """Clear all messages."""
        self._messages.clear()
    
    def count(self) -> int:
        """Get number of messages."""
        return len(self._messages)
