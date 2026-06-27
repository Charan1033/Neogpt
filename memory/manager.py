"""Memory manager for NeoGPT.

Unified interface for managing both short-term and long-term memory.
"""

import asyncio
from typing import Any

from config import get_settings
from memory.short_term import ShortTermMemory, ConversationBuffer
from memory.long_term import LongTermMemory
from utils.logger import get_logger, LoggerMixin

logger = get_logger(__name__)


class MemoryManager(LoggerMixin):
    """Manages both short-term and long-term memory.
    
    Provides unified interface for storing and retrieving memories
    with automatic importance detection and memory optimization.
    """
    
    def __init__(self, user_id: int):
        """Initialize memory manager.
        
        Args:
            user_id: User ID for memory isolation
        """
        settings = get_settings()
        
        self.user_id = user_id
        
        self.short_term = ShortTermMemory(
            max_items=settings.memory.short_term_limit,
            max_tokens=settings.memory.compression_threshold,
        )
        
        self.long_term: LongTermMemory | None = None
        
        self.conversation_buffer = ConversationBuffer(
            max_tokens=settings.memory.compression_threshold,
        )
    
    async def initialize(self) -> None:
        """Initialize long-term memory."""
        if self.long_term is None:
            self.long_term = LongTermMemory(user_id=self.user_id)
            await self.long_term.initialize()
    
    async def add_message(
        self,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add a message to memory.
        
        Args:
            role: Message role (user, assistant, system)
            content: Message content
            metadata: Optional metadata
        """
        self.short_term.add(role, content, metadata)
        self.conversation_buffer.add_message(role, content)
        
        await self._extract_and_store_memories(role, content, metadata)
    
    async def _extract_and_store_memories(
        self,
        role: str,
        content: str,
        metadata: dict[str, Any] | None,
    ) -> None:
        """Extract important information and store in long-term memory.
        
        Args:
            role: Message role
            content: Message content
            metadata: Message metadata
        """
        if self.long_term is None:
            await self.initialize()
        
        importance = 0.5
        
        if role == "user":
            if "remember" in content.lower() or "don't forget" in content.lower():
                importance = 0.8
            elif "prefer" in content.lower() or "like" in content.lower():
                importance = 0.7
                if self.long_term:
                    await self.long_term.store(
                        content=content,
                        memory_type="preference",
                        importance=importance,
                    )
                return
        
        if importance >= 0.5 and self.long_term:
            await self.long_term.store(
                content=content,
                memory_type="conversation",
                importance=importance,
                metadata=metadata,
            )
    
    async def get_relevant_context(
        self,
        query: str,
        max_items: int = 10,
    ) -> str:
        """Get relevant context for a query.
        
        Args:
            query: Query to find context for
            max_items: Maximum context items
            
        Returns:
            Combined context string
        """
        context_parts = []
        
        short_term = self.short_term.get_context(max_items=max_items)
        for item in short_term:
            context_parts.append(f"{item.role}: {item.content}")
        
        if self.long_term:
            memories = await self.long_term.retrieve(query, top_k=5)
            for memory in memories:
                context_parts.append(f"[Memory] {memory['content']}")
        
        return "\n".join(context_parts)
    
    async def get_conversation_history(self) -> list[dict[str, str]]:
        """Get full conversation history.
        
        Returns:
            List of conversation messages
        """
        return self.conversation_buffer.get_messages()
    
    async def clear_short_term(self) -> None:
        """Clear short-term memory only."""
        self.short_term.clear()
        self.conversation_buffer.clear()
    
    async def clear_all(self) -> None:
        """Clear all memory."""
        self.short_term.clear()
        self.conversation_buffer.clear()
        
        if self.long_term:
            await self.long_term.delete_old_memories(days=0)
    
    async def summarize_and_store(self, conversation_id: int) -> str:
        """Summarize conversation and store in long-term memory.
        
        Args:
            conversation_id: Conversation to summarize
            
        Returns:
            Summary text
        """
        if self.long_term is None:
            await self.initialize()
        
        summary = await self.long_term.summarize_conversation(conversation_id)
        
        await self.clear_short_term()
        
        return summary
    
    async def get_preferences(self) -> dict[str, Any]:
        """Get user preferences.
        
        Returns:
            Dictionary of preferences
        """
        if self.long_term is None:
            await self.initialize()
        
        return await self.long_term.get_preferences()
    
    async def store_preference(self, key: str, value: Any) -> None:
        """Store a user preference.
        
        Args:
            key: Preference key
            value: Preference value
        """
        if self.long_term is None:
            await self.initialize()
        
        await self.long_term.store_preference(key, value)
    
    async def search_memories(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Search long-term memories.
        
        Args:
            query: Search query
            limit: Maximum results
            
        Returns:
            List of matching memories
        """
        if self.long_term is None:
            await self.initialize()
        
        return await self.long_term.search(query, limit)
    
    def get_stats(self) -> dict[str, Any]:
        """Get memory statistics.
        
        Returns:
            Dictionary of statistics
        """
        stats = {
            "short_term_items": self.short_term.count(),
            "short_term_max": self.short_term.max_items,
            "conversation_buffer_size": self.conversation_buffer.count(),
        }
        
        if self.long_term:
            long_term_stats = self.long_term.get_stats()
            stats.update({
                "long_term_memories": long_term_stats.get("total_memories", 0),
                "long_term_by_type": long_term_stats.get("by_type", {}),
            })
        
        return stats


_global_managers: dict[int, MemoryManager] = {}


async def get_memory_manager(user_id: int) -> MemoryManager:
    """Get or create memory manager for user.
    
    Args:
        user_id: User ID
        
    Returns:
        MemoryManager instance
    """
    global _global_managers
    
    if user_id not in _global_managers:
        _global_managers[user_id] = MemoryManager(user_id=user_id)
        await _global_managers[user_id].initialize()
    
    return _global_managers[user_id]


async def close_all_managers() -> None:
    """Close all memory managers."""
    global _global_managers
    _global_managers.clear()
