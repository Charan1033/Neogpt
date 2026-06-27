"""Long-term memory for NeoGPT.

Provides persistent storage and retrieval of important information.
"""

import asyncio
from datetime import datetime
from typing import Any

from database import Database, get_database
from database.repositories import MemoryRepository
from embeddings import get_embedding_generator
from utils.logger import get_logger, LoggerMixin

logger = get_logger(__name__)


class LongTermMemory(LoggerMixin):
    """Long-term memory for persistent storage.
    
    Stores important information from conversations and retrieves
    relevant memories when needed.
    """
    
    def __init__(
        self,
        user_id: int,
        database: Database | None = None,
        max_memories: int = 1000,
        importance_threshold: float = 0.5,
    ):
        """Initialize long-term memory.
        
        Args:
            user_id: User ID for memory isolation
            database: Database instance
            max_memories: Maximum memories to store
            importance_threshold: Minimum importance to store
        """
        self.user_id = user_id
        self.database = database
        self.max_memories = max_memories
        self.importance_threshold = importance_threshold
        self._embedding_generator = None
        self._repo: MemoryRepository | None = None
    
    async def initialize(self) -> None:
        """Initialize memory components."""
        if self.database is None:
            self.database = await get_database()
        
        self._embedding_generator = await get_embedding_generator()
        
        async with self.database.session() as session:
            self._repo = MemoryRepository(session)
    
    async def store(
        self,
        content: str,
        memory_type: str = "fact",
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
        conversation_id: int | None = None,
    ) -> int:
        """Store a memory.
        
        Args:
            content: Memory content
            memory_type: Type of memory (fact, preference, etc.)
            importance: Importance score (0-1)
            metadata: Additional metadata
            conversation_id: Associated conversation ID
            
        Returns:
            Memory ID
        """
        if self._repo is None:
            await self.initialize()
        
        if importance < self.importance_threshold:
            self.logger.debug(f"Memory importance {importance} below threshold, skipping")
            return -1
        
        memory = await self._repo.create_memory(
            user_id=self.user_id,
            memory_type=memory_type,
            content=content,
            importance=importance,
            conversation_id=conversation_id,
        )
        
        await self.database.session.commit()
        
        self.logger.debug(f"Stored memory: {memory.id}")
        return memory.id
    
    async def retrieve(
        self,
        query: str,
        memory_type: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant memories.
        
        Args:
            query: Query to search for
            memory_type: Filter by memory type
            top_k: Number of memories to retrieve
            
        Returns:
            List of relevant memories
        """
        if self._repo is None:
            await self.initialize()
        
        memories = await self._repo.get_user_memories(
            user_id=self.user_id,
            memory_type=memory_type,
            limit=top_k * 2,
        )
        
        if not memories:
            return []
        
        memory_texts = [m.content for m in memories]
        
        results = await self._embedding_generator.find_similar(
            query=query,
            texts=memory_texts,
            top_k=top_k,
        )
        
        retrieved = []
        for idx, score in results:
            if idx < len(memories):
                memory = memories[idx]
                await self._repo.increment_access(memory.id)
                retrieved.append({
                    "id": memory.id,
                    "content": memory.content,
                    "type": memory.memory_type,
                    "importance": memory.importance,
                    "score": score,
                    "created_at": memory.created_at.isoformat() if memory.created_at else None,
                })
        
        return retrieved
    
    async def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Search memories by content.
        
        Args:
            query: Search query
            limit: Maximum results
            
        Returns:
            List of matching memories
        """
        if self._repo is None:
            await self.initialize()
        
        memories = await self._repo.search_memories(
            user_id=self.user_id,
            query=query,
            limit=limit,
        )
        
        return [
            {
                "id": m.id,
                "content": m.content,
                "type": m.memory_type,
                "importance": m.importance,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in memories
        ]
    
    async def get_preferences(self) -> dict[str, Any]:
        """Get user preferences from memory.
        
        Returns:
            Dictionary of preferences
        """
        preferences = {}
        
        memories = await self._repo.get_user_memories(
            user_id=self.user_id,
            memory_type="preference",
            limit=100,
        )
        
        for memory in memories:
            try:
                import json
                pref = json.loads(memory.content)
                preferences.update(pref)
            except (json.JSONDecodeError, TypeError):
                preferences[memory.content] = memory.extra_data
        
        return preferences
    
    async def store_preference(self, key: str, value: Any) -> None:
        """Store a user preference.
        
        Args:
            key: Preference key
            value: Preference value
        """
        import json
        content = json.dumps({key: value})
        
        await self.store(
            content=content,
            memory_type="preference",
            importance=0.8,
        )
    
    async def summarize_conversation(
        self,
        conversation_id: int,
        max_summary_length: int = 500,
    ) -> str:
        """Summarize a conversation and store key points.
        
        Args:
            conversation_id: Conversation to summarize
            max_summary_length: Maximum summary length
            
        Returns:
            Summary text
        """
        from database.repositories import MessageRepository
        
        async with self.database.session() as session:
            repo = MessageRepository(session)
            messages = await repo.get_conversation_messages(
                conversation_id=conversation_id,
                limit=100,
            )
        
        if not messages:
            return ""
        
        conversation_text = "\n".join(
            f"{m.role}: {m.content}" for m in messages
        )
        
        summary = conversation_text[:max_summary_length]
        if len(conversation_text) > max_summary_length:
            summary += "..."
        
        await self.store(
            content=summary,
            memory_type="conversation_summary",
            importance=0.6,
            metadata={"conversation_id": conversation_id},
        )
        
        return summary
    
    async def get_memories_by_type(
        self,
        memory_type: str,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Get memories by type.
        
        Args:
            memory_type: Type of memories
            limit: Maximum results
            
        Returns:
            List of memories
        """
        if self._repo is None:
            await self.initialize()
        
        memories = await self._repo.get_user_memories(
            user_id=self.user_id,
            memory_type=memory_type,
            limit=limit,
        )
        
        return [
            {
                "id": m.id,
                "content": m.content,
                "importance": m.importance,
                "access_count": m.access_count,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in memories
        ]
    
    async def delete_old_memories(self, days: int = 90) -> int:
        """Delete old memories.
        
        Args:
            days: Delete memories older than this
            
        Returns:
            Number of deleted memories
        """
        from datetime import timedelta
        
        cutoff = datetime.utcnow() - timedelta(days=days)
        
        if self._repo is None:
            await self.initialize()
        
        count = 0
        memories = await self._repo.get_user_memories(
            user_id=self.user_id,
            limit=10000,
        )
        
        for memory in memories:
            if memory.created_at and memory.created_at < cutoff:
                if memory.importance < 0.5:
                    await self.database.session.delete(memory)
                    count += 1
        
        await self.database.session.commit()
        
        self.logger.info(f"Deleted {count} old memories")
        return count
    
    async def get_stats(self) -> dict[str, Any]:
        """Get memory statistics.
        
        Returns:
            Dictionary of statistics
        """
        if self._repo is None:
            await self.initialize()
        
        memories = await self._repo.get_user_memories(
            user_id=self.user_id,
            limit=10000,
        )
        
        type_counts: dict[str, int] = {}
        total_access = 0
        
        for memory in memories:
            type_counts[memory.memory_type] = type_counts.get(memory.memory_type, 0) + 1
            total_access += memory.access_count
        
        return {
            "total_memories": len(memories),
            "by_type": type_counts,
            "total_accesses": total_access,
            "max_memories": self.max_memories,
        }


class MemoryCompressor:
    """Compresses memories to save space while preserving important information."""
    
    def __init__(self, embedding_generator=None):
        """Initialize memory compressor.
        
        Args:
            embedding_generator: Embedding generator for similarity
        """
        self.embedding_generator = embedding_generator
    
    async def compress_memories(
        self,
        memories: list[dict[str, Any]],
        target_count: int = 100,
    ) -> list[dict[str, Any]]:
        """Compress memories by merging similar ones.
        
        Args:
            memories: List of memories
            target_count: Target number of memories
            
        Returns:
            Compressed list of memories
        """
        if len(memories) <= target_count:
            return memories
        
        if self.embedding_generator is None:
            self.embedding_generator = await get_embedding_generator()
        
        compressed = []
        processed_indices: set[int] = set()
        
        memories_sorted = sorted(
            memories,
            key=lambda m: m.get("importance", 0),
            reverse=True,
        )
        
        for i, memory in enumerate(memories_sorted):
            if i in processed_indices:
                continue
            
            similar_group = [memory]
            processed_indices.add(i)
            
            for j, other in enumerate(memories_sorted):
                if j in processed_indices:
                    continue
                
                similarity = await self.embedding_generator.compute_similarity(
                    memory["content"],
                    other["content"],
                )
                
                if similarity > 0.8:
                    similar_group.append(other)
                    processed_indices.add(j)
            
            if len(similar_group) == 1:
                compressed.append(memory)
            else:
                merged = self._merge_memories(similar_group)
                compressed.append(merged)
            
            if len(compressed) >= target_count:
                break
        
        return compressed[:target_count]
    
    def _merge_memories(
        self,
        memories: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Merge multiple memories into one.
        
        Args:
            memories: List of memories to merge
            
        Returns:
            Merged memory
        """
        if not memories:
            return {}
        
        merged = memories[0].copy()
        
        merged["content"] = memories[0]["content"]
        
        merged["importance"] = max(
            m.get("importance", 0) for m in memories
        )
        
        merged["access_count"] = sum(
            m.get("access_count", 0) for m in memories
        )
        
        return merged
