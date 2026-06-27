"""Repository layer for database operations.

Provides async CRUD operations for all database models.
"""

from datetime import datetime
from typing import Any, TypeVar

from sqlalchemy import select, update, delete, func, or_, and_
from sqlalchemy.ext.asyncio import AsyncSession

from database.models import (
    User,
    Conversation,
    Message,
    Memory,
    Document,
    Embedding,
    SearchCache,
    UserSettings,
    APIKey,
)

ModelType = TypeVar("ModelType")


class BaseRepository:
    """Base repository with common CRUD operations."""
    
    def __init__(self, session: AsyncSession):
        """Initialize repository.
        
        Args:
            session: Async database session
        """
        self.session = session
    
    async def create(self, model: ModelType) -> ModelType:
        """Create a new record.
        
        Args:
            model: Model instance to create
            
        Returns:
            Created model instance
        """
        self.session.add(model)
        await self.session.flush()
        await self.session.refresh(model)
        return model
    
    async def get_by_id(self, model_class: type[ModelType], id: int) -> ModelType | None:
        """Get record by ID.
        
        Args:
            model_class: Model class
            id: Record ID
            
        Returns:
            Model instance or None
        """
        result = await self.session.execute(
            select(model_class).where(model_class.id == id)
        )
        return result.scalar_one_or_none()
    
    async def get_all(
        self,
        model_class: type[ModelType],
        limit: int = 100,
        offset: int = 0,
    ) -> list[ModelType]:
        """Get all records with pagination.
        
        Args:
            model_class: Model class
            limit: Maximum number of records
            offset: Offset for pagination
            
        Returns:
            List of model instances
        """
        result = await self.session.execute(
            select(model_class).limit(limit).offset(offset)
        )
        return list(result.scalars().all())
    
    async def update(
        self,
        model_class: type[ModelType],
        id: int,
        **kwargs: Any,
    ) -> ModelType | None:
        """Update a record.
        
        Args:
            model_class: Model class
            id: Record ID
            **kwargs: Fields to update
            
        Returns:
            Updated model instance or None
        """
        await self.session.execute(
            update(model_class).where(model_class.id == id).values(**kwargs)
        )
        await self.session.flush()
        return await self.get_by_id(model_class, id)
    
    async def delete(self, model_class: type[ModelType], id: int) -> bool:
        """Delete a record.
        
        Args:
            model_class: Model class
            id: Record ID
            
        Returns:
            True if deleted
        """
        result = await self.session.execute(
            delete(model_class).where(model_class.id == id)
        )
        await self.session.flush()
        return result.rowcount > 0


class UserRepository(BaseRepository):
    """Repository for User model."""
    
    async def get_by_username(self, username: str) -> User | None:
        """Get user by username."""
        result = await self.session.execute(
            select(User).where(User.username == username)
        )
        return result.scalar_one_or_none()
    
    async def get_by_email(self, email: str) -> User | None:
        """Get user by email."""
        result = await self.session.execute(
            select(User).where(User.email == email)
        )
        return result.scalar_one_or_none()
    
    async def get_active_users(self, limit: int = 100) -> list[User]:
        """Get all active users."""
        result = await self.session.execute(
            select(User).where(User.is_active == True).limit(limit)
        )
        return list(result.scalars().all())
    
    async def update_last_login(self, user_id: int) -> None:
        """Update user's last login time."""
        await self.session.execute(
            update(User)
            .where(User.id == user_id)
            .values(last_login=datetime.utcnow())
        )
    
    async def create_with_settings(
        self,
        username: str,
        email: str,
        hashed_password: str,
        salt: str,
    ) -> User:
        """Create user with default settings."""
        user = User(
            username=username,
            email=email,
            hashed_password=hashed_password,
            salt=salt,
        )
        user.settings = UserSettings(user=user)
        return await self.create(user)


class ConversationRepository(BaseRepository):
    """Repository for Conversation model."""
    
    async def get_by_id(self, conversation_id: int) -> Conversation | None:
        """Get conversation by ID.
        
        Args:
            conversation_id: Conversation ID
            
        Returns:
            Conversation instance or None
        """
        result = await self.session.execute(
            select(Conversation).where(Conversation.id == conversation_id)
        )
        return result.scalar_one_or_none()
    
    async def get_user_conversations(
        self,
        user_id: int,
        include_archived: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Conversation]:
        """Get user's conversations."""
        query = select(Conversation).where(Conversation.user_id == user_id)
        
        if not include_archived:
            query = query.where(Conversation.is_archived == False)
        
        query = query.order_by(Conversation.updated_at.desc()).limit(limit).offset(offset)
        
        result = await self.session.execute(query)
        return list(result.scalars().all())
    
    async def get_by_id_with_messages(
        self,
        conversation_id: int,
        user_id: int,
    ) -> Conversation | None:
        """Get conversation with all messages."""
        result = await self.session.execute(
            select(Conversation)
            .where(
                and_(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                )
            )
            .options()
        )
        return result.scalar_one_or_none()
    
    async def search_conversations(
        self,
        user_id: int,
        query: str,
        limit: int = 20,
    ) -> list[Conversation]:
        """Search conversations by title or content."""
        search_pattern = f"%{query}%"
        result = await self.session.execute(
            select(Conversation)
            .where(
                and_(
                    Conversation.user_id == user_id,
                    or_(
                        Conversation.title.ilike(search_pattern),
                    ),
                )
            )
            .limit(limit)
        )
        return list(result.scalars().all())
    
    async def archive_conversation(self, conversation_id: int, user_id: int) -> bool:
        """Archive a conversation."""
        result = await self.session.execute(
            update(Conversation)
            .where(
                and_(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                )
            )
            .values(is_archived=True, updated_at=datetime.utcnow())
        )
        await self.session.flush()
        return result.rowcount > 0
    
    async def update_title(self, conversation_id: int, title: str) -> None:
        """Update conversation title."""
        await self.session.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(title=title, updated_at=datetime.utcnow())
        )
    
    async def get_conversation_count(self, user_id: int) -> int:
        """Get total conversation count for user."""
        result = await self.session.execute(
            select(func.count(Conversation.id))
            .where(
                and_(
                    Conversation.user_id == user_id,
                    Conversation.is_archived == False,
                )
            )
        )
        return result.scalar() or 0


class MessageRepository(BaseRepository):
    """Repository for Message model."""
    
    async def get_conversation_messages(
        self,
        conversation_id: int,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Message]:
        """Get messages for a conversation."""
        result = await self.session.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at)
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())
    
    async def get_recent_messages(
        self,
        conversation_id: int,
        limit: int = 10,
    ) -> list[Message]:
        """Get recent messages for a conversation."""
        result = await self.session.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc())
            .limit(limit)
        )
        return list(reversed(result.scalars().all()))
    
    async def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        **kwargs: Any,
    ) -> Message:
        """Add a new message to conversation."""
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            **kwargs,
        )
        return await self.create(message)
    
    async def delete_conversation_messages(self, conversation_id: int) -> int:
        """Delete all messages in a conversation."""
        result = await self.session.execute(
            delete(Message).where(Message.conversation_id == conversation_id)
        )
        await self.session.flush()
        return result.rowcount
    
    async def get_message_count(self, conversation_id: int) -> int:
        """Get message count for a conversation."""
        result = await self.session.execute(
            select(func.count(Message.id))
            .where(Message.conversation_id == conversation_id)
        )
        return result.scalar() or 0


class MemoryRepository(BaseRepository):
    """Repository for Memory model."""
    
    async def get_user_memories(
        self,
        user_id: int,
        memory_type: str | None = None,
        limit: int = 100,
    ) -> list[Memory]:
        """Get user's memories."""
        query = select(Memory).where(Memory.user_id == user_id)
        
        if memory_type:
            query = query.where(Memory.memory_type == memory_type)
        
        query = query.order_by(Memory.importance.desc(), Memory.created_at.desc()).limit(limit)
        
        result = await self.session.execute(query)
        return list(result.scalars().all())
    
    async def search_memories(
        self,
        user_id: int,
        query: str,
        limit: int = 10,
    ) -> list[Memory]:
        """Search memories by content."""
        search_pattern = f"%{query}%"
        result = await self.session.execute(
            select(Memory)
            .where(
                and_(
                    Memory.user_id == user_id,
                    Memory.content.ilike(search_pattern),
                )
            )
            .limit(limit)
        )
        return list(result.scalars().all())
    
    async def increment_access(self, memory_id: int) -> None:
        """Increment memory access count."""
        await self.session.execute(
            update(Memory)
            .where(Memory.id == memory_id)
            .values(
                access_count=Memory.access_count + 1,
                last_accessed=datetime.utcnow(),
            )
        )
    
    async def create_memory(
        self,
        user_id: int,
        memory_type: str,
        content: str,
        **kwargs: Any,
    ) -> Memory:
        """Create a new memory."""
        memory = Memory(
            user_id=user_id,
            memory_type=memory_type,
            content=content,
            **kwargs,
        )
        return await self.create(memory)


class DocumentRepository(BaseRepository):
    """Repository for Document model."""
    
    async def get_user_documents(
        self,
        user_id: int,
        file_type: str | None = None,
        indexed_only: bool = False,
        limit: int = 100,
    ) -> list[Document]:
        """Get user's documents."""
        query = select(Document).where(Document.user_id == user_id)
        
        if file_type:
            query = query.where(Document.file_type == file_type)
        
        if indexed_only:
            query = query.where(Document.is_indexed == True)
        
        query = query.order_by(Document.created_at.desc()).limit(limit)
        
        result = await self.session.execute(query)
        return list(result.scalars().all())
    
    async def get_by_hash(self, content_hash: str) -> Document | None:
        """Get document by content hash."""
        result = await self.session.execute(
            select(Document).where(Document.content_hash == content_hash)
        )
        return result.scalar_one_or_none()
    
    async def update_processing_status(
        self,
        document_id: int,
        is_processing: bool,
        error: str | None = None,
    ) -> None:
        """Update document processing status."""
        await self.session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(
                is_processing=is_processing,
                processing_error=error,
            )
        )
    
    async def mark_indexed(self, document_id: int) -> None:
        """Mark document as indexed."""
        await self.session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(is_indexed=True, is_processing=False)
        )


class EmbeddingRepository(BaseRepository):
    """Repository for Embedding model."""
    
    async def get_document_embeddings(
        self,
        document_id: int,
    ) -> list[Embedding]:
        """Get all embeddings for a document."""
        result = await self.session.execute(
            select(Embedding)
            .where(Embedding.document_id == document_id)
            .order_by(Embedding.chunk_index)
        )
        return list(result.scalars().all())
    
    async def delete_document_embeddings(self, document_id: int) -> int:
        """Delete all embeddings for a document."""
        result = await self.session.execute(
            delete(Embedding).where(Embedding.document_id == document_id)
        )
        await self.session.flush()
        return result.rowcount
    
    async def create_many(self, embeddings: list[Embedding]) -> list[Embedding]:
        """Create multiple embeddings."""
        self.session.add_all(embeddings)
        await self.session.flush()
        return embeddings


class SearchCacheRepository(BaseRepository):
    """Repository for SearchCache model."""
    
    async def get_by_query_hash(self, query_hash: str) -> SearchCache | None:
        """Get cached search result by query hash."""
        result = await self.session.execute(
            select(SearchCache).where(SearchCache.query_hash == query_hash)
        )
        return result.scalar_one_or_none()
    
    async def get_or_create(
        self,
        query_hash: str,
        query: str,
        results: list[dict[str, Any]],
        provider: str = "google",
        ttl: int = 3600,
    ) -> tuple[SearchCache, bool]:
        """Get existing cache or create new one.
        
        Returns:
            Tuple of (cache_entry, is_cached)
        """
        existing = await self.get_by_query_hash(query_hash)
        if existing and existing.expires_at > datetime.utcnow():
            existing.hit_count += 1
            existing.last_accessed = datetime.utcnow()
            await self.session.flush()
            return existing, True
        
        cache = SearchCache(
            query_hash=query_hash,
            query=query,
            results=results,
            provider=provider,
            expires_at=datetime.utcnow().replace(microsecond=0) + __import__("datetime").timedelta(seconds=ttl),
        )
        return await self.create(cache), False
    
    async def cleanup_expired(self) -> int:
        """Remove expired cache entries."""
        result = await self.session.execute(
            delete(SearchCache).where(SearchCache.expires_at < datetime.utcnow())
        )
        await self.session.flush()
        return result.rowcount


class APIKeyRepository(BaseRepository):
    """Repository for APIKey model."""
    
    async def get_by_key_hash(self, key_hash: str) -> APIKey | None:
        """Get API key by hash."""
        result = await self.session.execute(
            select(APIKey).where(APIKey.key_hash == key_hash)
        )
        return result.scalar_one_or_none()
    
    async def get_user_keys(self, user_id: int) -> list[APIKey]:
        """Get all API keys for a user."""
        result = await self.session.execute(
            select(APIKey)
            .where(APIKey.user_id == user_id)
            .order_by(APIKey.created_at.desc())
        )
        return list(result.scalars().all())
    
    async def deactivate(self, key_id: int) -> None:
        """Deactivate an API key."""
        await self.session.execute(
            update(APIKey)
            .where(APIKey.id == key_id)
            .values(is_active=False)
        )
    
    async def update_last_used(self, key_id: int) -> None:
        """Update API key last used timestamp."""
        await self.session.execute(
            update(APIKey)
            .where(APIKey.id == key_id)
            .values(last_used=datetime.utcnow())
        )
