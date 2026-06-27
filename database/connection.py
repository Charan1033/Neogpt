"""Database connection and session management for NeoGPT.

Provides async SQLite connection with PostgreSQL-ready design.
"""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator

from sqlalchemy import create_engine, event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import NullPool

from config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Base class for all database models."""
    pass


class Database:
    """Database connection manager.
    
    Supports async SQLite with PostgreSQL-ready design for future migration.
    """
    
    def __init__(self, database_url: str | None = None):
        """Initialize database connection.
        
        Args:
            database_url: Database connection URL
        """
        settings = get_settings()
        
        if database_url is None:
            db_path = Path(settings.database.path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            database_url = f"sqlite+aiosqlite:///{db_path}"
        
        self.database_url = database_url
        self._async_engine: AsyncEngine | None = None
        self._sync_engine: Any = None
        self._async_session_factory: async_sessionmaker[AsyncSession] | None = None
        self._sync_session_factory: sessionmaker[Session] | None = None
        self._initialized = False
    
    async def initialize(self) -> None:
        """Initialize database engine and create tables."""
        if self._initialized:
            return
        
        logger.info("Initializing database connection")
        
        self._async_engine = create_async_engine(
            self.database_url,
            echo=get_settings().database.echo,
            pool_size=get_settings().database.pool_size,
            max_overflow=get_settings().database.max_overflow,
            pool_pre_ping=True,
        )
        
        async with self._async_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        
        self._async_session_factory = async_sessionmaker(
            bind=self._async_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
        
        self._initialized = True
        logger.info("Database initialized successfully")
    
    async def close(self) -> None:
        """Close database connections."""
        if self._async_engine:
            await self._async_engine.dispose()
            self._async_engine = None
            self._initialized = False
            logger.info("Database connection closed")
    
    @asynccontextmanager
    async def session(self) -> AsyncGenerator[AsyncSession, None]:
        """Get async database session.
        
        Yields:
            AsyncSession instance
        """
        if not self._initialized:
            await self.initialize()
        
        if self._async_session_factory is None:
            raise RuntimeError("Database not initialized")
        
        async with self._async_session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
    
    @asynccontextmanager
    async def session_scope(self) -> AsyncGenerator[AsyncSession, None]:
        """Get async database session with explicit transaction.
        
        Yields:
            AsyncSession instance with transaction
        """
        if not self._initialized:
            await self.initialize()
        
        if self._async_session_factory is None:
            raise RuntimeError("Database not initialized")
        
        async with self._async_session_factory() as session:
            async with session.begin():
                yield session
    
    def get_sync_session(self) -> Session:
        """Get synchronous database session.
        
        Returns:
            Sync Session instance
        """
        if self._sync_engine is None:
            sync_url = self.database_url.replace("+aiosqlite", "")
            self._sync_engine = create_engine(
                sync_url,
                echo=get_settings().database.echo,
                poolclass=NullPool,
            )
        
        if self._sync_session_factory is None:
            self._sync_session_factory = sessionmaker(
                bind=self._sync_engine,
                expire_on_commit=False,
            )
        
        return self._sync_session_factory()
    
    async def execute_raw(self, query: str) -> list[dict[str, Any]]:
        """Execute raw SQL query.
        
        Args:
            query: SQL query string
            
        Returns:
            List of result rows as dictionaries
        """
        async with self.session() as session:
            result = await session.execute(query)
            columns = result.keys()
            return [dict(zip(columns, row)) for row in result.fetchall()]
    
    async def health_check(self) -> bool:
        """Check database connectivity.
        
        Returns:
            True if database is healthy
        """
        try:
            async with self.session() as session:
                await session.execute(text("SELECT 1"))
            return True
        except Exception as e:
            logger.error(f"Database health check failed: {e}")
            return False


_global_database: Database | None = None


async def get_database() -> Database:
    """Get global database instance.
    
    Returns:
        Database instance
    """
    global _global_database
    
    if _global_database is None:
        _global_database = Database()
        await _global_database.initialize()
    
    return _global_database


async def close_database() -> None:
    """Close global database connection."""
    global _global_database
    
    if _global_database is not None:
        await _global_database.close()
        _global_database = None


@asynccontextmanager
async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Get database session as async context manager.
    
    Yields:
        AsyncSession instance
    """
    db = await get_database()
    async with db.session() as session:
        yield session


class DatabaseMigrations:
    """Database migration utilities."""
    
    def __init__(self, database: Database):
        """Initialize migrations.
        
        Args:
            database: Database instance
        """
        self.database = database
    
    async def create_tables(self) -> None:
        """Create all tables."""
        async with self.database.session() as session:
            await session.run_sync(Base.metadata.create_all)
    
    async def drop_tables(self) -> None:
        """Drop all tables."""
        async with self.database.session() as session:
            await session.run_sync(Base.metadata.drop_all)
    
    async def get_table_names(self) -> list[str]:
        """Get list of all table names.
        
        Returns:
            List of table names
        """
        async with self.database.session() as session:
            result = await session.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
            return [row[0] for row in result.fetchall()]
    
    async def get_table_info(self, table_name: str) -> list[dict[str, Any]]:
        """Get table schema information.
        
        Args:
            table_name: Name of the table
            
        Returns:
            List of column information dictionaries
        """
        async with self.database.session() as session:
            result = await session.execute(f"PRAGMA table_info({table_name})")
            columns = ["cid", "name", "type", "notnull", "dflt_value", "pk"]
            return [dict(zip(columns, row)) for row in result.fetchall()]
