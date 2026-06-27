"""Database module for NeoGPT.

Supports SQLite (current) with PostgreSQL-ready design.
"""

from database.connection import Database, get_database, close_database
from database.models import (
    Base,
    User,
    Conversation,
    Message,
    Memory,
    Embedding,
    Document,
    SearchCache,
    UserSettings,
    APIKey,
)

__all__ = [
    "Database",
    "get_database",
    "close_database",
    "Base",
    "User",
    "Conversation",
    "Message",
    "Memory",
    "Embedding",
    "Document",
    "SearchCache",
    "UserSettings",
    "APIKey",
]
