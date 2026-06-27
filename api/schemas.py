"""API schemas for NeoGPT."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class MessageCreate(BaseModel):
    """Schema for creating a message."""
    content: str
    role: str = "user"
    extra_data: dict[str, Any] | None = None


class MessageResponse(BaseModel):
    """Schema for message response."""
    id: int
    conversation_id: int
    role: str
    content: str
    token_count: int | None = None
    sources: list[dict[str, Any]] | None = None
    extra_data: dict[str, Any] = {}
    created_at: datetime


class ConversationCreate(BaseModel):
    """Schema for creating a conversation."""
    title: str | None = None
    persona: str = "assistant"
    model: str = "gpt2"


class ConversationUpdate(BaseModel):
    """Schema for updating a conversation."""
    title: str | None = None
    is_archived: bool | None = None
    is_pinned: bool | None = None
    persona: str | None = None


class ConversationResponse(BaseModel):
    """Schema for conversation response."""
    id: int
    user_id: int
    title: str
    persona: str
    model: str
    is_archived: bool
    is_pinned: bool
    created_at: datetime
    updated_at: datetime
    last_message_at: datetime | None = None
    message_count: int = 0


class ChatRequest(BaseModel):
    """Schema for chat request."""
    message: str
    conversation_id: int | None = None
    persona: str = "assistant"
    model: str = "gpt2"
    temperature: float = 0.7
    max_tokens: int = 2048
    stream: bool = True
    search_enabled: bool = True
    use_memory: bool = True


class ChatResponse(BaseModel):
    """Schema for chat response."""
    message: MessageResponse
    sources: list[dict[str, Any]] | None = None
    search_used: bool = False
    context_used: bool = False


class SearchRequest(BaseModel):
    """Schema for search request."""
    query: str
    num_results: int = 10
    language: str = "en"
    safe_search: bool = True


class SearchResponse(BaseModel):
    """Schema for search response."""
    query: str
    results: list[dict[str, Any]]
    provider: str
    cached: bool = False


class UploadResponse(BaseModel):
    """Schema for file upload response."""
    document_id: int
    filename: str
    file_type: str
    file_size: int
    processing_status: str


class SettingsUpdate(BaseModel):
    """Schema for updating user settings."""
    theme: str | None = None
    language: str | None = None
    default_persona: str | None = None
    default_model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    streaming_enabled: bool | None = None
    markdown_enabled: bool | None = None
    code_highlighting: bool | None = None
    notifications_enabled: bool | None = None
    voice_input_enabled: bool | None = None
    voice_output_enabled: bool | None = None
    search_enabled: bool | None = None
    rag_enabled: bool | None = None


class SettingsResponse(BaseModel):
    """Schema for settings response."""
    theme: str
    language: str
    default_persona: str
    default_model: str
    temperature: float
    max_tokens: int
    streaming_enabled: bool
    markdown_enabled: bool
    code_highlighting: bool
    notifications_enabled: bool
    voice_input_enabled: bool
    voice_output_enabled: bool
    search_enabled: bool
    rag_enabled: bool


class UserCreate(BaseModel):
    """Schema for creating a user."""
    username: str = Field(..., min_length=3, max_length=32)
    email: str = Field(..., pattern=r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
    password: str = Field(..., min_length=8)


class UserLogin(BaseModel):
    """Schema for user login."""
    username: str
    password: str


class TokenResponse(BaseModel):
    """Schema for token response."""
    access_token: str
    refresh_token: str | None = None
    token_type: str = "bearer"


class HealthResponse(BaseModel):
    """Schema for health check response."""
    status: str
    version: str
    database: str
    embeddings: str
    model: str


class ErrorResponse(BaseModel):
    """Schema for error response."""
    error: str
    detail: str | None = None
    code: str | None = None
