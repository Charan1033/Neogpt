"""API routes for NeoGPT.

Provides REST API endpoints for chat, search, memory, and more.
"""

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Query, BackgroundTasks
from fastapi.responses import StreamingResponse

from config import get_settings
from database import get_database
from database.repositories import (
    ConversationRepository,
    MessageRepository,
    UserRepository,
    DocumentRepository,
)
from memory import get_memory_manager
from search import SearchEngine, get_search_engine
from search.engine import search
from scraper.scraper import scrape_url, scrape_urls
from rag import get_rag_pipeline
from api.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationCreate,
    ConversationUpdate,
    ConversationResponse,
    MessageResponse,
    SearchRequest,
    SearchResponse,
    UploadResponse,
    SettingsUpdate,
    SettingsResponse,
    HealthResponse,
    ErrorResponse,
)
from utils.logger import get_logger, setup_logger
from utils.security import SecurityHeaders

logger = get_logger(__name__)

router = APIRouter()

setup_logger()


class ConnectionManager:
    """Manages WebSocket connections for real-time chat."""
    
    def __init__(self):
        self.active_connections: dict[int, list[WebSocket]] = {}
    
    async def connect(self, websocket: WebSocket, conversation_id: int):
        await websocket.accept()
        if conversation_id not in self.active_connections:
            self.active_connections[conversation_id] = []
        self.active_connections[conversation_id].append(websocket)
    
    def disconnect(self, websocket: WebSocket, conversation_id: int):
        if conversation_id in self.active_connections:
            if websocket in self.active_connections[conversation_id]:
                self.active_connections[conversation_id].remove(websocket)
    
    async def send_message(self, message: str, conversation_id: int):
        if conversation_id in self.active_connections:
            for connection in self.active_connections[conversation_id]:
                await connection.send_text(message)


manager = ConnectionManager()


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Check system health."""
    db = await get_database()
    db_healthy = await db.health_check()
    
    return HealthResponse(
        status="healthy" if db_healthy else "degraded",
        version=get_settings().app.version,
        database="healthy" if db_healthy else "unhealthy",
        embeddings="ready",
        model="ready",
    )


@router.get("/conversations", response_model=list[ConversationResponse], tags=["Conversations"])
async def list_conversations(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    include_archived: bool = False,
):
    """List user's conversations."""
    db = await get_database()
    
    async with db.session() as session:
        repo = ConversationRepository(session)
        conversations = await repo.get_user_conversations(
            user_id=1,
            include_archived=include_archived,
            limit=limit,
            offset=offset,
        )
        
        return [
            ConversationResponse(
                id=c.id,
                user_id=c.user_id,
                title=c.title,
                persona=c.persona,
                model=c.model,
                is_archived=c.is_archived,
                is_pinned=c.is_pinned,
                created_at=c.created_at,
                updated_at=c.updated_at,
                last_message_at=c.last_message_at,
            )
            for c in conversations
        ]


@router.post("/conversations", response_model=ConversationResponse, tags=["Conversations"])
async def create_conversation(data: ConversationCreate):
    """Create a new conversation."""
    db = await get_database()
    
    async with db.session() as session:
        from database.models import Conversation
        
        conversation = Conversation(
            user_id=1,
            title=data.title or "New Chat",
            persona=data.persona,
            model=data.model,
        )
        
        session.add(conversation)
        await session.flush()
        await session.refresh(conversation)
        
        return ConversationResponse(
            id=conversation.id,
            user_id=conversation.user_id,
            title=conversation.title,
            persona=conversation.persona,
            model=conversation.model,
            is_archived=conversation.is_archived,
            is_pinned=conversation.is_pinned,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            last_message_at=conversation.last_message_at,
        )


@router.get("/conversations/{conversation_id}", response_model=ConversationResponse, tags=["Conversations"])
async def get_conversation(conversation_id: int):
    """Get a specific conversation."""
    db = await get_database()
    
    async with db.session() as session:
        repo = ConversationRepository(session)
        conversation = await repo.get_by_id(conversation_id)
        
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
        
        return ConversationResponse(
            id=conversation.id,
            user_id=conversation.user_id,
            title=conversation.title,
            persona=conversation.persona,
            model=conversation.model,
            is_archived=conversation.is_archived,
            is_pinned=conversation.is_pinned,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            last_message_at=conversation.last_message_at,
        )


@router.patch("/conversations/{conversation_id}", response_model=ConversationResponse, tags=["Conversations"])
async def update_conversation(conversation_id: int, data: ConversationUpdate):
    """Update a conversation."""
    db = await get_database()
    
    async with db.session() as session:
        repo = ConversationRepository(session)
        
        updates = {}
        if data.title is not None:
            updates["title"] = data.title
        if data.is_archived is not None:
            updates["is_archived"] = data.is_archived
        if data.is_pinned is not None:
            updates["is_pinned"] = data.is_pinned
        if data.persona is not None:
            updates["persona"] = data.persona
        
        conversation = await repo.update(conversation_id, **updates)
        
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
        
        return ConversationResponse(
            id=conversation.id,
            user_id=conversation.user_id,
            title=conversation.title,
            persona=conversation.persona,
            model=conversation.model,
            is_archived=conversation.is_archived,
            is_pinned=conversation.is_pinned,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            last_message_at=conversation.last_message_at,
        )


@router.delete("/conversations/{conversation_id}", tags=["Conversations"])
async def delete_conversation(conversation_id: int):
    """Delete a conversation."""
    db = await get_database()
    
    async with db.session() as session:
        repo = ConversationRepository(session)
        deleted = await repo.delete(conversation_id)
        
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found")
        
        return {"status": "deleted"}


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageResponse], tags=["Messages"])
async def get_messages(
    conversation_id: int,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Get messages for a conversation."""
    db = await get_database()
    
    async with db.session() as session:
        repo = MessageRepository(session)
        messages = await repo.get_conversation_messages(
            conversation_id=conversation_id,
            limit=limit,
            offset=offset,
        )
        
        return [
            MessageResponse(
                id=m.id,
                conversation_id=m.conversation_id,
                role=m.role,
                content=m.content,
                token_count=m.token_count,
                sources=m.sources,
                metadata=m.extra_data,
                created_at=m.created_at,
            )
            for m in messages
        ]


@router.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """Send a chat message and get a response."""
    db = await get_database()
    
    async with db.session() as session:
        conv_repo = ConversationRepository(session)
        msg_repo = MessageRepository(session)
        
        conversation_id = request.conversation_id
        if conversation_id is None:
            from database.models import Conversation
            conversation = Conversation(
                user_id=1,
                title=request.message[:50] + "..." if len(request.message) > 50 else request.message,
                persona=request.persona,
                model=request.model,
            )
            session.add(conversation)
            await session.flush()
            await session.refresh(conversation)
            conversation_id = conversation.id
        else:
            conversation = await conv_repo.get_by_id(conversation_id)
            if not conversation:
                raise HTTPException(status_code=404, detail="Conversation not found")
        
        await msg_repo.add_message(
            conversation_id=conversation_id,
            role="user",
            content=request.message,
        )
        
        conversation_messages = await msg_repo.get_recent_messages(conversation_id, limit=10)
        
        context_parts = []
        for msg in conversation_messages:
            context_parts.append(f"{msg.role}: {msg.content}")
        
        context = "\n".join(context_parts)
        
        response_content = f"This is a response to: {request.message}\n\nContext: {context[:500]}"
        
        if request.search_enabled:
            try:
                search_results = await search(request.message, num_results=3)
                if search_results:
                    response_content = f"[Search results found {len(search_results)} results]\n\n{response_content}"
            except Exception as e:
                logger.warning(f"Search failed: {e}")
        
        assistant_message = await msg_repo.add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=response_content,
        )
        
        await session.commit()
        
        return ChatResponse(
            message=MessageResponse(
                id=assistant_message.id,
                conversation_id=assistant_message.conversation_id,
                role=assistant_message.role,
                content=assistant_message.content,
                token_count=assistant_message.token_count,
                metadata=assistant_message.extra_data,
                created_at=assistant_message.created_at,
            ),
            search_used=request.search_enabled,
        )


@router.websocket("/ws/chat/{conversation_id}")
async def websocket_chat(websocket: WebSocket, conversation_id: int):
    """WebSocket endpoint for real-time chat."""
    await manager.connect(websocket, conversation_id)
    
    try:
        while True:
            data = await websocket.receive_text()
            request_data = json.loads(data)
            
            message = request_data.get("message", "")
            
            await manager.send_message(
                json.dumps({"type": "typing", "content": ""}),
                conversation_id,
            )
            
            response = f"Response to: {message}"
            
            await manager.send_message(
                json.dumps({"type": "message", "content": response}),
                conversation_id,
            )
            
    except WebSocketDisconnect:
        manager.disconnect(websocket, conversation_id)


@router.post("/search", response_model=SearchResponse, tags=["Search"])
async def search_endpoint(request: SearchRequest):
    """Search the web."""
    try:
        results = await search(
            query=request.query,
            num_results=request.num_results,
            language=request.language,
        )
        
        return SearchResponse(
            query=request.query,
            results=[r.to_dict() for r in results],
            provider="google",
            cached=False,
        )
    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload", response_model=UploadResponse, tags=["Upload"])
async def upload_file(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
):
    """Upload a file for processing."""
    import os
    import tempfile
    import hashlib
    
    content = await file.read()
    
    file_hash = hashlib.sha256(content).hexdigest()
    file_size = len(content)
    
    file_type = file.filename.split(".")[-1].lower() if file.filename else "unknown"
    
    db = await get_database()
    
    upload_dir = Path("./data/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = upload_dir / f"{file_hash}_{file.filename}"
    with open(file_path, "wb") as f:
        f.write(content)
    
    async with db.session() as session:
        from database.models import Document
        
        document = Document(
            user_id=1,
            filename=file.filename,
            file_path=str(file_path),
            file_type=file_type,
            file_size=file_size,
            content_hash=file_hash,
            is_processing=True,
        )
        
        session.add(document)
        await session.flush()
        await session.refresh(document)
        
        return UploadResponse(
            document_id=document.id,
            filename=document.filename,
            file_type=document.file_type,
            file_size=document.file_size,
            processing_status="processing" if document.is_processing else "complete",
        )


@router.get("/settings", response_model=SettingsResponse, tags=["Settings"])
async def get_settings_endpoint():
    """Get user settings."""
    return SettingsResponse(
        theme="dark",
        language="en",
        default_persona="assistant",
        default_model="gpt2",
        temperature=0.7,
        max_tokens=2048,
        streaming_enabled=True,
        markdown_enabled=True,
        code_highlighting=True,
        notifications_enabled=True,
        voice_input_enabled=False,
        voice_output_enabled=False,
        search_enabled=True,
        rag_enabled=True,
    )


@router.patch("/settings", response_model=SettingsResponse, tags=["Settings"])
async def update_settings(data: SettingsUpdate):
    """Update user settings."""
    return SettingsResponse(
        theme=data.theme or "dark",
        language=data.language or "en",
        default_persona=data.default_persona or "assistant",
        default_model=data.default_model or "gpt2",
        temperature=data.temperature or 0.7,
        max_tokens=data.max_tokens or 2048,
        streaming_enabled=data.streaming_enabled if data.streaming_enabled is not None else True,
        markdown_enabled=data.markdown_enabled if data.markdown_enabled is not None else True,
        code_highlighting=data.code_highlighting if data.code_highlighting is not None else True,
        notifications_enabled=data.notifications_enabled if data.notifications_enabled is not None else True,
        voice_input_enabled=data.voice_input_enabled if data.voice_input_enabled is not None else False,
        voice_output_enabled=data.voice_output_enabled if data.voice_output_enabled is not None else False,
        search_enabled=data.search_enabled if data.search_enabled is not None else True,
        rag_enabled=data.rag_enabled if data.rag_enabled is not None else True,
    )


@router.get("/models", tags=["Models"])
async def list_models():
    """List available models."""
    return [
        {"id": "gpt2", "name": "GPT-2", "description": "Small language model"},
        {"id": "gpt2-medium", "name": "GPT-2 Medium", "description": "Medium language model"},
        {"id": "gpt2-large", "name": "GPT-2 Large", "description": "Large language model"},
    ]


@router.get("/personas", tags=["Personas"])
async def list_personas():
    """List available personas."""
    settings = get_settings()
    return [
        {
            "id": p.id,
            "name": p.name,
            "description": p.description,
        }
        for p in settings.personas.available
    ]
