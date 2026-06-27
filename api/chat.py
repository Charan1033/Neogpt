"""Chat API router for NeoGPT.

Provides streaming chat endpoints with automatic search and RAG.
"""

import asyncio
import json
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse

from config import get_settings
from database import get_database
from database.repositories import (
    ConversationRepository,
    MessageRepository,
)
from memory import get_memory_manager
from search import get_search_engine
from search.engine import search
from scraper.scraper import scrape_urls
from rag import get_rag_pipeline
from api.schemas import ChatRequest, MessageResponse
from utils.logger import get_logger
from utils.security import check_prompt_injection

logger = get_logger(__name__)

router = APIRouter()


async def generate_response(
    request: ChatRequest,
    conversation_id: int,
    session,
) -> AsyncIterator[str]:
    """Generate a streaming response.
    
    Args:
        request: Chat request
        conversation_id: Conversation ID
        session: Database session
        
    Yields:
        Response chunks
    """
    settings = get_settings()
    
    if check_prompt_injection(request.message):
        yield json.dumps({"error": "Potential prompt injection detected"})
        return
    
    msg_repo = MessageRepository(session)
    assistant_content = ""
    
    try:
        yield json.dumps({"type": "status", "content": "Processing..."})
        
        search_results = None
        if request.search_enabled:
            yield json.dumps({"type": "status", "content": "Searching..."})
            try:
                search_results = await search(request.message, num_results=5)
            except Exception as e:
                logger.warning(f"Search failed: {e}")
        
        context_parts = []
        sources = []
        
        if search_results:
            yield json.dumps({"type": "status", "content": "Fetching sources..."})
            urls = [r.url for r in search_results[:3]]
            
            try:
                scraped_pages = await scrape_urls(urls)
                for i, page in enumerate(scraped_pages):
                    if page.success:
                        context_parts.append(f"[Source {i+1}] {page.title}\n{page.content[:1000]}")
                        sources.append({
                            "title": page.title,
                            "url": page.url,
                            "snippet": page.content[:200],
                        })
            except Exception as e:
                logger.warning(f"Scraping failed: {e}")
        
        rag_context = ""
        try:
            rag_pipeline = await get_rag_pipeline()
            rag_result = await rag_pipeline.retrieve(
                query=request.message,
                documents=[p.content for p in scraped_pages] if search_results else None,
                use_rerank=True,
            )
            rag_context = rag_result.context
        except Exception as e:
            logger.warning(f"RAG retrieval failed: {e}")
        
        memory_manager = await get_memory_manager(user_id=1)
        conversation_context = await memory_manager.get_relevant_context(
            query=request.message,
            max_items=5,
        )
        
        yield json.dumps({"type": "status", "content": "Generating response..."})
        
        system_prompt = f"""You are a helpful AI assistant. Answer the user's question based on the provided context.

Context:
{context_parts[:3] if context_parts else 'No external context available.'}

Recent conversation:
{conversation_context}

{"Relevant documents:" + rag_context if rag_context else ""}

Remember to:
- Be helpful and accurate
- Use the provided context when relevant
- Cite sources when using external information
- Be concise but thorough
"""
        
        full_response = f"Based on my search and analysis:\n\n"

        # Add sources at the end
        if sources:
            full_response += "**Sources:**\n"
            for i, source in enumerate(sources[:3], 1):
                full_response += f"{i}. {source['title']}\n"
            full_response += "\n---\n\n"

        # Generate answer from context
        if context_parts:
            full_response += f"Here's what I found about '{request.message}':\n\n"
            for part in context_parts[:2]:
                if "]\n" in part:
                    content = part.split("]\n", 1)[1]
                    full_response += content[:800] + "...\n\n"
        else:
            full_response += f"Here's what I found about '{request.message}':\n\n"
            full_response += "I found relevant information but couldn't retrieve detailed content. "
            full_response += "Please visit the sources above for more details."
        
        # Stream content in chunks and accumulate for saving
        for i in range(0, len(full_response), 20):
            chunk = full_response[i:i+20]
            assistant_content += chunk
            yield json.dumps({"type": "content", "content": chunk})
            await asyncio.sleep(0.02)
        
        yield json.dumps({
            "type": "sources",
            "sources": sources,
        })
        
        # Save assistant message to database
        await msg_repo.add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=assistant_content,
        )
        await session.commit()
        
        yield json.dumps({
            "type": "done",
            "message_id": 0,
            "conversation_id": conversation_id,
        })
        
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        await session.rollback()
        yield json.dumps({"error": str(e)})


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream a chat response.
    
    Args:
        request: Chat request with stream=True
        
    Returns:
        Streaming response
    """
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
        
        user_message = await msg_repo.add_message(
            conversation_id=conversation_id,
            role="user",
            content=request.message,
        )
        
        await session.commit()
        
        return StreamingResponse(
            generate_response(request, conversation_id, session),
            media_type="application/json",
        )


@router.post("/chat/analyze-intent")
async def analyze_intent(message: str):
    """Analyze message intent to determine if search is needed.
    
    Args:
        message: User message
        
    Returns:
        Analysis result
    """
    needs_search = any(
        keyword in message.lower()
        for keyword in ["what is", "who is", "when", "where", "how to",
                        "latest", "recent", "current", "today", "news",
                        "search for", "look up", "find"]
    )
    
    needs_rag = any(
        keyword in message.lower()
        for keyword in ["document", "file", "uploaded", "previous",
                        "remember", "discussed", "mentioned"]
    )
    
    return {
        "needs_search": needs_search,
        "needs_rag": needs_rag,
        "intent": "search_and_answer" if needs_search else "direct_answer",
    }
