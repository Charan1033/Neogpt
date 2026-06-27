"""API module for NeoGPT.

Provides FastAPI routers and API routes.
"""

from api.routes import router as api_router
from api.chat import router as chat_router

__all__ = [
    "api_router",
    "chat_router",
]
