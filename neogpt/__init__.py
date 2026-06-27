"""NeoGPT - Google-Powered AI Assistant.

A production-ready AI assistant that combines GPT-style language models
with live web search and RAG capabilities.
"""

__version__ = "1.0.0"
__author__ = "NeoGPT Team"

from config import Settings, get_settings
from database import Database, get_database
from search import SearchEngine, get_search_engine
from rag import RAGPipeline, get_rag_pipeline
from memory import MemoryManager, get_memory_manager
from tokenizer import BPETokenizer, load_tokenizer
from embeddings import EmbeddingGenerator, get_embedding_generator
from models import GPTModel, GPTConfig
from scraper import WebScraper, get_scraper

__all__ = [
    "Settings",
    "get_settings",
    "Database",
    "get_database",
    "SearchEngine",
    "get_search_engine",
    "RAGPipeline",
    "get_rag_pipeline",
    "MemoryManager",
    "get_memory_manager",
    "BPETokenizer",
    "load_tokenizer",
    "EmbeddingGenerator",
    "get_embedding_generator",
    "GPTModel",
    "GPTConfig",
    "WebScraper",
    "get_scraper",
]
