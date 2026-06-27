"""Search module for NeoGPT.

Provides web search with multiple providers including Google, DuckDuckGo, and Bing.
"""

from search.engine import SearchEngine, get_search_engine
from search.providers import (
    GoogleSearchProvider,
    DuckDuckGoSearchProvider,
    BingSearchProvider,
    SearchResult,
)

__all__ = [
    "SearchEngine",
    "get_search_engine",
    "GoogleSearchProvider",
    "DuckDuckGoSearchProvider",
    "BingSearchProvider",
    "SearchResult",
]
