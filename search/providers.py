"""Search providers for NeoGPT.

Implements search providers for Google, DuckDuckGo, and Bing.
"""

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx
from tenacity import retry as async_retry, stop_after_attempt, wait_exponential

from config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SearchResult:
    """Search result data structure."""
    title: str
    url: str
    snippet: str
    score: float = 1.0
    published_date: datetime | None = None
    source: str = ""
    author: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "score": self.score,
            "published_date": self.published_date.isoformat() if self.published_date else None,
            "source": self.source,
            "author": self.author,
            "metadata": self.metadata,
        }


class SearchProvider(ABC):
    """Abstract base class for search providers."""
    
    @abstractmethod
    async def search(
        self,
        query: str,
        num_results: int = 10,
        language: str = "en",
        safe_search: bool = True,
    ) -> list[SearchResult]:
        """Search for query.
        
        Args:
            query: Search query
            num_results: Number of results
            language: Language code
            safe_search: Enable safe search
            
        Returns:
            List of search results
        """
        pass


class GoogleSearchProvider(SearchProvider):
    """Google Custom Search API provider."""
    
    def __init__(
        self,
        api_key: str | None = None,
        cse_id: str | None = None,
    ):
        """Initialize Google search provider.
        
        Args:
            api_key: Google API key
            cse_id: Custom Search Engine ID
        """
        settings = get_settings()
        self.api_key = api_key or settings.search.api_key
        self.cse_id = cse_id or settings.search.cse_id
        self.base_url = "https://www.googleapis.com/customsearch/v1"
        self._client: httpx.AsyncClient | None = None
    
    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=30.0)
        return self._client
    
    @async_retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    async def search(
        self,
        query: str,
        num_results: int = 10,
        language: str = "en",
        safe_search: bool = True,
    ) -> list[SearchResult]:
        """Search using Google Custom Search API."""
        if not self.api_key or not self.cse_id:
            logger.warning("Google API key or CSE ID not configured")
            return await self._fallback_search(query, num_results)
        
        client = await self._get_client()
        
        params = {
            "key": self.api_key,
            "cx": self.cse_id,
            "q": query,
            "num": min(num_results, 10),
            "hl": language,
            "safe": "active" if safe_search else "off",
        }
        
        try:
            response = await client.get(self.base_url, params=params)
            response.raise_for_status()
            data = response.json()
            
            results = []
            for item in data.get("items", []):
                result = SearchResult(
                    title=item.get("title", ""),
                    url=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                    source="google",
                    metadata=item,
                )
                
                if "pagemap" in item:
                    pagemap = item["pagemap"]
                    if "article" in pagemap:
                        article = pagemap["article"][0]
                        if "datepublished" in article:
                            try:
                                result.published_date = datetime.fromisoformat(
                                    article["datepublished"].replace("Z", "+00:00")
                                )
                            except (ValueError, KeyError):
                                pass
                
                results.append(result)
            
            return results
            
        except httpx.HTTPError as e:
            logger.error(f"Google search failed: {e}")
            return await self._fallback_search(query, num_results)
    
    async def _fallback_search(
        self,
        query: str,
        num_results: int,
    ) -> list[SearchResult]:
        """Fallback to web scraping search."""
        logger.info(f"Using fallback search for: {query}")
        return []


class DuckDuckGoSearchProvider(SearchProvider):
    """DuckDuckGo Instant Answer API provider."""
    
    def __init__(self):
        """Initialize DuckDuckGo search provider."""
        self.base_url = "https://api.duckduckgo.com/"
        self._client: httpx.AsyncClient | None = None
    
    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=30.0)
        return self._client
    
    async def search(
        self,
        query: str,
        num_results: int = 10,
        language: str = "en",
        safe_search: bool = True,
    ) -> list[SearchResult]:
        """Search using DuckDuckGo Instant Answer API."""
        client = await self._get_client()
        
        params = {
            "q": query,
            "format": "json",
            "no_html": 1,
            "skip_disambig": 1,
        }
        
        try:
            response = await client.get(self.base_url, params=params, follow_redirects=True)
            response.raise_for_status()
            
            data = response.json()
            results = []
            
            # Add abstract if available
            if data.get("AbstractText"):
                results.append(SearchResult(
                    title=data.get("Heading", query),
                    url=data.get("AbstractURL", ""),
                    snippet=data.get("AbstractText", ""),
                    source="duckduckgo",
                ))
            
            # Add results from Results field
            for topic in data.get("Results", [])[:num_results]:
                if topic.get("FirstURL") and topic.get("Text"):
                    results.append(SearchResult(
                        title=topic.get("Text", "")[:100],
                        url=topic.get("FirstURL", ""),
                        snippet=topic.get("Text", ""),
                        source="duckduckgo",
                    ))
            
            # Add related topics as results
            for topic in data.get("RelatedTopics", [])[:num_results * 2]:
                text = topic.get("Text", "")
                url = topic.get("FirstURL", "")
                if text and url and "duckduckgo.com/c/" not in url:
                    results.append(SearchResult(
                        title=text[:80],
                        url=url,
                        snippet=text,
                        source="duckduckgo",
                    ))
            
            return results[:num_results]
            
        except httpx.HTTPError as e:
            logger.error(f"DuckDuckGo search failed: {e}")
            return []
        except Exception as e:
            logger.error(f"Error parsing DuckDuckGo results: {e}")
            return []


class BingSearchProvider(SearchProvider):
    """Bing Search API provider."""
    
    def __init__(self, api_key: str | None = None):
        """Initialize Bing search provider.
        
        Args:
            api_key: Bing API key
        """
        settings = get_settings()
        self.api_key = api_key or settings.search.api_key
        self.base_url = "https://api.bing.microsoft.com/v7.0/search"
        self._client: httpx.AsyncClient | None = None
    
    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=30.0)
        return self._client
    
    @async_retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    async def search(
        self,
        query: str,
        num_results: int = 10,
        language: str = "en",
        safe_search: bool = True,
    ) -> list[SearchResult]:
        """Search using Bing Search API."""
        if not self.api_key:
            logger.warning("Bing API key not configured")
            return []
        
        client = await self._get_client()
        
        params = {
            "q": query,
            "count": min(num_results, 50),
            "mkt": self._get_market_code(language),
            "safeSearch": "Strict" if safe_search else "Off",
            "textFormat": "Raw",
        }
        
        headers = {
            "Ocp-Apim-Subscription-Key": self.api_key,
        }
        
        try:
            response = await client.get(self.base_url, params=params, headers=headers)
            response.raise_for_status()
            data = response.json()
            
            results = []
            for item in data.get("webPages", {}).get("value", [])[:num_results]:
                result = SearchResult(
                    title=item.get("name", ""),
                    url=item.get("url", ""),
                    snippet=item.get("snippet", ""),
                    source="bing",
                    metadata=item,
                )
                
                if "datePublished" in item:
                    try:
                        result.published_date = datetime.fromisoformat(
                            item["datePublished"].replace("Z", "+00:00")
                        )
                    except (ValueError, KeyError):
                        pass
                
                results.append(result)
            
            return results
            
        except httpx.HTTPError as e:
            logger.error(f"Bing search failed: {e}")
            return []
    
    def _get_market_code(self, language: str) -> str:
        """Get Bing market code for language."""
        markets = {
            "en": "en-US",
            "es": "es-ES",
            "fr": "fr-FR",
            "de": "de-DE",
            "it": "it-IT",
            "pt": "pt-BR",
            "ru": "ru-RU",
            "zh": "zh-CN",
            "ja": "ja-JP",
            "ko": "ko-KR",
        }
        return markets.get(language, "en-US")


class SerpAPISearchProvider(SearchProvider):
    """SerpAPI provider for aggregated search."""
    
    def __init__(self, api_key: str | None = None):
        """Initialize SerpAPI provider.
        
        Args:
            api_key: SerpAPI key
        """
        self.api_key = api_key or ""
        self.base_url = "https://serpapi.com/search"
        self._client: httpx.AsyncClient | None = None
    
    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=60.0)
        return self._client
    
    async def search(
        self,
        query: str,
        num_results: int = 10,
        language: str = "en",
        safe_search: bool = True,
    ) -> list[SearchResult]:
        """Search using SerpAPI."""
        if not self.api_key:
            logger.warning("SerpAPI key not configured")
            return []
        
        client = await self._get_client()
        
        params = {
            "q": query,
            "api_key": self.api_key,
            "num": num_results,
            "gl": language,
            "hl": language,
            "safe": "active" if safe_search else "off",
        }
        
        try:
            response = await client.get(self.base_url, params=params)
            response.raise_for_status()
            data = response.json()
            
            results = []
            for item in data.get("organic_results", [])[:num_results]:
                result = SearchResult(
                    title=item.get("title", ""),
                    url=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                    source="serpapi",
                    metadata=item,
                )
                
                if "date" in item:
                    try:
                        result.published_date = datetime.strptime(item["date"], "%b %d, %Y")
                    except (ValueError, KeyError):
                        pass
                
                results.append(result)
            
            return results
            
        except httpx.HTTPError as e:
            logger.error(f"SerpAPI search failed: {e}")
            return []


def create_search_provider(
    provider_name: str,
    **kwargs,
) -> SearchProvider:
    """Factory function to create a search provider.
    
    Args:
        provider_name: Name of the provider
        **kwargs: Additional provider-specific arguments
        
    Returns:
        SearchProvider instance
    """
    providers = {
        "google": GoogleSearchProvider,
        "duckduckgo": DuckDuckGoSearchProvider,
        "bing": BingSearchProvider,
        "serpapi": SerpAPISearchProvider,
    }
    
    provider_class = providers.get(provider_name.lower())
    if provider_class is None:
        raise ValueError(f"Unknown provider: {provider_name}")
    
    return provider_class(**kwargs)
