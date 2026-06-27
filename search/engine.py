"""Search engine implementation for NeoGPT.

Provides unified interface for multiple search providers with caching and fallback.
"""

import asyncio
import hashlib
from datetime import datetime, timedelta
from typing import Any

import httpx
from tenacity import retry as async_retry, stop_after_attempt, wait_exponential

from config import get_settings
from utils.logger import get_logger, LoggerMixin
from utils.helpers import is_valid_url
from search.providers import (
    SearchProvider,
    GoogleSearchProvider,
    DuckDuckGoSearchProvider,
    BingSearchProvider,
    SearchResult,
)

logger = get_logger(__name__)


class SearchEngine(LoggerMixin):
    """Unified search engine with provider fallback and caching."""
    
    def __init__(
        self,
        primary_provider: str | None = None,
        cache_ttl: int | None = None,
    ):
        """Initialize search engine.
        
        Args:
            primary_provider: Primary search provider name
            cache_ttl: Cache TTL in seconds
        """
        settings = get_settings()
        
        self.primary_provider = primary_provider or settings.search.provider
        self.cache_ttl = cache_ttl or settings.search.cache_ttl
        
        self._providers: dict[str, SearchProvider] = {}
        self._cache: dict[str, tuple[list[SearchResult], datetime]] = {}
        self._lock = asyncio.Lock()
        
        self._init_providers()
    
    def _init_providers(self) -> None:
        """Initialize all search providers."""
        settings = get_settings()
        
        self._providers["google"] = GoogleSearchProvider(
            api_key=settings.search.api_key,
            cse_id=settings.search.cse_id,
        )
        
        self._providers["duckduckgo"] = DuckDuckGoSearchProvider()
        
        self._providers["bing"] = BingSearchProvider(
            api_key=settings.search.api_key,
        )
        
        logger.info(f"Initialized search providers: {list(self._providers.keys())}")
    
    def _get_cache_key(self, query: str, provider: str) -> str:
        """Generate cache key for query.
        
        Args:
            query: Search query
            provider: Provider name
            
        Returns:
            Cache key
        """
        key = f"{provider}:{query}"
        return hashlib.sha256(key.encode()).hexdigest()
    
    def _get_cached_results(self, query: str, provider: str) -> list[SearchResult] | None:
        """Get cached search results.
        
        Args:
            query: Search query
            provider: Provider name
            
        Returns:
            Cached results or None
        """
        cache_key = self._get_cache_key(query, provider)
        
        if cache_key in self._cache:
            results, cached_at = self._cache[cache_key]
            if datetime.utcnow() - cached_at < timedelta(seconds=self.cache_ttl):
                return results
            else:
                del self._cache[cache_key]
        
        return None
    
    async def _cache_results(
        self,
        query: str,
        provider: str,
        results: list[SearchResult],
    ) -> None:
        """Cache search results.
        
        Args:
            query: Search query
            provider: Provider name
            results: Search results
        """
        cache_key = self._get_cache_key(query, provider)
        self._cache[cache_key] = (results, datetime.utcnow())
    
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
        provider: str | None = None,
        use_cache: bool = True,
    ) -> list[SearchResult]:
        """Search for query.
        
        Args:
            query: Search query
            num_results: Number of results to return
            language: Language code
            safe_search: Enable safe search
            provider: Specific provider to use
            use_cache: Whether to use caching
            
        Returns:
            List of search results
        """
        provider = provider or self.primary_provider
        
        if use_cache:
            cached = self._get_cached_results(query, provider)
            if cached:
                self.logger.debug(f"Cache hit for query: {query}")
                return cached
        
        if provider not in self._providers:
            self.logger.warning(f"Provider {provider} not available, using fallback")
            provider = self._get_next_available_provider(provider)
        
        try:
            results = await self._providers[provider].search(
                query=query,
                num_results=num_results,
                language=language,
                safe_search=safe_search,
            )
            
            results = self._deduplicate_results(results)
            
            if use_cache:
                await self._cache_results(query, provider, results)
            
            self.logger.info(f"Search completed: '{query}' -> {len(results)} results")
            return results
            
        except Exception as e:
            self.logger.error(f"Search failed with {provider}: {e}")
            return await self._fallback_search(query, num_results, language, safe_search)
    
    async def _fallback_search(
        self,
        query: str,
        num_results: int,
        language: str,
        safe_search: bool,
    ) -> list[SearchResult]:
        """Try fallback providers when primary fails.
        
        Args:
            query: Search query
            num_results: Number of results
            language: Language code
            safe_search: Enable safe search
            
        Returns:
            List of search results
        """
        settings = get_settings()
        fallback_providers = settings.search.fallback_providers
        
        for fallback in fallback_providers:
            if fallback == self.primary_provider:
                continue
            
            if fallback not in self._providers:
                continue
            
            try:
                self.logger.info(f"Trying fallback provider: {fallback}")
                results = await self._providers[fallback].search(
                    query=query,
                    num_results=num_results,
                    language=language,
                    safe_search=safe_search,
                )
                return self._deduplicate_results(results)
                
            except Exception as e:
                self.logger.warning(f"Fallback provider {fallback} failed: {e}")
                continue
        
        self.logger.error("All search providers failed")
        return []
    
    def _get_next_available_provider(self, current: str) -> str:
        """Get next available provider in fallback chain.
        
        Args:
            current: Current provider name
            
        Returns:
            Next available provider or default
        """
        settings = get_settings()
        all_providers = [self.primary_provider] + settings.search.fallback_providers
        
        try:
            current_idx = all_providers.index(current)
            for i in range(current_idx + 1, len(all_providers)):
                if all_providers[i] in self._providers:
                    return all_providers[i]
        except ValueError:
            pass
        
        for provider in all_providers:
            if provider in self._providers:
                return provider
        
        return "duckduckgo"
    
    def _deduplicate_results(
        self,
        results: list[SearchResult],
    ) -> list[SearchResult]:
        """Remove duplicate results based on URL.
        
        Args:
            results: List of search results
            
        Returns:
            Deduplicated list of results
        """
        seen_urls: set[str] = set()
        unique_results: list[SearchResult] = []
        
        for result in results:
            url = result.url.lower().rstrip("/")
            if url not in seen_urls:
                seen_urls.add(url)
                unique_results.append(result)
        
        return unique_results
    
    def rank_results(
        self,
        results: list[SearchResult],
        recency_weight: float = 0.2,
        relevance_weight: float = 0.8,
    ) -> list[SearchResult]:
        """Rank search results based on multiple factors.
        
        Args:
            results: List of search results
            recency_weight: Weight for recency score
            relevance_weight: Weight for relevance score
            
        Returns:
            Ranked list of results
        """
        ranked = []
        
        for result in results:
            score = relevance_weight * result.score
            
            if result.published_date:
                days_old = (datetime.utcnow() - result.published_date).days
                recency_score = max(0, 1 - (days_old / 365))
                score += recency_weight * recency_score
            
            result.score = score
            ranked.append(result)
        
        return sorted(ranked, key=lambda r: r.score, reverse=True)
    
    async def clear_cache(self) -> None:
        """Clear search cache."""
        async with self._lock:
            self._cache.clear()
            self.logger.info("Search cache cleared")
    
    async def search_with_filtering(
        self,
        query: str,
        num_results: int = 10,
        domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        file_types: list[str] | None = None,
        date_range: tuple[datetime, datetime] | None = None,
        **kwargs,
    ) -> list[SearchResult]:
        """Search with advanced filtering.
        
        Args:
            query: Search query
            num_results: Number of results
            domains: Only include results from these domains
            exclude_domains: Exclude results from these domains
            file_types: Only include specific file types
            date_range: Filter by date range
            **kwargs: Additional search arguments
            
        Returns:
            Filtered list of results
        """
        results = await self.search(query, num_results * 2, **kwargs)
        
        filtered = []
        for result in results:
            if domains and not any(d in result.url for d in domains):
                continue
            
            if exclude_domains and any(d in result.url for d in exclude_domains):
                continue
            
            if file_types and not any(result.url.endswith(f".{ft}") for ft in file_types):
                continue
            
            if date_range:
                if not result.published_date:
                    continue
                start, end = date_range
                if not (start <= result.published_date <= end):
                    continue
            
            filtered.append(result)
            
            if len(filtered) >= num_results:
                break
        
        return filtered
    
    def get_available_providers(self) -> list[str]:
        """Get list of available providers.
        
        Returns:
            List of provider names
        """
        return list(self._providers.keys())
    
    def get_cache_stats(self) -> dict[str, Any]:
        """Get cache statistics.
        
        Returns:
            Dictionary of cache stats
        """
        return {
            "entries": len(self._cache),
            "ttl": self.cache_ttl,
        }


_global_engine: SearchEngine | None = None


def get_search_engine() -> SearchEngine:
    """Get global search engine instance.
    
    Returns:
        SearchEngine instance
    """
    global _global_engine
    
    if _global_engine is None:
        _global_engine = SearchEngine()
    
    return _global_engine


async def search(
    query: str,
    num_results: int = 10,
    **kwargs,
) -> list[SearchResult]:
    """Convenience function for searching.
    
    Args:
        query: Search query
        num_results: Number of results
        **kwargs: Additional search arguments
        
    Returns:
        List of search results
    """
    engine = get_search_engine()
    return await engine.search(query, num_results, **kwargs)
