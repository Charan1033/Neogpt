"""Helper utilities for NeoGPT.

Provides common utility functions for async operations, text processing, and more.
"""

import asyncio
import functools
import re
import time
import unicodedata
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from typing import Any, TypeVar, overload

from tenacity import (
    Retrying,
    RetryCallState,
    stop_after_attempt,
    wait_exponential,
)

AsyncRetrying = Retrying

T = TypeVar("T")
F = TypeVar("F", bound=Callable[..., Any])


def async_retry(
    max_attempts: int = 3,
    wait_exponent: float = 1.0,
    wait_min: float = 1.0,
    wait_max: float = 10.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable[[F], F]:
    """Decorator for async functions with retry logic.
    
    Args:
        max_attempts: Maximum number of retry attempts
        wait_exponent: Exponential backoff base
        wait_min: Minimum wait time in seconds
        wait_max: Maximum wait time in seconds
        exceptions: Tuple of exceptions to catch
        
    Returns:
        Decorated function
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(max_attempts),
                wait=wait_exponential(
                    multiplier=wait_exponent,
                    min=wait_min,
                    max=wait_max,
                ),
                retry=RetryAttemptChecker(exceptions),
                reraise=True,
            ):
                with attempt:
                    return await func(*args, **kwargs)
        return wrapper  # type: ignore
    return decorator


class RetryAttemptChecker:
    """Custom retry condition checker."""
    
    def __init__(self, exceptions: tuple[type[Exception], ...]):
        self.exceptions = exceptions
    
    def __call__(self, retry_state: RetryCallState) -> bool:
        """Check if should retry based on exception type."""
        if retry_state.outcome is None:
            return True
        return isinstance(retry_state.outcome.exception(), self.exceptions)


def timing_decorator(func: F) -> F:
    """Decorator to measure and log function execution time.
    
    Args:
        func: Function to measure
        
    Returns:
        Decorated function that logs execution time
    """
    from utils.logger import get_logger
    
    logger = get_logger(func.__module__)
    
    @functools.wraps(func)
    async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            result = await func(*args, **kwargs)
            elapsed = (time.perf_counter() - start) * 1000
            logger.debug(f"{func.__name__} completed in {elapsed:.2f}ms")
            return result
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error(f"{func.__name__} failed after {elapsed:.2f}ms: {e}")
            raise
    
    @functools.wraps(func)
    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            elapsed = (time.perf_counter() - start) * 1000
            logger.debug(f"{func.__name__} completed in {elapsed:.2f}ms")
            return result
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error(f"{func.__name__} failed after {elapsed:.2f}ms: {e}")
            raise
    
    if asyncio.iscoroutinefunction(func):
        return async_wrapper  # type: ignore
    return sync_wrapper  # type: ignore


def chunk_list(items: list[T], chunk_size: int) -> Iterator[list[T]]:
    """Split a list into chunks of specified size.
    
    Args:
        items: List to split
        chunk_size: Size of each chunk
        
    Yields:
        Chunks of the original list
    """
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]


async def achunk_list(items: list[T], chunk_size: int) -> AsyncIterator[list[T]]:
    """Async version of chunk_list.
    
    Args:
        items: List to split
        chunk_size: Size of each chunk
        
    Yields:
        Chunks of the original list
    """
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]


def clean_text(text: str) -> str:
    """Clean and normalize text.
    
    Args:
        text: Input text
        
    Returns:
        Cleaned text
    """
    text = normalize_whitespace(text)
    text = remove_control_characters(text)
    text = normalize_unicode(text)
    return text.strip()


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace in text.
    
    Args:
        text: Input text
        
    Returns:
        Text with normalized whitespace
    """
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text


def remove_control_characters(text: str) -> str:
    """Remove control characters from text.
    
    Args:
        text: Input text
        
    Returns:
        Text without control characters
    """
    return "".join(char for char in text if unicodedata.category(char)[0] != "C" or char in "\n\t\r")


def normalize_unicode(text: str) -> str:
    """Normalize Unicode characters.
    
    Args:
        text: Input text
        
    Returns:
        Text with normalized Unicode
    """
    return unicodedata.normalize("NFKC", text)


def truncate_text(text: str, max_length: int, suffix: str = "...") -> str:
    """Truncate text to maximum length.
    
    Args:
        text: Input text
        max_length: Maximum length
        suffix: Suffix to add when truncated
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[: max_length - len(suffix)] + suffix


def extract_numbers(text: str) -> list[float]:
    """Extract all numbers from text.
    
    Args:
        text: Input text
        
    Returns:
        List of numbers found in text
    """
    pattern = r"-?\d+\.?\d*"
    matches = re.findall(pattern, text)
    return [float(m) for m in matches]


def word_count(text: str) -> int:
    """Count words in text.
    
    Args:
        text: Input text
        
    Returns:
        Number of words
    """
    return len(text.split())


def sentence_count(text: str) -> int:
    """Count sentences in text.
    
    Args:
        text: Input text
        
    Returns:
        Number of sentences
    """
    return len(re.split(r"[.!?]+", text))


def truncate_words(text: str, max_words: int, suffix: str = "...") -> str:
    """Truncate text to maximum word count.
    
    Args:
        text: Input text
        max_words: Maximum number of words
        suffix: Suffix to add when truncated
        
    Returns:
        Truncated text
    """
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + suffix


class LRUCache:
    """Thread-safe LRU cache implementation."""
    
    def __init__(self, max_size: int = 1000):
        """Initialize LRU cache.
        
        Args:
            max_size: Maximum number of items in cache
        """
        self._max_size = max_size
        self._cache: dict[str, Any] = {}
        self._access_order: list[str] = []
        self._lock = asyncio.Lock()
    
    async def get(self, key: str) -> Any | None:
        """Get value from cache.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None
        """
        async with self._lock:
            if key in self._cache:
                self._access_order.remove(key)
                self._access_order.append(key)
                return self._cache[key]
            return None
    
    async def set(self, key: str, value: Any) -> None:
        """Set value in cache.
        
        Args:
            key: Cache key
            value: Value to cache
        """
        async with self._lock:
            if key in self._cache:
                self._access_order.remove(key)
            elif len(self._cache) >= self._max_size:
                oldest = self._access_order.pop(0)
                del self._cache[oldest]
            self._cache[key] = value
            self._access_order.append(key)
    
    async def delete(self, key: str) -> None:
        """Delete value from cache.
        
        Args:
            key: Cache key
        """
        async with self._lock:
            if key in self._cache:
                del self._cache[key]
                self._access_order.remove(key)
    
    async def clear(self) -> None:
        """Clear all cached values."""
        async with self._lock:
            self._cache.clear()
            self._access_order.clear()
    
    def size(self) -> int:
        """Get current cache size."""
        return len(self._cache)


class RateLimiter:
    """Token bucket rate limiter."""
    
    def __init__(
        self,
        rate: float,
        capacity: int,
        block_duration: float = 60.0,
    ):
        """Initialize rate limiter.
        
        Args:
            rate: Tokens added per second
            capacity: Maximum token capacity
            block_duration: Duration to block when exhausted (seconds)
        """
        self.rate = rate
        self.capacity = capacity
        self.block_duration = block_duration
        self._tokens = capacity
        self._last_update = time.monotonic()
        self._lock = asyncio.Lock()
        self._blocked_until: float | None = None
    
    async def acquire(self, tokens: int = 1, timeout: float | None = None) -> bool:
        """Acquire tokens from the bucket.
        
        Args:
            tokens: Number of tokens to acquire
            timeout: Maximum time to wait for tokens
            
        Returns:
            True if tokens were acquired
        """
        start = time.monotonic()
        
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_update
                self._tokens = min(
                    self.capacity,
                    self._tokens + elapsed * self.rate,
                )
                self._last_update = now
                
                if self._blocked_until and now < self._blocked_until:
                    remaining = self._blocked_until - now
                    if timeout and start + timeout < now + remaining:
                        return False
                    await asyncio.sleep(min(remaining, timeout or remaining))
                    continue
                
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return True
                
                wait_time = (tokens - self._tokens) / self.rate
                
                if timeout:
                    if wait_time > timeout:
                        return False
                else:
                    self._blocked_until = now + wait_time
                    await asyncio.sleep(wait_time)
                    self._blocked_until = None
    
    async def reset(self) -> None:
        """Reset the rate limiter."""
        async with self._lock:
            self._tokens = self.capacity
            self._last_update = time.monotonic()
            self._blocked_until = None


def sanitize_filename(filename: str) -> str:
    """Sanitize filename by removing invalid characters.
    
    Args:
        filename: Input filename
        
    Returns:
        Sanitized filename
    """
    filename = re.sub(r'[<>:"/\\|?*]', "_", filename)
    filename = re.sub(r"[\x00-\x1f]", "", filename)
    return filename.strip()


def get_file_extension(filename: str) -> str:
    """Get file extension from filename.
    
    Args:
        filename: Input filename
        
    Returns:
        File extension (lowercase, without dot)
    """
    import os
    return os.path.splitext(filename)[1].lstrip(".").lower()


def is_valid_url(url: str) -> bool:
    """Check if string is a valid URL.
    
    Args:
        url: URL to validate
        
    Returns:
        True if valid URL
    """
    url_pattern = re.compile(
        r"^https?://"
        r"(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,6}\.?|"
        r"localhost|"
        r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})"
        r"(?::\d+)?"
        r"(?:/?|[/?]\S+)$",
        re.IGNORECASE,
    )
    return bool(url_pattern.match(url))


def hash_string(text: str, algorithm: str = "sha256") -> str:
    """Hash a string using specified algorithm.
    
    Args:
        text: Text to hash
        algorithm: Hash algorithm name
        
    Returns:
        Hexadecimal hash string
    """
    import hashlib
    return getattr(hashlib, algorithm)(text.encode()).hexdigest()
