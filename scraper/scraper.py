"""Web scraper implementation for NeoGPT.

Provides intelligent webpage scraping with retry logic and parallel processing.
"""

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx
from tenacity import retry as async_retry, stop_after_attempt, wait_exponential

from config import get_settings
from utils.logger import get_logger, LoggerMixin

logger = get_logger(__name__)


@dataclass
class ScrapedPage:
    """Container for scraped webpage data."""
    url: str
    title: str = ""
    content: str = ""
    raw_content: str = ""
    html: str = ""
    status_code: int = 200
    success: bool = True
    error: str | None = None
    metadata: dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class WebScraper(LoggerMixin):
    """Web scraper with retry logic and parallel processing."""
    
    def __init__(
        self,
        timeout: int | None = None,
        max_retries: int | None = None,
        retry_delay: int | None = None,
        max_pages: int | None = None,
        parallel_workers: int | None = None,
        user_agent: str | None = None,
        extract_images: bool = False,
    ):
        """Initialize web scraper.
        
        Args:
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts
            retry_delay: Delay between retries in seconds
            max_pages: Maximum pages to scrape
            parallel_workers: Number of parallel workers
            user_agent: User agent string
            extract_images: Whether to extract images
        """
        settings = get_settings()
        
        self.timeout = timeout or settings.scraper.timeout
        self.max_retries = max_retries or settings.scraper.max_retries
        self.retry_delay = retry_delay or settings.scraper.retry_delay
        self.max_pages = max_pages or settings.scraper.max_pages
        self.parallel_workers = parallel_workers or settings.scraper.parallel_workers
        self.user_agent = user_agent or settings.scraper.user_agent
        self.extract_images = extract_images or settings.scraper.extract_images
        
        self._client: httpx.AsyncClient | None = None
    
    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                follow_redirects=True,
                headers={"User-Agent": self.user_agent},
            )
        return self._client
    
    @async_retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
    )
    async def fetch_page(self, url: str) -> ScrapedPage:
        """Fetch a single page.
        
        Args:
            url: URL to fetch
            
        Returns:
            ScrapedPage with content
        """
        client = await self._get_client()
        
        try:
            response = await client.get(url)
            response.raise_for_status()
            
            content_type = response.headers.get("content-type", "")
            
            if "text/html" not in content_type:
                if "application/pdf" in content_type:
                    from scraper.pdf_extractor import extract_pdf
                    text = await extract_pdf(response.content, url)
                    return ScrapedPage(
                        url=url,
                        content=text,
                        raw_content=text,
                        status_code=response.status_code,
                    )
                else:
                    return ScrapedPage(
                        url=url,
                        success=False,
                        error=f"Unsupported content type: {content_type}",
                        status_code=response.status_code,
                    )
            
            from scraper.extractor import extract_text
            
            html = response.text
            title, content = await extract_text(html, url)
            
            return ScrapedPage(
                url=url,
                title=title,
                content=content,
                raw_content=content,
                html=html,
                status_code=response.status_code,
            )
            
        except httpx.TimeoutException:
            return ScrapedPage(
                url=url,
                success=False,
                error="Request timeout",
            )
        except httpx.HTTPStatusError as e:
            return ScrapedPage(
                url=url,
                success=False,
                error=f"HTTP error: {e.response.status_code}",
                status_code=e.response.status_code,
            )
        except Exception as e:
            self.logger.error(f"Error fetching {url}: {e}")
            return ScrapedPage(
                url=url,
                success=False,
                error=str(e),
            )
    
    async def scrape_page(self, url: str) -> ScrapedPage:
        """Scrape a single page with full extraction.
        
        Args:
            url: URL to scrape
            
        Returns:
            ScrapedPage with extracted content
        """
        page = await self.fetch_page(url)
        
        if not page.success:
            return page
        
        return page
    
    async def scrape_pages(
        self,
        urls: list[str],
        parallel: bool = True,
    ) -> list[ScrapedPage]:
        """Scrape multiple pages.
        
        Args:
            urls: List of URLs to scrape
            parallel: Whether to scrape in parallel
            
        Returns:
            List of ScrapedPage results
        """
        urls = urls[:self.max_pages]
        
        if parallel:
            semaphore = asyncio.Semaphore(self.parallel_workers)
            
            async def scrape_with_limit(url: str) -> ScrapedPage:
                async with semaphore:
                    return await self.scrape_page(url)
            
            tasks = [scrape_with_limit(url) for url in urls]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            scraped_pages = []
            for result in results:
                if isinstance(result, ScrapedPage):
                    scraped_pages.append(result)
                else:
                    scraped_pages.append(ScrapedPage(
                        url="unknown",
                        success=False,
                        error=str(result),
                    ))
            
            return scraped_pages
        else:
            results = []
            for url in urls:
                result = await self.scrape_page(url)
                results.append(result)
            return results
    
    async def scrape_with_fallback(
        self,
        url: str,
    ) -> ScrapedPage:
        """Scrape with Playwright fallback for JavaScript pages.
        
        Args:
            url: URL to scrape
            
        Returns:
            ScrapedPage with content
        """
        page = await self.scrape_page(url)
        
        if page.success and len(page.content) < 100:
            try:
                playwright_page = await self._scrape_with_playwright(url)
                if playwright_page:
                    return playwright_page
            except ImportError:
                self.logger.warning("Playwright not available, using basic scraper")
            except Exception as e:
                self.logger.warning(f"Playwright scrape failed: {e}")
        
        return page
    
    async def _scrape_with_playwright(self, url: str) -> ScrapedPage | None:
        """Scrape page using Playwright for JavaScript support."""
        try:
            from playwright.async_api import async_playwright
            
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                page = await browser.new_page()
                
                await page.goto(url, wait_until="networkidle")
                
                title = await page.title()
                content = await page.evaluate("""
                    () => {
                        const body = document.body;
                        return body ? body.innerText : '';
                    }
                """)
                
                await browser.close()
                
                return ScrapedPage(
                    url=url,
                    title=title,
                    content=content,
                    raw_content=content,
                )
        except Exception:
            return None
    
    async def extract_links(self, page: ScrapedPage) -> list[str]:
        """Extract all links from a scraped page.
        
        Args:
            page: ScrapedPage to extract links from
            
        Returns:
            List of URLs
        """
        if not page.html:
            return []
        
        from bs4 import BeautifulSoup
        
        soup = BeautifulSoup(page.html, "lxml")
        links = []
        
        for link in soup.find_all("a", href=True):
            href = link["href"]
            if href.startswith("http"):
                links.append(href)
        
        return list(set(links))
    
    async def close(self) -> None:
        """Close HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None


_global_scraper: WebScraper | None = None


def get_scraper() -> WebScraper:
    """Get global scraper instance.
    
    Returns:
        WebScraper instance
    """
    global _global_scraper
    
    if _global_scraper is None:
        _global_scraper = WebScraper()
    
    return _global_scraper


async def scrape_url(url: str) -> ScrapedPage:
    """Convenience function to scrape a URL.
    
    Args:
        url: URL to scrape
        
    Returns:
        ScrapedPage with content
    """
    scraper = get_scraper()
    return await scraper.scrape_with_fallback(url)


async def scrape_urls(urls: list[str]) -> list[ScrapedPage]:
    """Convenience function to scrape multiple URLs.
    
    Args:
        urls: List of URLs to scrape
        
    Returns:
        List of ScrapedPage results
    """
    scraper = get_scraper()
    return await scraper.scrape_pages(urls)
