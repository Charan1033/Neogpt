"""Text extractor for NeoGPT.

Extracts clean text from HTML with removal of ads, navigation, and noise.
"""

import re
from typing import Any

import httpx
from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from utils.logger import get_logger

logger = get_logger(__name__)


class TextExtractor:
    """Extract clean text from HTML content."""
    
    REMOVE_TAGS = [
        "script", "style", "nav", "header", "footer", "aside",
        "noscript", "iframe", "form", "button", "input",
        "advertisement", "ad", "ads", "sidebar", "menu",
        "popup", "modal", "cookie", "banner",
    ]
    
    REMOVE_CLASSES = [
        "nav", "navigation", "menu", "sidebar", "footer", "header",
        "advertisement", "ad", "ads", "popup", "modal", "cookie",
        "banner", "social", "share", "comment", "comments",
        "related", "recommended", "sponsored", "promo",
    ]
    
    REMOVE_IDS = [
        "nav", "navigation", "menu", "sidebar", "footer", "header",
        "advertisement", "ad", "ads", "popup", "modal", "cookie",
        "banner", "comments", "related", "footer",
    ]
    
    def __init__(self):
        """Initialize text extractor."""
        self.logger = logger
    
    def extract(self, html: str, url: str = "") -> tuple[str, str]:
        """Extract clean text from HTML.
        
        Args:
            html: Raw HTML content
            url: Source URL (for logging)
            
        Returns:
            Tuple of (title, content)
        """
        soup = BeautifulSoup(html, "lxml")
        
        title = self._extract_title(soup)
        
        self._remove_unwanted_elements(soup)
        
        self._clean_attributes(soup)
        
        content = self._extract_main_content(soup)
        
        content = self._normalize_text(content)
        
        return title, content
    
    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extract page title."""
        title_tag = soup.find("title")
        if title_tag:
            return title_tag.get_text(strip=True)
        
        h1_tag = soup.find("h1")
        if h1_tag:
            return h1_tag.get_text(strip=True)
        
        og_title = soup.find("meta", property="og:title")
        if og_title and og_title.get("content"):
            return og_title["content"].strip()
        
        return ""
    
    def _remove_unwanted_elements(self, soup: BeautifulSoup) -> None:
        """Remove unwanted elements from soup."""
        for tag in self.REMOVE_TAGS:
            for element in soup.find_all(tag):
                element.decompose()
        
        for class_name in self.REMOVE_CLASSES:
            for element in soup.find_all(class_=re.compile(r"(?<![\w-])" + re.escape(class_name) + r"(?![\w-])", re.I)):
                element.decompose()
        
        for id_name in self.REMOVE_IDS:
            for element in soup.find_all(id=re.compile(r"(?<![\\w-])" + re.escape(id_name) + r"(?![\\w-])", re.I)):
                element.decompose()
        
        for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
            comment.extract()
        
        for element in soup.find_all("script", src=True):
            element.decompose()
        
        for element in soup.find_all("style"):
            element.decompose()
    
    def _clean_attributes(self, soup: BeautifulSoup) -> None:
        """Remove unnecessary attributes from tags."""
        for tag in soup.find_all(True):
            if isinstance(tag, Tag):
                attrs_to_remove = [
                    attr for attr in tag.attrs
                    if attr not in ["href", "src", "alt", "title"]
                ]
                for attr in attrs_to_remove:
                    del tag[attr]
    
    def _extract_main_content(self, soup: BeautifulSoup) -> str:
        """Extract main content from soup."""
        article = soup.find("article")
        if article:
            return self._extract_text_from_element(article)
        
        main = soup.find("main")
        if main:
            return self._extract_text_from_element(main)
        
        content_div = soup.find("div", id=re.compile(r"content|main|article|post|entry", re.I))
        if content_div:
            return self._extract_text_from_element(content_div)
        
        content_div = soup.find("div", class_=re.compile(r"content|main|article|post|entry", re.I))
        if content_div:
            return self._extract_text_from_element(content_div)
        
        body = soup.find("body")
        if body:
            return self._extract_text_from_element(body)
        
        return soup.get_text(separator="\n", strip=True)
    
    def _extract_text_from_element(self, element: Tag) -> str:
        """Extract clean text from an element."""
        if not isinstance(element, (Tag, NavigableString)):
            return ""
        text_parts = []
        for child in element.children:
            if isinstance(child, NavigableString):
                text = str(child).strip()
                if text:
                    text_parts.append(text)
            elif isinstance(child, Tag):
                if child.name in ["p", "div", "h1", "h2", "h3", "h4", "h5", "h6",
                                  "li", "td", "th", "blockquote", "pre", "br",
                                  "header", "nav", "section", "article", "main",
                                  "ul", "ol", "dl", "figure", "figcaption"]:
                    text = self._extract_text_from_element(child)
                    if text:
                        text_parts.append(text)
                        if child.name in ["h1", "h2", "h3", "h4", "h5", "h6", "p"]:
                            text_parts.append("")
                elif child.name == "a":
                    text = child.get_text(strip=True)
                    if text:
                        text_parts.append(text)
                elif child.name == "img":
                    alt = child.get("alt", "")
                    if alt:
                        text_parts.append(f"[Image: {alt}]")
                else:
                    text = self._extract_text_from_element(child)
                    if text:
                        text_parts.append(text)
        text = "\n".join(text_parts)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()
        return text

    def _normalize_text(self, text: str) -> str:
        """Normalize extracted text."""
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
        
        text = re.sub(r"[ \t]+", " ", text)
        
        text = re.sub(r"https?://\S+", "", text)
        
        text = re.sub(r"\[Image:?\s*\]", "", text)
        
        text = re.sub(r"\n{3,}", "\n\n", text)
        
        lines = []
        for line in text.split("\n"):
            line = line.strip()
            if line and len(line) > 2:
                lines.append(line)
        
        return "\n".join(lines)
    
    def extract_metadata(self, soup: BeautifulSoup) -> dict[str, Any]:
        """Extract metadata from HTML.
        
        Args:
            soup: BeautifulSoup object
            
        Returns:
            Dictionary of metadata
        """
        metadata: dict[str, Any] = {}
        
        for meta in soup.find_all("meta"):
            name = meta.get("name") or meta.get("property", "")
            content = meta.get("content", "")
            
            if name in ["description", "author", "keywords"]:
                metadata[name] = content
            
            if name.startswith("article:"):
                metadata[name] = content
        
        og_tags = [
            "og:title", "og:description", "og:image", "og:url",
            "og:type", "og:site_name", "article:published_time",
            "article:author", "article:section",
        ]
        
        for og_tag in og_tags:
            tag = soup.find("meta", property=og_tag)
            if tag and tag.get("content"):
                metadata[og_tag] = tag["content"]
        
        return metadata
    
    def extract_links(self, soup: BeautifulSoup) -> list[dict[str, str]]:
        """Extract links from HTML.
        
        Args:
            soup: BeautifulSoup object
            
        Returns:
            List of link dictionaries
        """
        links = []
        
        for a in soup.find_all("a", href=True):
            link = {
                "text": a.get_text(strip=True),
                "href": a["href"],
                "title": a.get("title", ""),
            }
            if link["text"] or link["title"]:
                links.append(link)
        
        return links
    
    def extract_images(self, soup: BeautifulSoup) -> list[dict[str, str]]:
        """Extract images from HTML.
        
        Args:
            soup: BeautifulSoup object
            
        Returns:
            List of image dictionaries
        """
        images = []
        
        for img in soup.find_all("img"):
            image = {
                "src": img.get("src", ""),
                "alt": img.get("alt", ""),
                "title": img.get("title", ""),
                "width": img.get("width", ""),
                "height": img.get("height", ""),
            }
            if image["src"]:
                images.append(image)
        
        return images


_extractor: TextExtractor | None = None


def get_extractor() -> TextExtractor:
    """Get global text extractor instance."""
    global _extractor
    if _extractor is None:
        _extractor = TextExtractor()
    return _extractor


async def extract_from_url(url: str) -> tuple[str, str, dict[str, Any]]:
    """Extract text and metadata from a URL.
    
    Args:
        url: URL to extract from
        
    Returns:
        Tuple of (title, content, metadata)
    """
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.get(url)
        response.raise_for_status()
        
        html = response.text
        
        extractor = get_extractor()
        soup = BeautifulSoup(html, "lxml")
        
        title, content = extractor.extract(html, url)
        metadata = extractor.extract_metadata(soup)
        
        return title, content, metadata


async def extract_text(html: str, url: str = "") -> tuple[str, str]:
    """Extract clean text from HTML.
    
    Args:
        html: HTML content
        url: Source URL
        
    Returns:
        Tuple of (title, content)
    """
    extractor = get_extractor()
    return extractor.extract(html, url)
