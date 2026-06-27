"""Web scraper module for NeoGPT.

Provides intelligent webpage scraping with text extraction and cleaning.
"""

from scraper.scraper import WebScraper, get_scraper
from scraper.extractor import TextExtractor, extract_from_url
from scraper.pdf_extractor import PDFExtractor, extract_pdf

__all__ = [
    "WebScraper",
    "get_scraper",
    "TextExtractor",
    "extract_from_url",
    "PDFExtractor",
    "extract_pdf",
]
