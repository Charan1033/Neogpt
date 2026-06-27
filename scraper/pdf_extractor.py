"""PDF extractor for NeoGPT.

Extracts text from PDF files.
"""

import asyncio
from pathlib import Path
from typing import Any

from utils.logger import get_logger

logger = get_logger(__name__)


async def extract_pdf(
    content: bytes | None = None,
    file_path: str | Path | None = None,
    url: str | None = None,
) -> str:
    """Extract text from a PDF file.
    
    Args:
        content: PDF content as bytes
        file_path: Path to PDF file
        url: URL of PDF file
        
    Returns:
        Extracted text content
    """
    import pdfplumber
    import httpx
    
    text_parts = []
    
    if content:
        text_parts = await _extract_from_bytes(content)
    elif file_path:
        text_parts = await _extract_from_file(Path(file_path))
    elif url:
        content = await _download_pdf(url)
        if content:
            text_parts = await _extract_from_bytes(content)
    
    return "\n\n".join(text_parts)


async def _extract_from_bytes(content: bytes) -> list[str]:
    """Extract text from PDF bytes."""
    loop = asyncio.get_event_loop()
    
    def extract():
        import io
        text_parts = []
        
        try:
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        text_parts.append(text.strip())
        except Exception as e:
            logger.error(f"Error extracting PDF: {e}")
        
        return text_parts
    
    return await loop.run_in_executor(None, extract)


async def _extract_from_file(file_path: Path) -> list[str]:
    """Extract text from PDF file."""
    loop = asyncio.get_event_loop()
    
    def extract():
        text_parts = []
        
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        text_parts.append(text.strip())
        except Exception as e:
            logger.error(f"Error extracting PDF from {file_path}: {e}")
        
        return text_parts
    
    return await loop.run_in_executor(None, extract)


async def _download_pdf(url: str) -> bytes | None:
    """Download PDF from URL."""
    import httpx
    
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.get(url)
            response.raise_for_status()
            return response.content
    except Exception as e:
        logger.error(f"Error downloading PDF from {url}: {e}")
        return None


class PDFExtractor:
    """PDF text extractor with additional features."""
    
    def __init__(self):
        """Initialize PDF extractor."""
        self.logger = logger
    
    async def extract(
        self,
        content: bytes | None = None,
        file_path: str | Path | None = None,
        url: str | None = None,
        extract_tables: bool = True,
        extract_images: bool = False,
    ) -> dict[str, Any]:
        """Extract content and metadata from PDF.
        
        Args:
            content: PDF content as bytes
            file_path: Path to PDF file
            url: URL of PDF file
            extract_tables: Whether to extract tables
            extract_images: Whether to extract images
            
        Returns:
            Dictionary with extracted content and metadata
        """
        loop = asyncio.get_event_loop()
        
        def do_extract():
            import io
            import pdfplumber
            
            result: dict[str, Any] = {
                "text": "",
                "pages": [],
                "metadata": {},
                "tables": [],
            }
            
            pdf_source = None
            if content:
                pdf_source = io.BytesIO(content)
            elif file_path:
                pdf_source = str(Path(file_path))
            
            if pdf_source is None:
                return result
            
            try:
                with pdfplumber.open(pdf_source) as pdf:
                    result["metadata"] = {
                        "page_count": len(pdf.pages),
                        "metadata": pdf.metadata,
                    }
                    
                    for i, page in enumerate(pdf.pages):
                        page_text = page.extract_text() or ""
                        result["pages"].append({
                            "page_number": i + 1,
                            "text": page_text.strip(),
                        })
                        
                        if extract_tables:
                            tables = page.extract_tables()
                            for table_idx, table in enumerate(tables):
                                if table:
                                    result["tables"].append({
                                        "page": i + 1,
                                        "table_index": table_idx,
                                        "data": table,
                                    })
                    
                    result["text"] = "\n\n".join(
                        p["text"] for p in result["pages"]
                    )
                    
            except Exception as e:
                self.logger.error(f"Error extracting PDF: {e}")
                result["error"] = str(e)
            
            return result
        
        return await loop.run_in_executor(None, do_extract)
    
    async def extract_page(
        self,
        page_num: int,
        content: bytes | None = None,
        file_path: str | Path | None = None,
    ) -> str:
        """Extract text from a specific page.
        
        Args:
            page_num: Page number (1-indexed)
            content: PDF content as bytes
            file_path: Path to PDF file
            
        Returns:
            Extracted text from the page
        """
        loop = asyncio.get_event_loop()
        
        def do_extract():
            import io
            import pdfplumber
            
            pdf_source = None
            if content:
                pdf_source = io.BytesIO(content)
            elif file_path:
                pdf_source = str(Path(file_path))
            
            if pdf_source is None:
                return ""
            
            try:
                with pdfplumber.open(pdf_source) as pdf:
                    if 0 < page_num <= len(pdf.pages):
                        return pdf.pages[page_num - 1].extract_text() or ""
            except Exception as e:
                self.logger.error(f"Error extracting page {page_num}: {e}")
            
            return ""
        
        return await loop.run_in_executor(None, do_extract)


class YouTubeTranscriptExtractor:
    """Extract transcripts from YouTube videos."""
    
    def __init__(self):
        """Initialize YouTube transcript extractor."""
        self.logger = logger
    
    async def extract(self, video_url: str) -> str:
        """Extract transcript from YouTube video.
        
        Args:
            video_url: YouTube video URL
            
        Returns:
            Extracted transcript text
        """
        loop = asyncio.get_event_loop()
        
        def do_extract():
            try:
                from youtube_transcript_api import YouTubeTranscriptApi
                
                video_id = self._extract_video_id(video_url)
                if not video_id:
                    return ""
                
                transcript = YouTubeTranscriptApi.get_transcript(video_id)
                
                text = " ".join(entry["text"] for entry in transcript)
                return text
                
            except ImportError:
                self.logger.warning("youtube-transcript-api not installed")
                return ""
            except Exception as e:
                self.logger.error(f"Error extracting YouTube transcript: {e}")
                return ""
        
        return await loop.run_in_executor(None, do_extract)
    
    def _extract_video_id(self, url: str) -> str | None:
        """Extract video ID from YouTube URL."""
        import re
        
        patterns = [
            r"(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/)([a-zA-Z0-9_-]{11})",
            r"youtube\.com/shorts/([a-zA-Z0-9_-]{11})",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        
        return None
    
    async def extract_with_timestamps(
        self,
        video_url: str,
    ) -> list[dict[str, Any]]:
        """Extract transcript with timestamps.
        
        Args:
            video_url: YouTube video URL
            
        Returns:
            List of transcript entries with timestamps
        """
        loop = asyncio.get_event_loop()
        
        def do_extract():
            try:
                from youtube_transcript_api import YouTubeTranscriptApi
                
                video_id = self._extract_video_id(video_url)
                if not video_id:
                    return []
                
                transcript = YouTubeTranscriptApi.get_transcript(video_id)
                
                return [
                    {
                        "start": entry["start"],
                        "duration": entry["duration"],
                        "text": entry["text"],
                    }
                    for entry in transcript
                ]
                
            except ImportError:
                self.logger.warning("youtube-transcript-api not installed")
                return []
            except Exception as e:
                self.logger.error(f"Error extracting YouTube transcript: {e}")
                return []
        
        return await loop.run_in_executor(None, do_extract)
