"""Tests for utilities."""

import pytest
from utils.helpers import (
    chunk_list,
    clean_text,
    normalize_whitespace,
    truncate_text,
    sanitize_filename,
    is_valid_url,
    hash_string,
)


def test_chunk_list():
    """Test chunk_list function."""
    items = list(range(10))
    chunks = list(chunk_list(items, 3))
    assert len(chunks) == 4
    assert chunks[0] == [0, 1, 2]
    assert chunks[-1] == [9]


def test_clean_text():
    """Test text cleaning."""
    text = "  Hello   World  \n\n\n"
    cleaned = clean_text(text)
    assert "  " not in cleaned
    assert "\n\n\n" not in cleaned


def test_normalize_whitespace():
    """Test whitespace normalization."""
    text = "Hello    world  \n\n\n"
    normalized = normalize_whitespace(text)
    assert normalized == "Hello world \n\n"


def test_truncate_text():
    """Test text truncation."""
    text = "This is a long text"
    truncated = truncate_text(text, 10)
    assert len(truncated) <= 10
    assert truncated.endswith("...")


def test_sanitize_filename():
    """Test filename sanitization."""
    filename = "test<>file.txt"
    sanitized = sanitize_filename(filename)
    assert "<" not in sanitized
    assert ">" not in sanitized


def test_is_valid_url():
    """Test URL validation."""
    assert is_valid_url("https://example.com")
    assert is_valid_url("http://localhost:8000")
    assert not is_valid_url("not a url")


def test_hash_string():
    """Test string hashing."""
    hash1 = hash_string("test")
    hash2 = hash_string("test")
    assert hash1 == hash2
    assert len(hash1) == 64
