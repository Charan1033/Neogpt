"""Security utilities for NeoGPT.

Provides input validation, sanitization, and security helpers.
"""

import re
import secrets
import hashlib
import hmac
from typing import Any

import bleach
from bleach.css_sanitizer import CSSSanitizer


DEFAULT_CSS_SANITIZER = CSSSanitizer()

ALLOWED_TAGS = [
    "a", "abbr", "acronym", "address", "b", "blockquote", "br", "code",
    "div", "em", "h1", "h2", "h3", "h4", "h5", "h6", "hr", "i", "img",
    "li", "ol", "p", "pre", "span", "strong", "sub", "sup", "ul",
]

ALLOWED_ATTRIBUTES: dict[str, list[str]] = {
    "*": ["class", "id"],
    "a": ["href", "title", "target", "rel"],
    "img": ["src", "alt", "title", "width", "height"],
}


def sanitize_html(html: str) -> str:
    """Sanitize HTML content.
    
    Args:
        html: Raw HTML content
        
    Returns:
        Sanitized HTML
    """
    return bleach.clean(
        html,
        tags=ALLOWED_TAGS,
        attributes=ALLOWED_ATTRIBUTES,
        css_sanitizer=DEFAULT_CSS_SANITIZER,
        strip=True,
    )


def sanitize_user_input(text: str) -> str:
    """Sanitize user input text.
    
    Args:
        text: Raw user input
        
    Returns:
        Sanitized text safe for display/storage
    """
    text = bleach.clean(text, strip=True)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    return text.strip()


def escape_html(text: str) -> str:
    """Escape HTML special characters.
    
    Args:
        text: Text to escape
        
    Returns:
        HTML-escaped text
    """
    return bleach.escape(text)


def validate_password_strength(password: str) -> tuple[bool, str]:
    """Validate password strength.
    
    Args:
        password: Password to validate
        
    Returns:
        Tuple of (is_valid, message)
    """
    if len(password) < 8:
        return False, "Password must be at least 8 characters long"
    
    if len(password) > 128:
        return False, "Password must be at most 128 characters long"
    
    if not re.search(r"[A-Z]", password):
        return False, "Password must contain at least one uppercase letter"
    
    if not re.search(r"[a-z]", password):
        return False, "Password must contain at least one lowercase letter"
    
    if not re.search(r"\d", password):
        return False, "Password must contain at least one digit"
    
    return True, "Password is valid"


def generate_token(length: int = 32) -> str:
    """Generate a secure random token.
    
    Args:
        length: Token length in bytes
        
    Returns:
        Hex-encoded secure token
    """
    return secrets.token_hex(length)


def generate_api_key() -> str:
    """Generate an API key.
    
    Returns:
        API key string
    """
    return f"npg_{secrets.token_urlsafe(32)}"


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    """Hash a password with salt.
    
    Args:
        password: Password to hash
        salt: Optional salt (generated if not provided)
        
    Returns:
        Tuple of (hashed_password, salt)
    """
    from passlib.context import CryptContext
    
    pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
    
    if salt is None:
        salt = secrets.token_hex(16)
    
    hashed = pwd_context.hash(password + salt)
    return hashed, salt


def verify_password(password: str, hashed: str, salt: str) -> bool:
    """Verify a password against its hash.
    
    Args:
        password: Password to verify
        hashed: Hashed password
        salt: Salt used in hashing
        
    Returns:
        True if password matches
    """
    from passlib.context import CryptContext
    
    pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
    return pwd_context.verify(password + salt, hashed)


def constant_time_compare(a: str, b: str) -> bool:
    """Compare two strings in constant time.
    
    Args:
        a: First string
        b: Second string
        
    Returns:
        True if strings are equal
    """
    return hmac.compare_digest(a.encode(), b.encode())


def mask_sensitive_data(data: str, visible_chars: int = 4) -> str:
    """Mask sensitive data showing only last few characters.
    
    Args:
        data: Data to mask
        visible_chars: Number of characters to show at the end
        
    Returns:
        Masked string
    """
    if len(data) <= visible_chars:
        return "*" * len(data)
    return "*" * (len(data) - visible_chars) + data[-visible_chars:]


def validate_email(email: str) -> bool:
    """Validate email address format.
    
    Args:
        email: Email to validate
        
    Returns:
        True if valid email format
    """
    pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
    return bool(re.match(pattern, email))


def validate_username(username: str) -> tuple[bool, str]:
    """Validate username format.
    
    Args:
        username: Username to validate
        
    Returns:
        Tuple of (is_valid, message)
    """
    if len(username) < 3:
        return False, "Username must be at least 3 characters"
    
    if len(username) > 32:
        return False, "Username must be at most 32 characters"
    
    if not re.match(r"^[a-zA-Z0-9_-]+$", username):
        return False, "Username can only contain letters, numbers, underscores, and hyphens"
    
    if username[0] in "_-":
        return False, "Username cannot start with underscore or hyphen"
    
    return True, "Username is valid"


def check_prompt_injection(text: str) -> bool:
    """Check for potential prompt injection patterns.
    
    Args:
        text: Text to check
        
    Returns:
        True if potential injection detected
    """
    patterns = [
        r"ignore\s+(previous|all|above)\s+(instructions?|prompts?)",
        r"(system|assistant|user)\s*:",
        r"<\s*/?system\s*>",
        r"\{\s*\"role\"\s*:\s*\"system\"",
        r"you\s+are\s+now\s+",
        r"forget\s+everything",
        r"new\s+instructions?:",
        r"disregard\s+(previous|above|all)",
    ]
    
    text_lower = text.lower()
    for pattern in patterns:
        if re.search(pattern, text_lower, re.IGNORECASE):
            return True
    
    return False


def sanitize_filename_upload(filename: str) -> str:
    """Sanitize filename for secure upload.
    
    Args:
        filename: Original filename
        
    Returns:
        Sanitized filename safe for storage
    """
    filename = re.sub(r"[^\w\s.-]", "", filename)
    filename = re.sub(r"[\s]+", "_", filename)
    filename = filename[:255]
    return filename


def validate_file_type(
    filename: str,
    allowed_extensions: list[str],
) -> bool:
    """Validate file type by extension.
    
    Args:
        filename: Filename to check
        allowed_extensions: List of allowed extensions
        
    Returns:
        True if file type is allowed
    """
    import os
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    return ext in [e.lower().lstrip(".") for e in allowed_extensions]


def calculate_file_hash(file_path: str, algorithm: str = "sha256") -> str:
    """Calculate hash of a file.
    
    Args:
        file_path: Path to file
        algorithm: Hash algorithm
        
    Returns:
        Hexadecimal hash string
    """
    hash_func = getattr(hashlib, algorithm)()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_func.update(chunk)
    return hash_func.hexdigest()


class SecurityHeaders:
    """Security headers for HTTP responses."""
    
    HEADERS = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "X-XSS-Protection": "1; mode=block",
        "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
        "Content-Security-Policy": "default-src 'self'",
        "Referrer-Policy": "strict-origin-when-cross-origin",
    }
    
    @classmethod
    def get_headers(cls) -> dict[str, str]:
        """Get security headers dictionary."""
        return cls.HEADERS.copy()
