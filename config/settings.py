"""Settings management for NeoGPT.

Supports YAML, JSON, environment variables, and CLI arguments.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class AppConfig(BaseModel):
    """Application configuration."""
    name: str = "NeoGPT"
    version: str = "1.0.0"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = ["http://localhost:3000"]
    workers: int = 1


class DatabaseConfig(BaseModel):
    """Database configuration."""
    type: str = "sqlite"
    path: str = "./data/neogpt.db"
    pool_size: int = 10
    max_overflow: int = 20
    echo: bool = False


class VectorStoreConfig(BaseModel):
    """Vector store configuration."""
    type: str = "faiss"
    dimension: int = 768
    index_type: str = "FlatIP"
    save_path: str = "./data/vectors"


class EmbeddingsConfig(BaseModel):
    """Embeddings configuration."""
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 32
    dimension: int = 384
    cache_path: str = "./data/embeddings_cache"


class TokenizerConfig(BaseModel):
    """Tokenizer configuration."""
    type: str = "gpt2"
    vocab_size: int = 50257
    max_length: int = 2048
    padding: str = "max_length"
    truncation: bool = True


class ModelConfig(BaseModel):
    """Language model configuration."""
    name: str = "gpt2"
    device: str = "cuda"
    dtype: str = "float16"
    max_length: int = 2048
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    do_sample: bool = True


class SearchConfig(BaseModel):
    """Search configuration."""
    provider: str = "google"
    api_key: str = ""
    cse_id: str = ""
    num_results: int = 10
    language: str = "en"
    safe_search: bool = True
    fallback_providers: list[str] = ["duckduckgo", "bing"]
    cache_ttl: int = 3600


class ScraperConfig(BaseModel):
    """Web scraper configuration."""
    timeout: int = 30
    max_retries: int = 3
    retry_delay: int = 2
    max_pages: int = 20
    parallel_workers: int = 5
    user_agent: str = "Mozilla/5.0 (compatible; NeoGPT/1.0)"
    extract_images: bool = False


class RAGConfig(BaseModel):
    """RAG configuration."""
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 5
    rerank_top_k: int = 3
    min_score: float = 0.5
    max_context_length: int = 2048


class MemoryConfig(BaseModel):
    """Memory configuration."""
    short_term_limit: int = 10
    summary_max_length: int = 256
    compression_threshold: int = 2048
    user_preferences_ttl: int = 86400


class AuthConfig(BaseModel):
    """Authentication configuration."""
    secret_key: str = "change-me-in-production"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7


class RateLimitConfig(BaseModel):
    """Rate limiting configuration."""
    enabled: bool = True
    requests_per_minute: int = 60
    burst_size: int = 10


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: str = "INFO"
    format: str = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    rotation: str = "500 MB"
    retention: str = "7 days"
    log_path: str = "./logs"


class CacheConfig(BaseModel):
    """Cache configuration."""
    type: str = "memory"
    max_size: int = 1000
    ttl: int = 3600


class PersonaConfig(BaseModel):
    """Persona configuration."""
    id: str
    name: str
    description: str
    system_prompt: str


class PersonasConfig(BaseModel):
    """Personas configuration."""
    default: str = "assistant"
    available: list[PersonaConfig] = []


class Settings(BaseModel):
    """Main settings class combining all configurations."""
    app: AppConfig = Field(default_factory=AppConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    scraper: ScraperConfig = Field(default_factory=ScraperConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    personas: PersonasConfig = Field(default_factory=PersonasConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Settings":
        """Load settings from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls(**data)

    @classmethod
    def from_json(cls, path: str | Path) -> "Settings":
        """Load settings from JSON file."""
        import json
        with open(path) as f:
            data = json.load(f)
        return cls(**data)

    def to_yaml(self, path: str | Path) -> None:
        """Save settings to YAML file."""
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False)

    def to_json(self, path: str | Path) -> None:
        """Save settings to JSON file."""
        import json
        with open(path, "w") as f:
            json.dump(self.model_dump(), f, indent=2)

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings from environment variables."""
        return cls(
            app=AppConfig(
                name=os.getenv("APP_NAME", "NeoGPT"),
                version=os.getenv("APP_VERSION", "1.0.0"),
                debug=os.getenv("APP_DEBUG", "false").lower() == "true",
                host=os.getenv("APP_HOST", "0.0.0.0"),
                port=int(os.getenv("APP_PORT", "8000")),
            ),
            auth=AuthConfig(
                secret_key=os.getenv("AUTH_SECRET_KEY", "change-me-in-production"),
            ),
            search=SearchConfig(
                api_key=os.getenv("GOOGLE_API_KEY", ""),
                cse_id=os.getenv("GOOGLE_CSE_ID", ""),
            ),
        )


def _find_config_file() -> Path | None:
    """Find the first available config file."""
    candidates = [
        Path("config/settings.yaml"),
        Path("config/settings.yml"),
        Path("settings.yaml"),
        Path(".neogpt.yaml"),
        Path.home() / ".neogpt" / "settings.yaml",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    config_path = os.getenv("CONFIG_PATH")
    
    if config_path:
        path = Path(config_path)
        if path.suffix in [".yaml", ".yml"]:
            return Settings.from_yaml(path)
        elif path.suffix == ".json":
            return Settings.from_json(path)
    
    auto_path = _find_config_file()
    if auto_path:
        if auto_path.suffix in [".yaml", ".yml"]:
            return Settings.from_yaml(auto_path)
        elif auto_path.suffix == ".json":
            return Settings.from_json(auto_path)
    
    return Settings.from_env()
