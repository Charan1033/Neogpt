"""Logging configuration and utilities for NeoGPT.

Provides structured logging with file rotation and multiple log levels.
"""

import sys
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any

from loguru import logger

from config import get_settings

_logged_components: set[str] = set()
_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


def setup_logger(
    component: str | None = None,
    level: str | None = None,
    log_path: str | None = None,
) -> None:
    """Set up logger with configuration from settings.
    
    Args:
        component: Component name for specific logging
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        log_path: Custom log file path
    """
    global _logged_components
    
    settings = get_settings()
    log_level = level or settings.logging.level
    log_dir = Path(log_path or settings.logging.log_path)
    
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logger.remove()
    
    logger.add(
        sys.stderr,
        format=settings.logging.format,
        level=log_level,
        colorize=True,
        backtrace=True,
        diagnose=True,
    )
    
    logger.add(
        log_dir / "neogpt_{time:YYYY-MM-DD}.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
        level=log_level,
        rotation=settings.logging.rotation,
        retention=settings.logging.retention,
        compression="zip",
        backtrace=True,
        diagnose=True,
    )
    
    logger.add(
        log_dir / "error_{time:YYYY-MM-DD}.log",
        level="ERROR",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
        rotation=settings.logging.rotation,
        retention=settings.logging.retention,
        compression="zip",
        backtrace=True,
        diagnose=True,
    )
    
    if component and component not in _logged_components:
        _logged_components.add(component)
        logger.info(f"Logger initialized for component: {component}")


@lru_cache()
def get_logger(name: str = "neogpt") -> logger:
    """Get a logger instance.
    
    Args:
        name: Logger name (typically module name)
        
    Returns:
        Configured logger instance
    """
    settings = get_settings()
    log_dir = Path(settings.logging.log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    component_logger = logger.bind(name=name)
    
    if name not in _logged_components:
        _logged_components.add(name)
        logger.info(f"Logger initialized for: {name}")
    
    return component_logger


class LoggerMixin:
    """Mixin class to add logging capabilities to any class."""
    
    @property
    def logger(self) -> logger:
        """Get logger for this class."""
        name = f"{self.__class__.__module__}.{self.__class__.__name__}"
        return get_logger(name)


class StructuredLogger:
    """Structured logger with context support."""
    
    def __init__(self, component: str, extra: dict[str, Any] | None = None):
        """Initialize structured logger.
        
        Args:
            component: Component name
            extra: Additional context to include in all logs
        """
        self.component = component
        self.extra = extra or {}
        self._logger = get_logger(component)
    
    def _build_context(self, **kwargs: Any) -> dict[str, Any]:
        """Build logging context with extra fields."""
        context = {"component": self.component, **self.extra, **kwargs}
        request_id = _request_id.get()
        if request_id:
            context["request_id"] = request_id
        return context
    
    def debug(self, message: str, **kwargs: Any) -> None:
        """Log debug message."""
        self._logger.debug(message, **self._build_context(**kwargs))
    
    def info(self, message: str, **kwargs: Any) -> None:
        """Log info message."""
        self._logger.info(message, **self._build_context(**kwargs))
    
    def warning(self, message: str, **kwargs: Any) -> None:
        """Log warning message."""
        self._logger.warning(message, **self._build_context(**kwargs))
    
    def error(self, message: str, **kwargs: Any) -> None:
        """Log error message."""
        self._logger.error(message, **self._build_context(**kwargs))
    
    def critical(self, message: str, **kwargs: Any) -> None:
        """Log critical message."""
        self._logger.critical(message, **self._build_context(**kwargs))
    
    def exception(self, message: str, **kwargs: Any) -> None:
        """Log exception with traceback."""
        self._logger.exception(message, **self._build_context(**kwargs))


def set_request_id(request_id: str | None) -> None:
    """Set request ID for correlation.
    
    Args:
        request_id: Request identifier
    """
    _request_id.set(request_id)


def get_request_id() -> str | None:
    """Get current request ID."""
    return _request_id.get()


class RequestContextLogger:
    """Context manager for request-scoped logging."""
    
    def __init__(self, request_id: str):
        """Initialize with request ID.
        
        Args:
            request_id: Unique request identifier
        """
        self.request_id = request_id
        self._token = None
    
    def __enter__(self) -> "RequestContextLogger":
        """Enter context and set request ID."""
        self._token = _request_id.set(self.request_id)
        return self
    
    def __exit__(self, *args: Any) -> None:
        """Exit context and clear request ID."""
        if self._token is not None:
            _request_id.reset(self._token)


class PerformanceLogger:
    """Logger for performance metrics."""
    
    def __init__(self, component: str):
        """Initialize performance logger.
        
        Args:
            component: Component name for logging
        """
        self.logger = StructuredLogger(component, {"type": "performance"})
    
    def log_metric(
        self,
        metric_name: str,
        value: float,
        unit: str = "",
        tags: dict[str, str] | None = None,
    ) -> None:
        """Log a performance metric.
        
        Args:
            metric_name: Name of the metric
            value: Metric value
            unit: Unit of measurement
            tags: Additional tags for the metric
        """
        self.logger.info(
            f"Metric: {metric_name}={value}{unit}",
            metric_name=metric_name,
            value=value,
            unit=unit,
            tags=tags or {},
        )
    
    def log_duration(
        self,
        operation: str,
        duration_ms: float,
        tags: dict[str, str] | None = None,
    ) -> None:
        """Log operation duration.
        
        Args:
            operation: Name of the operation
            duration_ms: Duration in milliseconds
            tags: Additional tags
        """
        self.log_metric(
            f"{operation}_duration",
            duration_ms,
            "ms",
            tags={"operation": operation, **(tags or {})},
        )
