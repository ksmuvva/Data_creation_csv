"""Retry logic with exponential backoff."""

import asyncio
from dataclasses import dataclass
from typing import TypeVar, Callable, Any
from functools import wraps

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

T = TypeVar("T")


@dataclass
class RetryConfig:
    """Configuration for retry behavior."""

    max_attempts: int = 4
    min_wait: float = 2.0
    max_wait: float = 16.0
    retry_on: tuple[type[Exception], ...] = (Exception,)


def with_retry(config: RetryConfig | None = None):
    """Decorator for adding retry logic with exponential backoff.

    Args:
        config: Retry configuration. Uses defaults if not provided.

    Returns:
        Decorated function with retry logic.
    """
    if config is None:
        config = RetryConfig()

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @retry(
            stop=stop_after_attempt(config.max_attempts),
            wait=wait_exponential(
                multiplier=1, min=config.min_wait, max=config.max_wait
            ),
            retry=retry_if_exception_type(config.retry_on),
        )
        @wraps(func)
        async def async_wrapper(*args: Any, **kwargs: Any) -> T:
            return await func(*args, **kwargs)

        @retry(
            stop=stop_after_attempt(config.max_attempts),
            wait=wait_exponential(
                multiplier=1, min=config.min_wait, max=config.max_wait
            ),
            retry=retry_if_exception_type(config.retry_on),
        )
        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> T:
            return func(*args, **kwargs)

        if asyncio.iscoroutinefunction(func):
            return async_wrapper  # type: ignore
        return sync_wrapper  # type: ignore

    return decorator
