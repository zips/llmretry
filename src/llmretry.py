"""llmretry: retry LLM API calls the right way.

Model APIs fail in two ways. Rate limits and overloaded servers go away if
you wait; a bad request or a wrong key never will. llmretry retries only the
first kind, waits the time the server asked for when it says so, backs off
exponentially with jitter otherwise, and gives up after a number of attempts
or a deadline. It works with any client library, sync or async.

    from llmretry import retry

    @retry(attempts=5)
    def ask(prompt):
        return client.chat.completions.create(...)

Standard library only.
"""

from __future__ import annotations

import asyncio
import email.utils
import functools
import inspect
import random
import time
from typing import Any, Callable

__version__ = "0.1.0"

# Request timeout, conflict, too early, rate limited, server errors, and 529 (overloaded).
RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})


def status_of(error: BaseException) -> int | None:
    """The HTTP status attached to an exception, wherever the client library put it."""
    response = getattr(error, "response", None)
    for holder in (error, response):
        for name in ("status_code", "status", "code"):
            value = getattr(holder, name, None)
            if isinstance(value, int) and 100 <= value <= 599:
                return value
    return None


def is_transient(error: BaseException) -> bool:
    """True for failures worth retrying: rate limits, server errors, timeouts and dropped connections."""
    status = status_of(error)
    if status is not None:
        return status in RETRY_STATUS
    return isinstance(error, (ConnectionError, TimeoutError, asyncio.TimeoutError))


def retry_after(error: BaseException, now: Callable[[], float] = time.time) -> float | None:
    """Seconds the server asked us to wait, from a Retry-After header or attribute, if it gave one."""
    direct = getattr(error, "retry_after", None)
    if isinstance(direct, (int, float)) and direct >= 0:
        return float(direct)
    headers = getattr(getattr(error, "response", None), "headers", None) or getattr(error, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None
    millis = headers.get("retry-after-ms")
    value = headers.get("retry-after") or headers.get("Retry-After")
    try:
        if millis is not None:
            return max(0.0, float(millis) / 1000)
        if value is None:
            return None
        return max(0.0, float(value))
    except (TypeError, ValueError):
        pass
    try:
        return max(0.0, email.utils.parsedate_to_datetime(str(value)).timestamp() - now())
    except (TypeError, ValueError):
        return None


def backoff(attempt: int, base: float, max_delay: float, rng: Callable[[], float] = random.random) -> float:
    """Exponential backoff with full jitter: a random wait up to base * 2^attempt, capped.

    Jitter matters: without it, every client that was rate limited together
    retries together and is rate limited again.
    """
    return rng() * min(max_delay, base * (2**attempt))


class _Plan:
    """Decides, after each failure, whether to try again and how long to wait."""

    def __init__(self, attempts, base, max_delay, deadline, retry_on, on_retry, rng, clock):
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        if base < 0 or max_delay < 0:
            raise ValueError("base and max_delay cannot be negative")
        self.attempts, self.base, self.max_delay, self.deadline = attempts, base, max_delay, deadline
        self.retry_on, self.on_retry, self.rng, self.clock = retry_on, on_retry, rng, clock
        self.started = clock()

    def wait_for(self, error: BaseException, attempt: int) -> float | None:
        """The delay before the next try, or None to give up and re-raise."""
        if attempt + 1 >= self.attempts or not self.retry_on(error):
            return None
        asked = retry_after(error)
        delay = min(asked, self.max_delay) if asked is not None else backoff(attempt, self.base, self.max_delay, self.rng)
        if self.deadline is not None and self.clock() - self.started + delay > self.deadline:
            return None
        if self.on_retry:
            self.on_retry(attempt + 1, delay, error)
        return delay


def retry(
    fn: Callable | None = None,
    *,
    attempts: int = 5,
    base: float = 1.0,
    max_delay: float = 60.0,
    deadline: float | None = None,
    retry_on: Callable[[BaseException], bool] = is_transient,
    on_retry: Callable[[int, float, BaseException], Any] | None = None,
    sleep: Callable[[float], Any] | None = None,
    rng: Callable[[], float] = random.random,
    clock: Callable[[], float] = time.monotonic,
):
    """Decorate a function so transient failures are retried.

    attempts   total tries, including the first
    base       the first backoff ceiling in seconds; it doubles each retry
    max_delay  the longest single wait, also applied to a server's Retry-After
    deadline   give up when the next wait would pass this many seconds in total
    retry_on   decides which exceptions are worth retrying; default is_transient
    on_retry   called as on_retry(attempt_number, delay, error) before each wait

    Works on plain and async functions, with or without arguments:
    ``@retry`` or ``@retry(attempts=3)``. The last error is re-raised unchanged.
    """

    def decorate(target: Callable) -> Callable:
        if inspect.iscoroutinefunction(target):

            @functools.wraps(target)
            async def async_wrapper(*args, **kwargs):
                plan = _Plan(attempts, base, max_delay, deadline, retry_on, on_retry, rng, clock)
                attempt = 0
                while True:
                    try:
                        return await target(*args, **kwargs)
                    except Exception as error:
                        delay = plan.wait_for(error, attempt)
                        if delay is None:
                            raise
                    await (sleep or asyncio.sleep)(delay)
                    attempt += 1

            return async_wrapper

        @functools.wraps(target)
        def wrapper(*args, **kwargs):
            plan = _Plan(attempts, base, max_delay, deadline, retry_on, on_retry, rng, clock)
            attempt = 0
            while True:
                try:
                    return target(*args, **kwargs)
                except Exception as error:
                    delay = plan.wait_for(error, attempt)
                    if delay is None:
                        raise
                (sleep or time.sleep)(delay)
                attempt += 1

        return wrapper

    return decorate(fn) if callable(fn) else decorate


def call(fn: Callable, *args, **options):
    """Run ``fn(*args)`` once with retries, without decorating it: ``call(client.create, request, attempts=3)``."""
    return retry(**options)(fn)(*args)
