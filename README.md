# llmretry

[![CI](https://github.com/zips/llmretry/actions/workflows/ci.yml/badge.svg)](https://github.com/zips/llmretry/actions/workflows/ci.yml)

Retry LLM API calls the right way.

Model APIs fail in two ways. Rate limits (429) and overloaded servers (5xx) go away if you wait. A bad request or a wrong API key never will, and retrying it only burns time and money. llmretry retries the first kind and fails fast on the second. It waits as long as the server asks when there is a `Retry-After` header, backs off with jitter when there is not, and stops after a set number of attempts or a deadline. It works with any client library, sync or async. Python, standard library only, one file.

```python
from llmretry import retry

@retry(attempts=5)
def ask(prompt):
    return client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}])
```

## Install

```bash
pip install git+https://github.com/zips/llmretry
```

Or copy `src/llmretry.py` into your project. It has no dependencies.

## Use

```python
from llmretry import retry, call

@retry                                   # defaults: 5 attempts, 1 s base, 60 s cap
def embed(texts): ...

@retry(attempts=8, base=0.5, max_delay=30, deadline=120)
async def ask(prompt): ...               # async functions work the same way

result = call(client.responses.create, request, attempts=3)   # one call, no decorator
```

Log each retry:

```python
@retry(on_retry=lambda attempt, delay, error: log.warning("retry %d in %.1fs: %s", attempt, delay, error))
def ask(prompt): ...
```

| Option | Default | Meaning |
| --- | --- | --- |
| `attempts` | 5 | Total tries, including the first |
| `base` | 1.0 | First backoff ceiling in seconds; it doubles on each retry |
| `max_delay` | 60.0 | Longest single wait. Also caps a server's `Retry-After` |
| `deadline` | none | Give up when the next wait would pass this many seconds in total |
| `retry_on` | `is_transient` | A function that decides whether an exception is worth retrying |
| `on_retry` | none | Called before each wait with the attempt number, the delay and the error |

When it gives up, the last error is raised unchanged, so your existing `except` clauses still work.

## What counts as worth retrying

| Retried | Not retried |
| --- | --- |
| HTTP 429 rate limited | HTTP 400 bad request |
| HTTP 500, 502, 503, 504 | HTTP 401, 403 wrong or missing key |
| HTTP 529 overloaded | HTTP 404, 422 |
| HTTP 408, 409, 425 | Any other exception, such as `ValueError` |
| `ConnectionError`, `TimeoutError` | |

The status code is read from the exception wherever the client library keeps it: `error.status_code`, `error.status`, `error.code` or the same fields on `error.response`. Those are the places the OpenAI and Anthropic SDKs, `httpx`, `requests` and `urllib` use, so none of them needs importing. The tests use stand-in errors with the same fields, not those libraries themselves.

To change the rule, pass your own:

```python
@retry(retry_on=lambda error: isinstance(error, MyRateLimitError))
```

## How long it waits

1. If the error carries `Retry-After` (seconds or an HTTP date), `retry-after-ms`, or a `retry_after` attribute, it waits that long, up to `max_delay`.
2. Otherwise it waits a random time between zero and `base * 2^attempt`, up to `max_delay`.

The randomness is deliberate. Without it, every worker that hit the rate limit together retries together and hits it again.

## Limits

- Retrying a call that already reached the model may run it twice. That is harmless for reads, but think before wrapping a tool call that sends an email or charges a card.
- It retries one call. It does not limit how many calls you make per minute; for that you need a rate limiter.
- A streamed response that fails halfway is retried from the start, and only if the failure is raised inside the decorated function.
- Client libraries often retry on their own. If yours does, lower its retry count or you will multiply the two.

## Develop

```bash
pip install -e ".[dev]"
pytest
```

MIT licensed.
