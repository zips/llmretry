import asyncio
import email.utils

import pytest

import llmretry
from llmretry import backoff, call, is_transient, retry, retry_after, status_of


class ApiError(Exception):
    def __init__(self, status, headers=None, retry_after=None):
        super().__init__(f"HTTP {status}")
        self.status_code = status
        self.response = type("Response", (), {"status_code": status, "headers": headers or {}})()
        if retry_after is not None:
            self.retry_after = retry_after


class Flaky:
    """Fails with the given errors in turn, then succeeds."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    def __call__(self, value="ok"):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return value


def quick(**options):
    """Retry settings that never really sleep and record how long each wait would have been."""
    waits = []
    return waits, dict(sleep=waits.append, rng=lambda: 1.0, **options)


def test_which_errors_are_worth_retrying():
    assert all(is_transient(ApiError(code)) for code in (408, 429, 500, 502, 503, 504, 529))
    assert not any(is_transient(ApiError(code)) for code in (400, 401, 403, 404, 422))
    assert is_transient(ConnectionError()) and is_transient(TimeoutError()) and is_transient(ConnectionResetError())
    assert not is_transient(ValueError("bad prompt")) and not is_transient(KeyError("x"))


def test_status_is_found_wherever_the_library_put_it():
    assert status_of(ApiError(429)) == 429
    assert status_of(type("E", (Exception,), {"status": 503})()) == 503
    assert status_of(type("E", (Exception,), {"code": 500})()) == 500
    assert status_of(type("E", (Exception,), {"code": "rate_limit_exceeded"})()) is None
    only_response = type("E", (Exception,), {"response": type("R", (), {"status_code": 502})()})()
    assert status_of(only_response) == 502 and is_transient(only_response)
    assert status_of(ValueError()) is None


def test_retries_until_it_succeeds_with_doubling_backoff():
    flaky = Flaky(ApiError(429), ApiError(503), ApiError(500))
    waits, options = quick(base=1, max_delay=60)
    assert retry(**options)(flaky)("answer") == "answer"
    assert flaky.calls == 4
    assert waits == [1, 2, 4]


def test_gives_up_after_the_last_attempt_and_raises_the_real_error():
    last = ApiError(503)
    flaky = Flaky(ApiError(429), ApiError(429), last)
    waits, options = quick(attempts=3)
    with pytest.raises(ApiError) as caught:
        retry(**options)(flaky)()
    assert caught.value is last
    assert flaky.calls == 3 and len(waits) == 2


def test_permanent_errors_are_not_retried():
    for error in (ApiError(400), ApiError(401), ValueError("bad")):
        flaky = Flaky(error)
        waits, options = quick()
        with pytest.raises(type(error)):
            retry(**options)(flaky)()
        assert flaky.calls == 1 and waits == []


def test_the_server_retry_after_wins_over_backoff_but_is_capped():
    flaky = Flaky(ApiError(429, {"retry-after": "7"}), ApiError(429, {"retry-after-ms": "250"}), ApiError(429, retry_after=3), ApiError(429, {"Retry-After": "900"}))
    waits, options = quick(max_delay=30)
    retry(**options)(flaky)()
    assert waits == [7, 0.25, 3, 30]


def test_retry_after_header_formats():
    assert retry_after(ApiError(429, {"retry-after": "12"})) == 12
    assert retry_after(ApiError(429, {"retry-after": "1.5"})) == 1.5
    when = email.utils.formatdate(1_000_090, usegmt=True)
    assert retry_after(ApiError(429, {"retry-after": when}), now=lambda: 1_000_000) == 90
    assert retry_after(ApiError(429, {"retry-after": when}), now=lambda: 2_000_000) == 0
    assert retry_after(ApiError(429, {"retry-after": "soon"})) is None
    assert retry_after(ApiError(429)) is None and retry_after(ValueError()) is None


def test_backoff_is_jittered_and_capped():
    assert backoff(0, 1, 60, rng=lambda: 1.0) == 1
    assert backoff(3, 1, 60, rng=lambda: 1.0) == 8
    assert backoff(10, 1, 60, rng=lambda: 1.0) == 60
    assert backoff(3, 0.5, 60, rng=lambda: 0.5) == 2
    samples = {backoff(4, 1, 60) for _ in range(200)}
    assert len(samples) > 100 and all(0 <= s <= 16 for s in samples)


def test_deadline_stops_before_a_wait_that_would_pass_it():
    now = [0.0]
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    flaky = Flaky(*[ApiError(503)] * 10)
    with pytest.raises(ApiError):
        retry(attempts=10, base=1, deadline=10, sleep=sleep, rng=lambda: 1.0, clock=lambda: now[0])(flaky)()
    assert waits == [1, 2, 4], "the next wait of 8 seconds would end at 15, past the deadline"


def test_on_retry_sees_each_attempt_and_custom_rules_apply():
    seen = []
    flaky = Flaky(KeyError("a"), KeyError("b"))
    waits, options = quick(retry_on=lambda error: isinstance(error, KeyError), on_retry=lambda n, delay, error: seen.append((n, delay, str(error))))
    assert retry(**options)(flaky)() == "ok"
    assert seen == [(1, 1, "'a'"), (2, 2, "'b'")]


def test_decorator_forms_and_call_helper():
    @retry
    def plain():
        """Docstring kept."""
        return 1

    assert plain() == 1 and plain.__name__ == "plain" and plain.__doc__ == "Docstring kept."
    flaky = Flaky(ApiError(500))
    assert call(flaky, "value", sleep=lambda s: None) == "value"
    for bad in ({"attempts": 0}, {"base": -1}):
        with pytest.raises(ValueError):
            retry(**bad)(lambda: 1)()


def test_async_functions_are_retried_too():
    waits = []
    state = {"calls": 0}

    async def sleep(seconds):
        waits.append(seconds)

    @retry(attempts=4, sleep=sleep, rng=lambda: 1.0)
    async def ask(prompt):
        state["calls"] += 1
        if state["calls"] < 3:
            raise ApiError(529)
        return prompt.upper()

    assert asyncio.run(ask("hi")) == "HI"
    assert state["calls"] == 3 and waits == [1, 2]

    @retry(sleep=sleep)
    async def broken():
        raise ApiError(401)

    with pytest.raises(ApiError):
        asyncio.run(broken())
    assert llmretry.inspect.iscoroutinefunction(ask)
