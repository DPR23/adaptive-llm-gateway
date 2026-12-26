from __future__ import annotations

import asyncio

import pytest

from llmgate.errors import (
    ProviderError,
    ProviderRateLimited,
    ProviderTimeout,
    ProviderUnavailable,
)
from llmgate.interfaces import Provider
from llmgate.providers import MockProvider
from llmgate.types import Message, ProviderRequest, StreamChunk


class FakeSleep:
    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def request(text: str = "What is a circuit breaker?", max_tokens: int = 500) -> ProviderRequest:
    return ProviderRequest("mock-small", (Message(role="user", content=text),), max_tokens)


async def drain(provider: MockProvider) -> list[StreamChunk]:
    return [chunk async for chunk in provider.stream(request())]


def test_satisfies_the_provider_protocol() -> None:
    assert isinstance(MockProvider("m"), Provider)


@pytest.mark.parametrize(
    "options",
    [{"latency": 5}, {"failure_rate": 1.5}, {"failure_kind": "gremlins"}, {"tokens_per_s": 0}],
)
def test_bad_options_are_rejected(options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=next(iter(options))):
        MockProvider("m", **options)


async def test_answer_uses_the_prompt_and_counts_tokens() -> None:
    completion = await MockProvider("m").complete(request("What is a circuit breaker?"))
    assert "What is a circuit breaker?" in completion.text
    assert completion.finish_reason == "stop"
    assert completion.usage.prompt_tokens == 7  # 26 characters
    assert completion.usage.completion_tokens == -(-len(completion.text) // 4)


async def test_stream_and_complete_agree() -> None:
    provider = MockProvider("m")
    completion = await provider.complete(request())
    *chunks, last = await drain(provider)
    assert "".join(chunk.delta for chunk in chunks) == completion.text
    assert (last.finish_reason, last.usage) == ("stop", completion.usage)
    assert len(chunks) == completion.usage.completion_tokens


async def test_max_tokens_truncates() -> None:
    completion = await MockProvider("m").complete(request(max_tokens=5))
    assert completion.finish_reason == "length"
    assert completion.usage.completion_tokens == 5
    assert len(completion.text) == 20


async def test_pacing() -> None:
    sleep = FakeSleep()
    provider = MockProvider("m", sleep=sleep, latency_ms=100, tokens_per_s=50)
    tokens = (await provider.complete(request())).usage.completion_tokens
    assert sleep.waits == [pytest.approx(0.1 + tokens / 50)]
    sleep.waits.clear()
    await drain(provider)
    assert sleep.waits == [pytest.approx(0.1)] + [pytest.approx(0.02)] * (tokens - 1)


async def test_jitter_stays_in_range_and_varies() -> None:
    sleep = FakeSleep()
    provider = MockProvider("m", sleep=sleep, latency_ms=100, latency_jitter=0.2, seed=1)
    for _ in range(200):
        await provider.complete(request())
    assert 0.08 <= min(sleep.waits) < 0.085
    assert 0.115 < max(sleep.waits) <= 0.12


async def outcomes(provider: MockProvider, calls: int = 200) -> list[str]:
    results = []
    for _ in range(calls):
        try:
            results.append(str(len(await drain(provider))))
        except ProviderError as exc:
            results.append(exc.message)
    return results


async def test_failure_rates_are_respected_and_repeatable_with_a_seed() -> None:
    def make(seed: int) -> MockProvider:
        return MockProvider("m", failure_rate=0.3, mid_stream_failure_rate=0.3, seed=seed)

    first = await outcomes(make(7))
    assert first == await outcomes(make(7))
    assert first != await outcomes(make(8))
    # Expected 60 of 200, and 42 of 200 (a drop needs a call that did not already fail).
    assert 40 <= first.count("m: injected") <= 80
    assert 25 <= first.count("m: injected mid-stream drop") <= 62


async def test_concurrency_does_not_change_the_nth_call() -> None:
    async def attempt(provider: MockProvider) -> bool:
        try:
            await provider.complete(request())
        except ProviderUnavailable:
            return False
        return True

    one = MockProvider("m", failure_rate=0.5, seed=3)
    other = MockProvider("m", failure_rate=0.5, seed=3)
    in_turn = [await attempt(one) for _ in range(50)]
    assert in_turn == await asyncio.gather(*(attempt(other) for _ in range(50)))
    assert len(set(in_turn)) == 2


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("unavailable", ProviderUnavailable),
        ("timeout", ProviderTimeout),
        ("rate_limited", ProviderRateLimited),
    ],
)
async def test_failure_kinds(kind: str, expected: type[ProviderError]) -> None:
    provider = MockProvider("m", failure_rate=1, failure_kind=kind)
    with pytest.raises(expected):
        await provider.complete(request())
    with pytest.raises(expected):
        await anext(provider.stream(request()))


async def test_mid_stream_drop_happens_after_the_first_chunk_and_before_the_last() -> None:
    provider = MockProvider("m", mid_stream_failure_rate=1, seed=1)
    for _ in range(50):
        received = []
        with pytest.raises(ProviderUnavailable):
            async for chunk in provider.stream(request()):
                received.append(chunk)
        assert received
        assert all(chunk.finish_reason is None for chunk in received)
    with pytest.raises(ProviderUnavailable):
        await provider.complete(request())


async def test_forced_failures_then_recovery() -> None:
    provider = MockProvider("m")
    provider.fail_next(ProviderRateLimited("slow down", retry_after=3), times=2)
    caught = []
    for _ in range(2):
        with pytest.raises(ProviderRateLimited, match="slow down") as info:
            await provider.complete(request())
        caught.append(info.value)
    assert caught[0] is not caught[1]
    assert caught[1].retry_after == 3
    await provider.complete(request())
    assert provider.calls == 3
    assert provider.last_request == request()


async def test_forced_failure_after_some_chunks() -> None:
    provider = MockProvider("m")
    provider.fail_next(ProviderTimeout("cut"), after_chunks=2)
    stream = provider.stream(request())
    assert (await anext(stream)).delta and (await anext(stream)).delta
    with pytest.raises(ProviderTimeout, match="cut"):
        await anext(stream)


async def test_closing_or_cancelling_a_stream_is_recorded() -> None:
    provider = MockProvider("m")
    await drain(provider)
    assert provider.streams_closed_early == 0

    stream = provider.stream(request())
    await anext(stream)
    await stream.aclose()
    assert provider.streams_closed_early == 1

    blocked = MockProvider("m", latency_ms=60_000)
    task = asyncio.create_task(drain(blocked))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert blocked.streams_closed_early == 1
