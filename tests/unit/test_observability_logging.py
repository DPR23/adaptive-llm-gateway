from __future__ import annotations

import asyncio
import json
import logging
import sys
from collections.abc import Iterator

import pytest

from llmgate.observability import configure_logging
from llmgate.observability.logging import QUIET_LOGGERS, request_id_var


@pytest.fixture(autouse=True)
def restore_loggers() -> Iterator[None]:
    names = [None, "uvicorn", "uvicorn.access", "uvicorn.error", *QUIET_LOGGERS]
    loggers = [logging.getLogger(name) for name in names]
    saved = [(log, log.handlers, log.level, log.propagate) for log in loggers]
    yield
    for log, handlers, level, propagate in saved:
        log.handlers, log.propagate = handlers, propagate
        log.setLevel(level)


def lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, object]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def test_one_json_object_per_line_with_extra_fields(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    logging.getLogger("llmgate.test").info("two\nlines %d", 7, extra={"model": "small-1"})

    (entry,) = lines(capsys)
    assert entry.pop("ts", "").endswith("+00:00")  # type: ignore[attr-defined]
    assert entry == {
        "level": "INFO",
        "logger": "llmgate.test",
        "message": "two\nlines 7",
        "model": "small-1",
    }


def test_exceptions_stay_on_the_same_line(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()
    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("llmgate.test").exception("failed")
    (entry,) = lines(capsys)
    assert "ValueError: boom" in str(entry["exception"])


async def test_each_task_logs_its_own_request_id(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging()

    async def handle(request_id: str) -> None:
        request_id_var.set(request_id)
        await asyncio.sleep(0)
        logging.getLogger("llmgate.test").info(request_id)

    await asyncio.gather(*(asyncio.create_task(handle(f"req-{i}")) for i in range(5)))
    logging.getLogger("llmgate.test").info("outside")

    *inside, outside = lines(capsys)
    assert len(inside) == 5
    assert all(entry["request_id"] == entry["message"] for entry in inside)
    assert "request_id" not in outside


def test_uvicorn_lines_become_json_and_are_not_duplicated(
    capsys: pytest.CaptureFixture[str],
) -> None:
    logging.getLogger("uvicorn").addHandler(logging.StreamHandler(sys.stdout))
    configure_logging()
    configure_logging()
    logging.getLogger("uvicorn.error").info("started", extra={"color_message": "\x1b[1mstarted"})
    (entry,) = lines(capsys)
    assert entry["message"] == "started" and "color_message" not in entry


def test_debug_level_does_not_let_client_libraries_log_request_bodies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("DEBUG")
    logging.getLogger("anthropic._base_client").debug("Request options: the user's prompt")
    logging.getLogger("httpcore.http11").debug("send_request_body: the user's prompt")
    logging.getLogger("llmgate.test").debug("ours")
    assert [entry["message"] for entry in lines(capsys)] == ["ours"]
