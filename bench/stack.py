"""Starts, pins, measures and stops the processes under test."""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml

ROOT = Path(__file__).resolve().parents[1]
KEY = "bench-key"
_TICKS_PER_S = os.sysconf("SC_CLK_TCK")

# The gateway gets two cores: one for its event loop, one for embeddings. Nothing else may run
# there, or the numbers would depend on what the generator and the upstream were doing.
GATEWAY_CORES, UPSTREAM_CORES, GENERATOR_CORES = {0, 1}, {2}, {3}
PINNED = hasattr(os, "sched_setaffinity") and (os.cpu_count() or 1) >= 4

Floats = npt.NDArray[np.float64]


def _spawn(command: Sequence[str], cores: set[int], **options: Any) -> subprocess.Popen[Any]:
    def pin() -> None:
        if PINNED:
            os.sched_setaffinity(0, cores)

    return subprocess.Popen(command, cwd=ROOT, preexec_fn=pin, **options)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


def _wait_for_port(port: int, process: subprocess.Popen[Any], timeout_s: float = 30) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{process.args} exited with {process.returncode}")
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return
        except OSError:
            time.sleep(0.02)
    raise RuntimeError(f"nothing listens on port {port}")


class Upstream:
    def __init__(self, port: int) -> None:
        self.port = port

    def set(self, **settings: Any) -> int:
        """Replaces every setting: those not given go back to their defaults.

        Returns how many connections the upstream has accepted so far.
        """
        body = json.dumps(settings).encode()
        url = f"http://127.0.0.1:{self.port}/control"
        with urllib.request.urlopen(url, body, timeout=5) as response:
            return int(response.read())


@contextmanager
def upstream() -> Iterator[Upstream]:
    port = _free_port()
    process = _spawn([sys.executable, "-m", "bench.upstream", "--port", str(port)], UPSTREAM_CORES)
    try:
        _wait_for_port(port, process)
        yield Upstream(port)
    finally:
        process.kill()
        process.wait()


def gateway_config(up: Upstream, **changes: Any) -> dict[str, Any]:
    """The demo config, so its models and prices, with the upstream behind real HTTP."""
    config: dict[str, Any] = yaml.safe_load((ROOT / "config" / "demo.yaml").read_text())
    config["providers"] = {
        name: {
            "kind": "openai_compatible",
            "base_url": f"http://127.0.0.1:{up.port}/{name}/v1",
        }
        for name in config["providers"]
    }
    # High enough never to refuse, but present, so that both checks are paid for.
    tenant = {"requests_per_minute": 60_000_000, "burst": 1_000_000, "daily_budget_usd": 1e6}
    digest = hashlib.sha256(KEY.encode()).hexdigest()
    config["tenants"] = {f"bench-{uuid.uuid4().hex[:8]}": tenant | {"api_key_sha256": digest}}
    config["redis_url"] = config["postgres_dsn"] = None
    return config | changes


class Gateway:
    def __init__(self, port: int, process: subprocess.Popen[Any]) -> None:
        self.port = port
        self._process = process

    def cpu(self) -> dict[str, float]:
        """CPU seconds used so far, by the event loop's thread and by all the others."""
        seconds = {"loop": 0.0, "threads": 0.0}
        for task in Path(f"/proc/{self._process.pid}/task").iterdir():
            # The second field is the command in brackets, and may itself contain spaces.
            fields = (task / "stat").read_text().rpartition(")")[2].split()
            used = (int(fields[11]) + int(fields[12])) / _TICKS_PER_S
            seconds["loop" if int(task.name) == self._process.pid else "threads"] += used
        return seconds

    def get(self, path: str) -> str:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as page:
                return str(page.read().decode())
        except urllib.error.HTTPError as error:  # /readyz answers 503 when a tier is down
            return error.read().decode()

    def metric(self, name: str, **labels: str) -> float:
        """The sum of a metric's series that carry these labels."""
        total = 0.0
        for line in self.get("/metrics").splitlines():
            if match := re.fullmatch(rf"{name}(?:{{(.*)}})? (\S+)", line):
                have = dict(re.findall(r'(\w+)="([^"]*)"', match[1] or ""))
                if labels.items() <= have.items():
                    total += float(match[2])
        return total


@contextmanager
def gateway(config: Mapping[str, Any], *, profile: Path | None = None) -> Iterator[Gateway]:
    """One gateway process, started the way a user starts it."""
    port = _free_port()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "gateway.yaml"
        path.write_text(yaml.safe_dump(dict(config)))
        profiler = ["-m", "cProfile", "-o", str(profile)] if profile else []
        serve = ["-m", "llmgate", "--config", str(path), "--port", str(port)]
        with (Path(folder) / "log").open("w+") as log:
            process = _spawn(
                [sys.executable, *profiler, *serve], GATEWAY_CORES, stdout=log, stderr=log
            )
            try:
                _wait_for_port(port, process)
                yield Gateway(port, process)
            except BaseException:
                log.seek(0)
                errors = [line for line in log if '"level": "INFO"' not in line]
                sys.stderr.writelines(errors[-20:])
                raise
            finally:
                # Not SIGTERM: uvicorn re-raises it when done, and the profile would be lost.
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(40)
                finally:
                    process.kill()
                    process.wait()


class Run:
    """The results of one run of the load generator, as arrays with one entry per request."""

    def __init__(self, columns: Mapping[str, list[Any]]) -> None:
        self.due: Floats = np.array(columns["due"])
        self.lag: Floats = np.array(columns["lag"])
        # NaN when there was none.
        self.first_token: Floats = np.array(columns["first_token"], dtype=float)
        self.latency: Floats = np.array(columns["latency"])
        self.status = np.array(columns["status"])
        self.ok = np.array(columns["ok"], dtype=bool)
        self.answer = np.array(columns["answer"])
        self.cache = np.array(columns["cache"])
        self.model = np.array(columns["model"])


class Load:
    """A run in progress. Leaving early is not supported: call ``result`` once."""

    def __init__(self, process: subprocess.Popen[str], job: str, start: float) -> None:
        self.start = start
        self._process = process
        assert process.stdin is not None
        process.stdin.write(job)
        process.stdin.close()
        process.stdin = None

    def result(self) -> Run:
        output, _ = self._process.communicate()
        if self._process.returncode:
            raise RuntimeError("the load generator failed")
        return Run(json.loads(output))


def poisson(rate: float, seconds: float, seed: int) -> list[float]:
    """Arrival times of independent users: exponential gaps, so bursts happen as they would."""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1 / rate, size=int(rate * seconds * 2) + 50)
    times = np.cumsum(gaps)
    return [float(t) for t in times[times < seconds]]


def start_load(
    port: int,
    arrivals: Sequence[float],
    questions: Sequence[str],
    *,
    streams: Sequence[bool] | None = None,
    path: str = "/v1/chat/completions",
    expected_latency_s: float = 0.3,
    drain_s: float = 10.0,
    **body: Any,
) -> Load:
    """Sends ``questions[i]`` at ``arrivals[i]``. ``body`` is added to every request."""
    rate = len(arrivals) / max(arrivals[-1], 0.1)
    requests = []
    for i, (at, question) in enumerate(zip(arrivals, questions, strict=True)):
        chat = {"messages": [{"role": "user", "content": question}], **body}
        requests.append((at, json.dumps(chat | {"stream": bool(streams and streams[i])})))
    start = time.monotonic() + 0.6 + len(requests) / 20_000
    job = {
        "host": "127.0.0.1",
        "port": port,
        "path": path,
        "authorization": f"Bearer {KEY}",
        # Opened before the clock starts. Three times the mean concurrency covers the bursts.
        "connections": min(500, 10 + int(3 * rate * expected_latency_s)),
        "start": start,
        "drain_s": drain_s,
        "requests": requests,
    }
    process = _spawn(
        [sys.executable, "-m", "bench.loadgen"],
        GENERATOR_CORES,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    return Load(process, json.dumps(job), start)


def load(port: int, arrivals: Sequence[float], questions: Sequence[str], **options: Any) -> Run:
    return start_load(port, arrivals, questions, **options).result()
