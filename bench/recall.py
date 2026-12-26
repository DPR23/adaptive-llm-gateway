"""Does a vector index still find the best match when every search is limited to one partition?

pgvector 0.6 applies the partition filter after the index has picked its nearest rows, so a small
partition may be left with none of them. This compares that plain filter with the approach of
``PostgresResponseCache``, against an exact search in numpy: ``python -m bench.recall``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import asyncpg
import numpy as np
import numpy.typing as npt

from bench.questions import routing_data
from bench.shared_state import POSTGRES_DSN
from bench.stack import ROOT
from bench.stats import table
from llmgate.cache.postgres import PostgresResponseCache
from llmgate.config import CacheConfig
from llmgate.embeddings.minilm import MiniLMEmbedder
from llmgate.ml.router.train import cached_embeddings

ROWS = 100_000
QUERIES = 200
THRESHOLD = CacheConfig().similarity_threshold
TABLE = f"llmgate_cache_{MiniLMEmbedder.dim}"
FILTER = f"""
    SELECT exact, 1 - (embedding <=> $2::real[]::vector) AS similarity FROM {TABLE}
    WHERE partition = $1 AND expires_at > now() ORDER BY embedding <=> $2::real[]::vector LIMIT 5
"""
# The planner may scan a small partition instead, which is exact. It decides by its row estimates.
FORCE_INDEX = """
    SET LOCAL enable_sort = off; SET LOCAL enable_seqscan = off; SET LOCAL enable_bitmapscan = off;
"""

Vectors = npt.NDArray[np.float32]
Search = Callable[[asyncpg.Connection, str, list[float]], Awaitable[list[asyncpg.Record]]]


@dataclass(frozen=True)
class Workload:
    """Rows in partitions, and queries that each have a close match in their own partition."""

    vectors: Vectors
    partitions: npt.NDArray[np.str_]
    queries: Vectors
    asked_in: npt.NDArray[np.str_]


def near(vectors: Vectors, cosine: float, rng: np.random.Generator) -> Vectors:
    """A random unit vector at the given cosine from each row."""
    noise = rng.standard_normal(vectors.shape)
    noise -= (noise * vectors).sum(axis=1, keepdims=True) * vectors
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    mixed = cosine * vectors + np.sqrt(1 - cosine**2) * noise
    return np.asarray(mixed / np.linalg.norm(mixed, axis=1, keepdims=True), dtype=np.float32)


def shared_questions(base: Vectors, tenants: int, rng: np.random.Generator) -> Workload:
    """Every tenant asks the same questions, each in its own words: the hard case, because the
    nearest rows of a query then belong mostly to other tenants."""
    count = ROWS // tenants
    questions = base[rng.choice(len(base), count, replace=False)]
    names = np.array([f"tenant-{i}" for i in range(tenants)])
    return Workload(
        vectors=near(np.tile(questions, (tenants, 1)), 0.98, rng),
        partitions=np.repeat(names, count),
        queries=near(questions[rng.integers(count, size=QUERIES)], 0.97, rng),
        asked_in=names[rng.integers(tenants, size=QUERIES)],
    )


def own_questions(base: Vectors, size: int, rng: np.random.Generator) -> Workload:
    """One partition of the given size among unrelated rows: the easy case."""
    vectors = near(base[rng.integers(len(base), size=ROWS)], 0.85, rng)
    partitions = np.full(ROWS, "others", dtype="<U10")
    partitions[:size] = "asked"
    queries = near(vectors[rng.integers(size, size=QUERIES)], 0.96, rng)
    return Workload(vectors, partitions, queries, np.full(QUERIES, "asked"))


async def _load(connection: asyncpg.Connection, workload: Workload) -> None:
    """Rows of a realistic width, inserted in random order, with the index built afterwards."""
    order = np.random.default_rng(1).permutation(ROWS)
    await connection.execute(
        "CREATE TEMP TABLE raw (exact text, partition text, query text, embedding real[])"
    )
    await connection.copy_records_to_table(
        "raw",
        records=(
            (str(i), str(workload.partitions[i]), "question " * 14, workload.vectors[i].tolist())
            for i in order
        ),
    )
    await connection.execute(
        f"""
        DROP INDEX {TABLE}_embedding;
        INSERT INTO {TABLE}
            SELECT exact, partition, query, embedding::vector, repeat('answer ', 200), 'm', 1, 1,
                now() + interval '1 day' FROM raw;
        DROP TABLE raw;
        SET maintenance_work_mem = '512MB';
        CREATE INDEX {TABLE}_embedding ON {TABLE} USING hnsw (embedding vector_cosine_ops);
        RESET maintenance_work_mem;
        """
    )
    await connection.execute(f"VACUUM ANALYZE {TABLE}")


def _plain_filter(ef_search: int, settings: str = "") -> Search:
    async def search(
        connection: asyncpg.Connection, partition: str, query: list[float]
    ) -> list[asyncpg.Record]:
        async with connection.transaction():
            await connection.execute(
                f"SET LOCAL plan_cache_mode = force_custom_plan; {settings}"
                f"SET LOCAL hnsw.ef_search = {ef_search}"
            )
            return list(await connection.fetch(FILTER, partition, query))

    return search


async def measure(workload: Workload) -> dict[str, dict[str, float]]:
    # The truth: the best row of the query's own partition, by brute force.
    best = []
    for query, partition in zip(workload.queries, workload.asked_in, strict=True):
        rows = np.flatnonzero(workload.partitions == partition)
        similarity = workload.vectors[rows] @ query
        assert similarity.max() >= THRESHOLD
        best.append(float(similarity.max()))

    schema = f"bench_{uuid.uuid4().hex[:8]}"
    admin = await asyncpg.connect(POSTGRES_DSN)
    await admin.execute(f"CREATE SCHEMA {schema}")
    pool = await asyncpg.create_pool(
        POSTGRES_DSN, min_size=1, max_size=1, server_settings={"search_path": f"{schema},public"}
    )
    try:
        cache = PostgresResponseCache(CacheConfig(), MiniLMEmbedder.version, pool)
        await cache.setup()
        methods: dict[str, Search] = {
            "plain filter, planner's choice": _plain_filter(40),
            "plain filter, index forced": _plain_filter(40, FORCE_INDEX),
            "plain filter, index forced, ef_search 200": _plain_filter(200, FORCE_INDEX),
            "PostgresResponseCache": cache._nearest,
        }
        found: dict[str, dict[str, float]] = {}
        async with pool.acquire() as connection:
            await _load(connection, workload)
            asked = list(
                zip(workload.asked_in.tolist(), workload.queries.tolist(), best, strict=True)
            )
            for name, search in methods.items():
                for partition, query, _ in asked[:20]:
                    await search(connection, partition, query)
                hits, times = 0, []
                for partition, query, similarity in asked:
                    began = time.perf_counter()
                    rows = await search(connection, partition, query)
                    times.append(time.perf_counter() - began)
                    hits += bool(rows) and rows[0]["similarity"] >= similarity - 1e-5
                p50, p95 = np.percentile(times, [50, 95]) * 1000
                found[name] = {
                    "recall_at_1": hits / QUERIES,
                    "p50_ms": round(float(p50), 2),
                    "p95_ms": round(float(p95), 2),
                }
        return found
    finally:
        await pool.close()
        await admin.execute(f"DROP SCHEMA {schema} CASCADE")
        await admin.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m bench.recall", description=__doc__)
    parser.add_argument("--save", action="store_true", help="write reports/bench/recall.json")
    save = parser.parse_args().save
    if not POSTGRES_DSN:
        parser.error("set LLMGATE_TEST_POSTGRES_DSN")

    prompts = routing_data().prompts
    base = cached_embeddings(prompts, ROOT / "data" / "cache" / "router")
    rng = np.random.default_rng(0)
    results: dict[str, Any] = {}
    for name, workload in {
        "same questions, 1,000 tenants x 100": shared_questions(base, 1000, rng),
        "same questions, 100 tenants x 1,000": shared_questions(base, 100, rng),
        "same questions, 10 tenants x 10,000": shared_questions(base, 10, rng),
        "own questions, partition of 1,000": own_questions(base, 1_000, rng),
        "own questions, partition of 50,000": own_questions(base, 50_000, rng),
    }.items():
        results[name] = asyncio.run(measure(workload))
        print(f"{name}, of {ROWS:,} rows")
        table(
            ["search", "recall@1", "p50 ms", "p95 ms"],
            [
                [method, f"{row['recall_at_1']:.3f}", row["p50_ms"], row["p95_ms"]]
                for method, row in results[name].items()
            ],
        )
    if save:
        path = ROOT / "reports" / "bench" / "recall.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        settings = {"rows": ROWS, "queries": QUERIES, "threshold": THRESHOLD}
        path.write_text(json.dumps(settings | {"results": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
