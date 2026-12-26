"""Response cache in Postgres with pgvector, shared by every replica."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta

import asyncpg
import numpy as np

from llmgate.cache.guards import conflicts
from llmgate.cache.keys import cache_key
from llmgate.cache.matching import MAX_CANDIDATES, Guard, failure_is_miss, first_safe
from llmgate.config import CacheConfig
from llmgate.interfaces import CacheHit, CacheKey, Vector
from llmgate.types import CacheOutcome, ChatRequest, Completion, Usage

# Any constant works, as long as every replica takes the same lock.
_SETUP_LOCK = 0x6C6C6D67617465

# pgvector 0.6 applies the partition filter after the HNSW search: the index yields the ef_search
# nearest rows of all partitions, and a small partition may have none among them. So partitions up
# to this size are scanned exactly, and only larger ones, which fill a real share of the
# neighbours, use the index.
_EXACT_SCAN_ROWS = 5_000
_HNSW_EF_SEARCH = 200

_PURGE_EVERY_PUTS = 100
_PURGE_BATCH = 1_000

_ANSWER = "query, answer, model, prompt_tokens, completion_tokens"


class PostgresResponseCache:
    """Expiry uses the database clock, so replicas with skewed clocks still agree.

    ``max_entries`` is enforced by the periodic purge, oldest first. True LRU would turn every
    cache hit into a write.
    """

    def __init__(
        self,
        cfg: CacheConfig,
        embedder_version: str,
        pool: asyncpg.Pool,
        *,
        dim: int = 384,
        timeout_s: float = 0.2,
        guard: Guard = conflicts,
    ) -> None:
        self._cfg = cfg
        self._embedder_version = embedder_version
        self._pool = pool
        self._timeout_s = timeout_s
        self._guard = guard
        self._puts = itertools.count()
        # A vector column has a fixed size, so an embedder with another size gets its own table.
        self._table = f"llmgate_cache_{dim}"
        self._dim = dim

    async def setup(self) -> None:
        """Create the schema. Safe when several replicas start at once. Raises on failure."""
        async with self._pool.acquire() as conn, conn.transaction():
            # CREATE ... IF NOT EXISTS still fails when two sessions run it at the same moment.
            await conn.execute("SELECT pg_advisory_xact_lock($1)", _SETUP_LOCK)
            await conn.execute(
                f"""
                CREATE EXTENSION IF NOT EXISTS vector;
                CREATE TABLE IF NOT EXISTS {self._table} (
                    exact text PRIMARY KEY,
                    partition text NOT NULL,
                    query text NOT NULL,
                    -- By default a long answer pushes the vector out of the row, and an exact scan
                    -- then needs an extra read per row. PLAIN moves the answer out instead.
                    embedding vector({self._dim}) STORAGE PLAIN,
                    answer text NOT NULL,
                    model text NOT NULL,
                    prompt_tokens integer NOT NULL,
                    completion_tokens integer NOT NULL,
                    expires_at timestamptz NOT NULL
                );
                CREATE INDEX IF NOT EXISTS {self._table}_partition ON {self._table} (partition);
                CREATE INDEX IF NOT EXISTS {self._table}_expiry ON {self._table} (expires_at);
                CREATE INDEX IF NOT EXISTS {self._table}_embedding ON {self._table}
                    USING hnsw (embedding vector_cosine_ops);
                """
            )

    def key_for(self, tenant: str, request: ChatRequest) -> CacheKey | None:
        return cache_key(tenant, request, self._embedder_version)

    async def get_exact(self, key: CacheKey) -> CacheHit | None:
        with failure_is_miss("get_exact"):
            async with self._connection() as conn:
                row = await conn.fetchrow(
                    f"SELECT {_ANSWER} FROM {self._table} WHERE exact = $1 AND expires_at > now()",
                    key.exact,
                )
            return None if row is None else _hit(row, CacheOutcome.EXACT, 1.0)
        return None

    async def get_semantic(self, key: CacheKey, embedding: Vector) -> CacheHit | None:
        with failure_is_miss("get_semantic"):
            async with self._connection() as conn:
                rows = await self._nearest(conn, key.partition, embedding.tolist())
            hits = (_hit(row, CacheOutcome.SEMANTIC, row["similarity"]) for row in rows)
            return first_safe(key.text, hits, self._cfg, self._guard)
        return None

    async def put(
        self, key: CacheKey, embedding: Vector | None, completion: Completion, model: str
    ) -> None:
        # Anything else is cut short or filtered, and would be replayed to everyone who asks.
        if completion.finish_reason != "stop":
            return
        with failure_is_miss("put"):
            # The cosine of an all-zero vector is NaN, which Postgres sorts above every number.
            vector = embedding.tolist() if embedding is not None and np.any(embedding) else None
            async with self._connection() as conn:
                await conn.execute(
                    f"""
                    INSERT INTO {self._table} (exact, partition, embedding, expires_at, {_ANSWER})
                    VALUES ($1, $2, $3::real[]::vector, now() + $4, $5, $6, $7, $8, $9)
                    ON CONFLICT (exact) DO UPDATE SET
                        embedding = excluded.embedding,
                        answer = excluded.answer,
                        model = excluded.model,
                        prompt_tokens = excluded.prompt_tokens,
                        completion_tokens = excluded.completion_tokens,
                        expires_at = excluded.expires_at
                    """,
                    key.exact,
                    key.partition,
                    vector,
                    timedelta(seconds=self._cfg.ttl_s),
                    key.text,
                    completion.text,
                    model,
                    completion.usage.prompt_tokens,
                    completion.usage.completion_tokens,
                )
        if next(self._puts) % _PURGE_EVERY_PUTS == 0:
            await self.purge()

    async def purge(self) -> None:
        """Delete expired rows, and the oldest rows beyond ``max_entries``.

        One bounded batch per call: an unlimited delete could time out, roll back and never finish.
        """
        with failure_is_miss("purge"):
            async with self._connection() as conn:
                await conn.execute(
                    f"""
                    WITH doomed AS MATERIALIZED (
                        SELECT exact FROM {self._table}
                        WHERE expires_at <= greatest(now(), (
                            SELECT expires_at FROM {self._table}
                            ORDER BY expires_at DESC OFFSET $1 LIMIT 1
                        ))
                        ORDER BY expires_at LIMIT $2
                        -- Another replica may be purging the same rows: skip them, do not wait.
                        FOR UPDATE SKIP LOCKED
                    )
                    DELETE FROM {self._table} USING doomed
                    WHERE {self._table}.exact = doomed.exact
                    """,
                    self._cfg.max_entries,
                    _PURGE_BATCH,
                )

    async def _nearest(
        self, conn: asyncpg.Connection, partition: str, vector: list[float]
    ) -> list[asyncpg.Record]:
        size = await conn.fetchval(
            f"SELECT count(*) FROM (SELECT FROM {self._table} WHERE partition = $1 LIMIT $2) p",
            partition,
            _EXACT_SCAN_ROWS + 1,
        )
        if size == 0:
            return []
        select = f"""
            SELECT {_ANSWER}, 1 - (embedding <=> $2::real[]::vector) AS similarity
            FROM {self._table}
            WHERE partition = $1 AND expires_at > now() AND embedding IS NOT NULL
        """
        if size <= _EXACT_SCAN_ROWS:
            # The index can only serve ORDER BY on the distance operator itself, so this cannot
            # use it.
            return list(
                await conn.fetch(
                    f"{select} ORDER BY similarity DESC LIMIT {MAX_CANDIDATES}", partition, vector
                )
            )
        async with conn.transaction():
            await conn.execute(
                f"SET LOCAL hnsw.ef_search = {_HNSW_EF_SEARCH};"
                # A cached generic plan assumes a partition of average size and scans this one.
                "SET LOCAL plan_cache_mode = force_custom_plan"
            )
            return list(
                await conn.fetch(
                    f"{select} ORDER BY embedding <=> $2::real[]::vector LIMIT {MAX_CANDIDATES}",
                    partition,
                    vector,
                )
            )

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[asyncpg.Connection]:
        # The timeout given to acquire also bounds the release, which would otherwise wait for a
        # server that stopped answering.
        async with (
            asyncio.timeout(self._timeout_s),
            self._pool.acquire(timeout=self._timeout_s) as conn,
        ):
            yield conn


def _hit(row: asyncpg.Record, outcome: CacheOutcome, similarity: float) -> CacheHit:
    usage = Usage(row["prompt_tokens"], row["completion_tokens"])
    completion = Completion(row["answer"], usage)
    return CacheHit(completion, row["model"], outcome, similarity, row["query"])
