# Benchmarks

What the gateway itself costs, how much one process can take, and what clients see when things
break. **Every upstream here is simulated**, so nothing on this page says how fast or how good a real
model is.

| Question | Answer |
|---|---|
| Delay added to a cached answer | 0.6 ms at p50 and 1.8 ms at p99, at 1,000 requests/s |
| Delay added to a new question | 25 ms at p50 and 91 ms at p99, at 20 requests/s |
| Capacity of one process on two cores | about 3,000 cached answers/s, or 48 new questions/s |
| Preferred model fails completely | 100% of requests still succeed, against 0% without failover |

Reproduce: `python scripts/download_routing_data.py`, then `make bench` for one pass (about six
minutes) or `python -m bench --repeats 3 --save` for this page. The section on Redis and Postgres also
needs `LLMGATE_TEST_REDIS_URL` and `LLMGATE_TEST_POSTGRES_DSN`. Raw results: `reports/bench/`.

## Method

- **Machine**: a 4-core cloud VM (Xeon, 2.3 GHz, 16 GB). The gateway is pinned to two cores, the
  simulated upstream and the load generator to one each. All three are separate processes that talk
  HTTP, so the gateway's real client code is measured.
- **Open loop**: requests leave at random moments fixed in advance, whatever the server does, and
  latency counts from the moment a request was due. A generator that waits for each answer slows down
  together with the server and never sees the queue (coordinated omission).
- **Questions** are real MMLU and GSM8K texts, each used once unless a repeat is intended.
- **Three repeats**, each with a new gateway process. Brackets show the lowest and highest repeat.
- **Was the generator the bottleneck?** Its own delay is recorded with a limit of 1 ms at p99. It
  stayed at 0.55 ms or less for the small numbers below. In the capacity and failure tests it reached
  1.06 and 1.01 ms, which is too little to matter there: those decide on differences above 100 ms.

## Delay added by the gateway

Latency through the gateway minus latency straight to the same upstream, in ms:

| Request | Rate | p50 | p95 | p99 |
|---|---|---|---|---|
| Exact cache hit | 1,000/s | 0.57 (0.55 to 0.59) | 1.25 (1.18 to 1.28) | 1.84 (1.72 to 1.99) |
| Semantic cache hit | 20/s | 23 (21 to 27) | 70 (54 to 87) | 113 (71 to 129) |
| Miss | 20/s | 25 (22 to 30) | 67 (60 to 72) | 91 (70 to 113) |
| Miss | 40/s | 35 (34 to 35) | 158 (96 to 251) | 312 (112 to 370) |

Time to first token of streams is within about a millisecond of these at p50. Nearly all of the 25 ms
is the embedding, which the semantic cache and the router share. At 40 per second the embeddings
start to queue, and the tail shows it. The wide brackets at p99 rest on about 220 samples.

**Shared state is cheap.** Per request, limits and budgets in Redis add 0.6 ms (0.5 to 0.6) to a cache
hit. Redis plus a Postgres cache add 1.3 ms (1.2 to 1.4) to a hit and 4.1 ms (3.5 to 4.1) to a miss.
Both servers ran on the same machine; a network would add its round trips.

## Capacity of one process

The highest rate at which p95 stayed within 100 ms of its starting value:

| Workload | Requests/s | Limited by |
|---|---|---|
| Exact cache hits | 3,032 (2,981 to 3,223) | the event loop, 95% busy; web framework 41% of it |
| Misses, embedding off | 230 (230 to 280) | the event loop; the HTTP client to the upstream is 59% of it |
| The same, with answers that take 3 s | 114 (106 to 116) | the event loop, with about 340 streams open |
| **Misses** | **48 (48 to 52)** | **the embedding**: 30 ms of CPU per request in all |

![Added latency by request rate](../reports/bench/saturation.png)

One new question costs as much CPU as about 90 cached answers. The questions are long exam texts, so
short chat messages should be cheaper to embed; that was not measured. A streamed answer costs the
event loop 2.8 ms plus 72 microseconds per token, so long answers count too.

## When the preferred model fails

50 requests per second, no cache. "Without" means one attempt and no breaker or fallback.

| Fault | Succeeded with | Succeeded without | p99 with | Breaker opens after |
|---|---|---|---|---|
| 10% of calls fail | 100% | 89% (88 to 91) | 241 ms | stays closed, as it should |
| 50% fail | 100% | 47% (47 to 49) | 234 ms | 0.6 s (0.6 to 1.3) |
| All fail | 100% | 0% | 234 ms | 0.24 s (0.24 to 0.26) |
| All hang | 100% | 0% | 3,167 ms | 3.4 s (3.4 to 3.5) |

![Response times while the preferred model hangs](../reports/bench/failover.png)

**Hanging is the expensive fault.** Nothing is known until the 3-second read timeout expires, so every
request of the first 3.4 seconds waits for it before the fallback answers. A shorter timeout would
help, but would cut off models that are merely slow to start.

## Finding a match among many tenants

The semantic cache in Postgres must search within one tenant. pgvector 0.6 applies that filter after
the index has picked its nearest rows. 100,000 rows, 200 queries, vectors of real questions with
synthetic noise as rewording. Share of queries that found the right row, and p50 latency:

| Tenants | Plain filtered query | `PostgresResponseCache` |
|---|---|---|
| 1,000 with 100 rows each | 100%, 1.1 ms | 100%, 0.9 ms |
| **100 with 1,000 rows each** | **33%**, 1.3 ms | **100%**, 4.1 ms |
| 10 with 10,000 rows each | 98%, 1.6 ms | 99.5%, 3.5 ms |

All tenants ask the same questions here, which is the hard case: the nearest rows mostly belong to
others. With the smallest tenants Postgres scans instead of using the index and avoids the problem by
itself; forced to use the index, it finds 3%. `PostgresResponseCache` always scans tenants of up to
5,000 rows. When every tenant asks different questions, the plain query is fine too (99% to 100%).
Reproduce with `python -m bench.recall`.

## An invented workload from end to end

About 900 requests in each of three repeats: 15% repeat an earlier question exactly, 15% repeat one with a polite phrase added, 70%
are new. At the demo prices, with answers of 100 tokens:

| | |
|---|---|
| Answered from the cache | 28.7% (14.7 exact, 14.0 semantic); in one repeat, 1 answer belonged to another question |
| New questions sent to the weak model | 36% (35 to 37) |
| Cost against always using the strong model | 48% (45 to 48); 72% with the cache alone, 66% with the router alone |
| Accuracy by RouteLLM's recorded outcomes | 79.2%, against 82.0% always strong and 66.2% always weak |

**The saving follows from the repeat rates, and those are made up.** Polite phrases are also far easier
to match than real rewordings, of which the cache serves about one in ten
([CACHE_EVAL.md](CACHE_EVAL.md)). Use this as a check that the parts work together, not as a forecast.

## What the load tests found

- **Connections were not reused above 100 concurrent calls.** httpx counts busy connections against
  its keep-alive limit. Ten smaller pools fixed it: with 3-second answers, new connections fell from
  85% to 14% of calls, and capacity rose from about 86 to 114 per second. The first figures come from a
  provisional run with fewer repeats.
- **Three faults at shutdown**, from the chaos tests: records of interrupted streams were lost, and an
  unreachable Postgres could hold the shutdown up in two places.

## What is not measured

Real models, TLS, a network between the parts, more than one replica, Python's behaviour over days,
and any comparison with another gateway.
