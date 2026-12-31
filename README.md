# Adaptive LLM Gateway

[![CI](https://github.com/DPR23/adaptive-llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/DPR23/adaptive-llm-gateway/actions/workflows/ci.yml)

An OpenAI-compatible server that sits between your application and several LLMs and gives each
question the cheapest answer that is likely to be right:

1. **a stored answer**, if the same or an equivalent question was already answered,
2. **a small model**, if a trained router expects it to be enough,
3. **a large model** otherwise, with retries and failover when a provider breaks.

Python 3.12, FastAPI, Redis, Postgres with pgvector, ONNX Runtime, scikit-learn, Prometheus and
Grafana. Runs without any API key against simulated models.

![Dashboard of the demo stack](docs/dashboard.png)

*Part of the dashboard, showing the demo stack under simulated traffic. The machine was busy with other
work, so the overhead is higher than in the results below.*

**[Try the live demo](https://adaptive-llm-gateway-t691.onrender.com)** (simulated models; free hosting, so the first visit can take a minute)

## Results

| | Measured | Details |
|---|---|---|
| **Router** | about 2 points more accurate than random routing at the same cost, over ten data splits | [ROUTER_EVAL](docs/ROUTER_EVAL.md) |
| | 35% cheaper than always using the large model, for 2.4 points of accuracy | |
| **Semantic cache** | 0 wrong answers on 762 look-alike questions, while serving 11% of true rewordings | [CACHE_EVAL](docs/CACHE_EVAL.md) |
| | finds 100% of matches where a plain pgvector query finds 33% (100 tenants, 1,000 rows each) | [BENCHMARKS](docs/BENCHMARKS.md) |
| **Failover** | 100% of requests succeed while the preferred provider is down, against 0% without | [BENCHMARKS](docs/BENCHMARKS.md) |
| **Speed** | adds 0.6 ms (p50) and 1.8 ms (p99) to a cached answer, and 25 ms (p50) to a new question | [BENCHMARKS](docs/BENCHMARKS.md) |

The router was trained and tested on recorded answers of GPT-4 and Mixtral to 15,256 exam questions.
Speed and failover were measured against simulated models. Costs use example prices.

## Try it

```bash
make install    # Python 3.12 or newer; also downloads the 83 MB embedding model
make run        # simulated models, no API keys, no other services
```

```bash
curl -i localhost:8000/v1/chat/completions -H 'Authorization: Bearer demo-key' \
  -d '{"messages": [{"role": "user", "content": "How does a B-tree index work?"}]}'
```

The headers `x-llmgate-cache`, `x-llmgate-model` and `x-llmgate-tier` say how the answer was made. Send
the request twice to see a cache hit, or open `localhost:8000` in a browser. Any OpenAI client works with `base_url="http://localhost:8000/v1"`.

`make demo` starts everything in Docker, with Redis, Postgres, Prometheus and the dashboard above at
`localhost:3000`. For real models, start from
[`config/local-ollama.example.yaml`](config/local-ollama.example.yaml) (free, local) or
[`config/production.example.yaml`](config/production.example.yaml). The adapters are tested against
simulated responses, not yet against a live vendor.

## How it works

```mermaid
flowchart LR
    C[Client] --> A[API key<br>rate limit<br>budget]
    A --> E{Exact<br>match?}
    E -- yes --> R[Answer]
    E -- no --> V[Embed the<br>question]
    V --> S{Similar<br>question?}
    S -- yes --> R
    S -- no --> M{Router}
    M -- easy --> W[Small model]
    M -- hard --> L[Large model]
    W -. all failed .-> L
    W --> R
    L --> R
```

The question is embedded once, and both the cache and the router use the result. Storing the answer,
charging the budget and writing the log happen after the response has been sent.

| Package | What it does |
|---|---|
| [`pipeline.py`](src/llmgate/pipeline.py) | the order above; exactly one record per request, even if the client hangs up |
| [`providers/`](src/llmgate/providers) | adapters for OpenAI-compatible servers and Anthropic, and a mock |
| [`resilience/`](src/llmgate/resilience) | retries with jitter, circuit breaker, failover, one deadline |
| [`limits/`](src/llmgate/limits) | API keys, token-bucket limits in Redis (Lua), daily budgets |
| [`cache/`](src/llmgate/cache) | exact and semantic cache, in memory or in Postgres |
| [`routing/`](src/llmgate/routing) | policies, holdout experiment, drift monitor |
| [`ml/`](src/llmgate/ml) | training and evaluation of the router, evaluation of the cache |
| [`observability/`](src/llmgate/observability) | metrics, JSON logs, request log |

## Decisions worth a look

- **The circuit breaker counts calls in the order they started.** Failures return faster than answers.
  Counted as they arrive, they made it switch off a model that was 90% healthy, in 40 of 40 simulated
  runs. [`breaker.py`](src/llmgate/resilience/breaker.py)
- **Strong never falls back to weak.** That would pass an outage off as a normal answer.
- **Limits fail open.** If Redis is down, requests go through unlimited rather than not at all.
- **Clients cannot choose their experiment group.** It is drawn from a server-side ID, not from the
  request ID a client may set.
- **Unsupported options such as `tools` are refused**, because ignoring them would return a wrong
  answer with status 200.

## Limits

- The router mostly recognises **topics, not difficulty**. It was trained on exam questions and one
  pair of models from 2023, and it sends "What is the capital of France?" to the large model. Retrain
  it on your own traffic before relying on it.
- The cache was evaluated on medical questions, one pair at a time. No wrong answer in 762 tries does
  not mean none in production.
- One process handles about 48 new questions per second, limited by computing embeddings. Add
  replicas; shared state is already in Redis and Postgres.
- Text chat only: no tools, images or structured output. Prompts and answers are stored in the cache
  as plain text.

## Development

```bash
make lint typecheck test    # tests that need Redis or Postgres skip unless their URLs are set
make train                  # download the data, train and evaluate the router
make eval-cache             # evaluate the cache threshold
make bench                  # load tests, about six minutes
```

Tests include killing Redis, freezing Postgres, breaking upstreams in five ways and shutting down in
the middle of streams.

MIT licence. Router data: [RouteLLM](https://github.com/lm-sys/RouteLLM) (Apache-2.0). Cache data:
[Medical Question Pairs](https://github.com/curai/medical-question-pair-dataset), downloaded by a
script and not redistributed here.
