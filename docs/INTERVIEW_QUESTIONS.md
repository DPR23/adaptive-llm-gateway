# 50 interview questions about this project

Each answer is short enough to say aloud in about a minute. Read the file named under it before the
interview: the usual follow-up is "show me". Say the weaknesses before you are asked.

If you only have an hour, prepare 1, 2, 4, 5, 16, 23, 30, 34, 40 and 42.

## The big picture

**1. Explain the project in one minute.**
It is a server that sits between applications and several LLMs. For each question it does the
cheapest safe thing: return a stored answer if the same or an equivalent question was already
answered, send it to a small cheap model if that is likely to be enough, or send it to a large
expensive one. Around that it does what a production service needs: API keys, rate limits, budgets,
retries, failover, metrics and logs. Clients use the normal OpenAI format, so they only change a URL.

**2. Walk me through one request.**
Check the API key, read the body, take a rate-limit token, check the daily budget. Look for an exact
cache match. If there is none, turn the question into an embedding and look for a similar one. If
there is none, score the same embedding with the router and pick a tier. Call the first healthy model
of that tier, with retries and failover. Return or stream the answer, then store it, charge the
budget and write one log record in the background.
*`src/llmgate/pipeline.py`, `Pipeline.handle`*

**3. LiteLLM and RouteLLM already exist. Why build this?**
To learn how the parts work, and I would say so. LiteLLM is the better choice for a company that needs
many vendors today. What I can show here is the reasoning they hide: how a breaker can misjudge a
healthy model, how often a semantic cache is wrong, and how much a learned router really gains.
RouteLLM's published outcomes are also the training data for my router.

**4. What was the hardest bug?**
The circuit breaker switched off healthy models. It counted results as they came back, but failures
come back faster than answers. At 1,000 requests per second with only 10% failing, the first results
to arrive were all failures, and it opened in 40 of 40 simulated runs. Now it judges calls in the
order they started and counts calls still running as not failed. The same simulation opens in 0 of 40
and is kept as a test.
*`src/llmgate/resilience/breaker.py`*

**5. What is the weakest part?**
The router. It gains about 2 points of accuracy over random routing, it mostly recognises topics
rather than difficulty, and it was trained on exam questions from two 2023 models. "What is the
capital of France?" goes to the expensive model. The design around it is sound (threshold, holdout,
drift monitor), so it can be retrained on real traffic, but I would not claim that it is ready for
chat.
*`docs/ROUTER_EVAL.md`*

## API and backend design

**6. Why copy OpenAI's API format?**
Existing clients and libraries work by changing the base URL, so trying the gateway costs a user
nothing. The price is living with a format I do not control. I support a subset: chat messages with
text, streaming, temperature and a token limit.

**7. Why does it refuse requests that use `tools` or `response_format`?**
Because it cannot honour them. Ignoring them would return a normal 200 with a wrong answer, and the
client would find out much later. A clear 400 fails at the right moment. Harmless unknown fields are
still ignored, so ordinary clients keep working.
*`src/llmgate/types.py`, `ChatRequest`*

**8. Why async Python? What happens to CPU-heavy work?**
A gateway mostly waits for other servers, and async handles thousands of waits in one thread. CPU work
is the danger, because it blocks everyone. The embedding takes milliseconds, so it runs in a thread;
ONNX Runtime releases the GIL there. The router's score takes about 4 microseconds, so it runs inline:
handing it to a thread would take about 100.
*`src/llmgate/embeddings/minilm.py`, `src/llmgate/routing/policies.py`*

**9. How does streaming work, and what if the model fails halfway?**
Chunks are passed on as server-sent events as they arrive. The gateway waits for the first real chunk
before it answers the client. Any failure before that is retried or moved to another model, and the
client never notices. After it, switching is impossible, because the client already has half of a
different answer. So the stream ends with an error event and without `[DONE]`.
*`src/llmgate/resilience/executor.py`, `StreamExecution`*

**10. What happens when a client disconnects in the middle?**
The upstream call is cancelled, so we stop paying for tokens nobody reads. The tokens already produced
are charged as an estimate; otherwise a client could dodge its budget by hanging up just before the
end. One record is written with status 499. It does not count as a failure of the model.

**11. How do you guarantee exactly one log record per request?**
Every path ends in one function, `_finish`, which ignores all calls after the first. The stream is a
class with an explicit `aclose()`, not an async generator, because closing a generator that was never
started skips its `finally` block. A client that left before the first chunk would have gone
unrecorded.
*`src/llmgate/pipeline.py`, `AnswerStream`*

**12. Why is money stored as an integer?**
Floats drift when you add millions of small amounts. Prices are per million tokens, so one token can
cost a fraction of a micro-dollar. I use nano-dollars: at $0.10 per million tokens, one token is
exactly 100. Sums are exact in Python, Redis and Postgres.
*`src/llmgate/config.py`, `cost_nanousd`*

**13. Why check the exact cache before the semantic one?**
Cost. An exact match is one key lookup. A semantic match needs an embedding, which takes milliseconds
of CPU. The embedding is then used twice, for the semantic lookup and for the router, so a request
is never embedded more than once.

## Reliability

**14. What is the difference between a retry, failover and a circuit breaker?**
A retry tries the same model again, for a brief glitch. Failover moves to another model, when the
first one keeps failing. A breaker remembers failures across requests and stops calling a broken model
at all, so new requests do not each have to discover the outage, and the model gets time to recover.

**15. How does your circuit breaker work?**
Three states. Closed: calls pass, and if at least half of the last 50 calls to start have failed, it
opens. Open: calls are skipped for 10 seconds. Half-open: exactly one trial call is let through. If it
works the breaker closes, if not it opens again. It needs at least 10 calls before it may open, so one
unlucky request cannot trip it.

**16. Why count calls by start time and not by finish time?**
Failures are usually faster than answers. A refused connection takes a millisecond, an answer takes
seconds. Counting in finish order gives a sample full of failures whenever traffic is high or has just
started. In start order, "how many of these 50 calls failed" has the same meaning at any speed. It is
survivorship bias, but in a server.

**17. Why only one trial call in the half-open state?**
Sending all waiting traffic to a model that is just recovering can knock it over again. The details
matter: if the trial call is cancelled it must give its slot back, or the breaker is stuck for ever. A
late result from before the outage must not be taken for the trial's result, so every call carries the
number of the state it began in.

**18. What is full jitter and why use it?**
After an outage, clients that all wait exactly 1, 2, 4 seconds come back together and cause the next
outage. Full jitter picks a random wait between zero and the current limit, which spreads them out. If
the provider sends `Retry-After`, the jitter goes on top of it, because every rejected client was given
the same number.
*`src/llmgate/resilience/backoff.py`*

**19. Why one deadline for the whole request?**
Separate timeouts multiply. Two attempts on each of four models with 30 seconds each could take four
minutes, long after the user has gone. One 60-second budget covers every attempt, wait and failover.
If a model hangs, moving to the next one is usually better than retrying, because it will probably
hang again.

**20. Which errors do you retry?**
Timeouts, connection failures, 5xx and 429: things that may pass. Not a 400, because the same request
will fail again, and not a wrong API key or an unpaid account, although another provider may still
work, so those fail over. Every adapter maps its vendor's errors to one small set of types, and each
type says whether a retry can help.
*`src/llmgate/errors.py`, `src/llmgate/providers/_common.py`*

**21. If the strong models are down, why not answer with a weak one?**
The router chose strong because the weak model is likely to be wrong. Falling back silently would hide
an outage behind normal-looking bad answers. The client gets a 503 and can choose to ask for the weak
tier. The other direction is allowed: weak escalates to strong, which costs more but is rarely worse,
and a response header shows it.

## Rate limits, keys and budgets

**22. Why a token bucket and not a sliding window?**
It allows short bursts while holding the average rate, which suits people who send several requests and
then read. It also needs little memory. I store a single integer per key, the time at which the bucket
will be full again, instead of a list of timestamps. This form is known as GCRA.
*`src/llmgate/limits/token_bucket.py`*

**23. Why does the limiter need a Lua script?**
Reading the count, deciding and writing it back are three steps. Two servers can both read "one left"
and both say yes. Redis runs a Lua script as one atomic step. A test shows the difference: with a limit
of 50 and 400 requests at once, the read-then-write version let in all 400 and the script let in
exactly 50. All 400 is the worst case, because the test makes every request arrive in lockstep.
*`tests/integration/test_limits_token_bucket.py`*

**24. Whose clock does it use?**
The Redis server's, read inside the script. Gateway machines have slightly different clocks, and one
that runs ahead would hand out tokens early. Times are whole microseconds. Lua's own number formatting
keeps only 14 digits and would corrupt them, so the script formats them explicitly.

**25. What happens if Redis goes down?**
Requests are let through without limits, and the problem is logged. This is called failing open. For
this product an outage of the limiter should not become an outage for paying users. The cost is real:
no limits and lost charges until Redis is back. If the limits protected against attacks or fraud, I
would fail closed.

**26. Why hash API keys with SHA-256 and not bcrypt?**
Bcrypt is slow on purpose, because people choose guessable passwords. My keys are 256 random bits, so
guessing is hopeless however fast the hash is, and a slow hash would add delay to every request. The
server stores only the hash, and compares it in constant time against every tenant.
*`src/llmgate/limits/auth.py`*

**27. Can a customer go over the daily budget?**
Yes, a little. The cost is known only after the answer has been generated, so requests already running
when the budget runs out still finish and are charged. A hard limit would have to reserve the maximum
cost first and refund the rest. I chose the simpler soft limit and documented it.

## The cache

**28. What is a semantic cache, and what can go wrong?**
It turns questions into vectors and returns the stored answer of a close enough one. "How do I reset my
password?" and "I forgot my password, how can I change it?" score 0.89. The danger is a false hit: a
question that looks similar but needs a different answer. The user cannot tell, which makes it worse
than a slow answer.

**29. How do you stop one customer from seeing another customer's answer?**
Everything that can change an answer, except the last question, is hashed into a partition: customer,
model, earlier messages, system prompt, token limit, temperature and embedding version. Questions are
only compared within one partition. The fields are serialised as JSON before hashing, so that
`["ab", "c"]` and `["a", "bc"]` cannot collide.
*`src/llmgate/cache/keys.py`*

**30. How did you choose the threshold of 0.92?**
With data. Doctors had labelled 3,048 pairs of medical questions as same answer or different answer. I
split them by source question, took the lowest threshold on one half that kept wrong answers under 5%
of hits, assuming that one in five similar pairs is a true repeat, and measured on the other half. At
0.92 it served 10.8% of true repeats and none of 762 look-alikes. It is cautious: it misses about nine
in ten rewordings.
*`docs/CACHE_EVAL.md`*

**31. None of 762 were wrong. So is it safe?**
No. Seeing zero in 762 tries only rules out a rate above about 0.4% of look-alikes, with 95%
confidence. As a share of served hits, if one similar pair in five is a true repeat, up to 12.7% could
still be wrong. It is also medical data, compared one pair at a time, and a real cache picks the best
of thousands. I would sample real hits and have people check them.

**32. Why not just raise the threshold to catch "5 mg" and "50 mg"?**
Because the embedding sees them as nearly the same sentence. When I doubled a number in a question, the
similarity was 0.988 in the middle case, higher than for almost all real rewordings. No threshold
separates them. So simple text rules reject a match when numbers, units, "not" or known opposites
differ. On the labelled data these rules did not improve anything, because it has no such pairs, and
the report says so.
*`src/llmgate/cache/guards.py`*

**33. What is the difference between false-accept rate and false-hit rate?**
False-accept rate is the share of look-alikes that get served. False-hit rate is the share of served
answers that are wrong, which is what a user feels. The second depends on how common real repeats are.
At a threshold of 0.86, 3.1% of hits are wrong if half of the similar pairs are true repeats, but 22.4%
if only one in ten is. It is the base-rate problem known from medical tests.

**34. What went wrong with the vector index in Postgres?**
An HNSW index finds the nearest vectors among all customers, and pgvector 0.6 applies the customer
filter afterwards. In a test with 100 customers of 1,000 entries each, the plain query found the right
match only 33% of the time: most of the neighbours belonged to someone else and were thrown away. It is
silent, because a missed match looks like a normal cache miss. My version counts the customer's rows
first. Up to 5,000 it compares all of them, which found 100%. Above that it uses the index with a wider
search. Newer pgvector versions can continue the search instead.
*`src/llmgate/cache/postgres.py`, `docs/BENCHMARKS.md`*

**35. The in-memory cache compares against every entry. Isn't that slow?**
It is O(n), but as one matrix multiplication over contiguous memory, which CPUs do very fast. It is
exact and needs no index to build or tune. The array doubles when it is full, so inserting is constant
time on average. An index pays off only when partitions are large, and most hold a handful of entries.
*`src/llmgate/cache/memory.py`*

## The router (machine learning)

**36. What exactly does the router predict?**
The probability that the strong model answers correctly and the weak one does not. That is the only
case where paying more changes the outcome. The label is true for 19% of questions. For 76% both models
are right or both are wrong, so the choice does not matter.

**37. What data did you use?**
RouteLLM's published results: 15,256 exam and maths questions (MMLU and GSM8K) with a record of whether
GPT-4 and Mixtral-8x7B each got them right. So the labels are real outcomes, not something I made up.
The limits follow from that: exam questions rather than chat, and one pair of models from 2023.

**38. How did you avoid data leakage?**
Many MMLU questions share a reading passage, so a random split puts near-copies in training and test. I
linked questions that share any 12 consecutive words, ignored common exam phrases, and kept each group
on one side. Model choice, calibration and threshold use the validation set only. The test set is read
once at the end and changes nothing.
*`src/llmgate/ml/router/dataset.py`*

**39. Why logistic regression and not something bigger?**
I compared six options, including TF-IDF and LightGBM. The top four could not be told apart on this
much data. So I took the cheapest to serve: the gateway already computes the embedding for its cache,
which makes routing one extra dot product of about 5 microseconds and a 5 KB file. A bigger model would
have to earn its latency, and LightGBM did not beat it, which suggests that the limit is how much a
question's text reveals, not the model.

**40. How good is it?**
On 3,039 test questions it sends 64% to the strong model and gets 78.9% right. Always strong gets
81.3%, always weak 67.6%, and random routing at the same share 76.3%. At the demo prices that costs 35%
less than always strong. The fair comparison is random routing, because any router that sends more to
the strong model looks more accurate.
*`docs/ROUTER_EVAL.md`*

**41. Is a gain of 2.6 points real, or luck?**
Partly luck. The bootstrap interval is 1.8 to 3.3, so it is not zero. But that interval keeps the data
split fixed. I repeated everything on ten other splits, and the gain averaged 2.0 points, between 1.7
and 2.5. My reported split beat all ten. So I say "about 2 points", and the report leads with that.

**42. Does it really recognise difficult questions?**
Mostly not. It recognises topics. A plain table of each subject's average beats it, and within a single
subject its AUC is 0.55, barely better than a coin. On subjects it never saw, about a third of the gain
is left. It is still useful, because real requests arrive without a subject label, but "topic
classifier" is the honest name.

**43. Why not use accuracy or AUC as the main metric?**
Accuracy hides cost: always choosing strong wins. AUC measures ranking over all questions, including
the 76% where the choice does not matter. I used the area between my accuracy curve and random
routing, over every share of strong calls. It measures the actual decision and does not depend on one
threshold.
*`src/llmgate/ml/router/evaluate.py`, `area_gain`*

**44. What is calibration and why does it matter here?**
A calibrated 0.2 means that about 20% of such questions really need the strong model. Without that, a
threshold is an arbitrary number that breaks at every retraining. I used Platt scaling, which fits two
numbers on validation data. The average gap between predicted and real rates fell from 3.4 to 1.7
points.

**45. How do you make sure serving matches training?**
Training uses the gateway's own embedding class, and a test checks that the exported model gives the
same scores as scikit-learn to one in a million. The file records which embedding model it needs, and
the gateway refuses to start with a different one. It is plain arrays and JSON rather than a pickle,
because loading a pickle can run code and breaks between library versions.
*`src/llmgate/routing/model.py`*

## Experiments and monitoring

**46. How would you know in production whether the router still works?**
Send a small random share of requests, the holdout, to the strong model whatever the router says, then
grade answers from both groups and compare. The report includes a confidence interval and a
sample-size calculation. One trap I fixed: the group was chosen from the request ID, which the client
may set, so a client could pick its own group. The server now makes its own ID for that.
*`src/llmgate/routing/experiment.py`*

**47. How do you detect drift?**
I compare the distribution of the last 1,000 router scores with the one from training, using the
population stability index. The usual advice of alarming at 0.1 or 0.25 ignores sample size: with no
drift at all the index averages 0.012 here, so I compute the noise level and show it on the dashboard.
It sees only that scores changed. It cannot see that the same score now means something else; only the
holdout can.
*`src/llmgate/routing/drift.py`*

**48. What do you monitor, and what would wake you up?**
Traffic, errors, latency, the time the gateway itself adds, cache hits, cost against always using the
strong model, breaker states and drift. Being unreachable or more than 5% server errors is critical.
Drift is only a warning, because a harmless change of topics also moves it. Labels never contain a
request ID or text, since each new label value creates a new time series.
*`deploy/prometheus/alerts.yml`*

## Performance and scale

**49. How fast is it, and what limits it?**
One process on two cores serves about 3,000 cached answers per second and adds 0.6 ms to a typical one.
New questions are the slow path: about 48 per second, with 25 ms added, because each one needs an
embedding and that takes most of its 30 ms of CPU. With the embedding switched off it reaches 230, and
the HTTP client is then the largest cost. I measured with requests sent on a fixed random schedule. A
test that waits for each answer slows down with the server and hides the queue. The models were
simulated, so these numbers describe the gateway only.
*`docs/BENCHMARKS.md`, `bench/loadgen.py`*

**50. How would you handle 100 times the traffic?**
Start with the bottleneck, the embedding: a smaller or quantised model, or a separate service that
embeds many questions in one batch, perhaps on a GPU. Then add gateway replicas. Limits, budgets and
the cache are already shared through Redis and Postgres, while each replica keeps its own breaker,
which is fine because each one sees enough traffic to decide. Postgres comes next: partition the cache
by customer and send the request log through a queue. I would measure after each step, because the
bottleneck moves.
