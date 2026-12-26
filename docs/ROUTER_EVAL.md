# Router evaluation

The router decides whether a question needs the expensive model. It predicts P(strong right and weak
wrong) from the question alone and sends the question to the strong model when that probability
reaches a threshold.

**Result.** On 3,039 held-out questions the default threshold sends 64% of them to the strong model
and answers 78.9% correctly. Always-strong gets 81.3%, always-weak 67.6%, and random routing at the
same share 76.3%. The gain over random is 2.6 points here, but this split was a lucky one: retrained on
ten other random splits, the router gained 2.0 points on average (1.7 to 2.5). **Expect about 2.** The
gain is small, it comes mostly from recognising topics, and on subjects missing from the training data
about a third of it is left.

Reproduce: `make train`, or `python scripts/download_routing_data.py` then
`python scripts/train_router.py` (seed 0). The numbers are in `reports/router/metrics.json`; only
latency changes from run to run.

## Data and splits

Per-question outcomes published by [RouteLLM](https://github.com/lm-sys/RouteLLM) for
GPT-4-1106-preview (strong) and Mixtral-8x7B-Instruct (weak): 13,937 unique MMLU questions from 57
subjects and 1,319 GSM8K questions. Only the strong model is right on 19% of them, only the weak
model on 5%, and on the other 76% the choice makes no difference to correctness.

Split 60/20/20 into train, validation and test (9,156 / 3,061 / 3,039), stratified by subject.
Prompts that share any 12 consecutive words are kept in the same split, because many MMLU questions
are asked about the same passage. Phrases found in more than 20 prompts count as exam boilerplate
and do not link questions. Candidate, regularisation, calibration and threshold are chosen on
validation. The test split is read after that and changes nothing.

## Choosing a model

"Area gain" is accuracy above random routing, averaged over every share of strong calls from 0 to 1.
It is the selection metric because it measures routing rather than classification.

| Candidate (validation) | AUC | Area gain, points | Behind best, points (95% interval) |
|---|---|---|---|
| Length, logistic regression | 0.549 | 1.07 | 0.94 (0.31 to 1.53) |
| 9 handcrafted features, logistic regression | 0.615 | 1.46 | 0.55 (0.03 to 1.04) |
| **MiniLM embedding, logistic regression** | 0.626 | 1.74 | 0.26 (-0.14 to 0.68) |
| Embedding + handcrafted, logistic regression | 0.639 | 1.90 | 0.10 (-0.30 to 0.51) |
| TF-IDF (1-2 grams), logistic regression | 0.632 | 2.01 | best |
| Embedding + handcrafted, LightGBM | 0.620 | 1.63 | 0.37 (-0.05 to 0.81) |

Rule: take the cheapest one to serve whose interval reaches zero. The last four cannot be told apart
on this much data. The embedding model wins because the gateway already computes the embedding for its
cache, so routing adds one dot product over 385 numbers: 4 to 6 µs at the median and 8 to 29 µs at
p99 over four runs on a shared 4-core machine. TF-IDF would need a second tokeniser and a vocabulary
of tens of thousands of terms. The rule excluded the handcrafted model by a narrow margin, so another
seed could decide that one differently.

The model is exported as plain arrays plus JSON, not a pickle: unpickling can run code and breaks
across scikit-learn versions. The gateway does not need scikit-learn, and a test checks that exported
scores match scikit-learn's to 1e-6.

**Default threshold: 0.163.** It is the cheapest threshold that closes 80% of the weak-to-strong gap
on validation. The 80% is a product decision, not a statistical one; `routing.threshold` overrides it.

## Test results

![Accuracy against cost, and gain over random](../reports/router/cost_quality.png)

| Test subset | Questions | AUC | Sent to strong | Accuracy | Gain over random, points | Gap recovered |
|---|---|---|---|---|---|---|
| All | 3,039 | 0.651 (0.626 to 0.675) | 64% | 78.9% | 2.6 (1.8 to 3.3) | 82% (77 to 88) |
| MMLU only | 2,775 | 0.648 (0.622 to 0.673) | 61% | 78.2% | 2.5 (1.8 to 3.2) | 80% (74 to 85) |
| GSM8K only | 264 | 0.560 (0.488 to 0.629) | 97% | 85.6% | 0.0 (-1.0 to 0.8) | 97% (91 to 100) |
| All but `moral_scenarios` | 2,860 | 0.622 (0.597 to 0.648) | 61% | 78.8% | 2.0 (1.3 to 2.8) | 78% (72 to 84) |

- The gain does not come from telling the two benchmarks apart: it is almost the same within MMLU.
  Within GSM8K the router sends nearly everything to strong and adds nothing.
- One MMLU subject, `moral_scenarios`, has a fixed template and an unusually high need for the strong
  model. It is 6% of the test questions; without it the area gain falls from 2.0 to 1.3 points.
- Sending 40% to strong recovers 60% of the gap (54 to 67); sending 50% recovers 71% (65 to 77).
- The intervals above come from resampling test questions, with the training data and the split held
  fixed. Repeating the whole procedure on ten other splits (seeds 1 to 10, same regularisation) shows
  the rest of the uncertainty: gain over random 2.0 points on average (1.7 to 2.5), AUC 0.638 (0.619
  to 0.661), gap recovered 80% (73 to 86). The split reported in the table beats all ten on gain.
- An oracle would reach 86.7% with 19% of calls. Most of the possible gain is not captured.
- Calibration error is 0.017 on test ([figure](../reports/router/calibration.png)). On validation,
  where Platt scaling was fitted, it fell from 0.034 to 0.017.

**Cost.** At `config/demo.yaml` prices (small-1: US$0.10 in, 0.50 out; large-1: 4 in, 20 out, per
million tokens), 1,000 test questions cost US$0.05 always-weak, 1.66 routed and 2.53 always-strong.
That is 35% cheaper than always-strong for 2.4 points of accuracy. Token counts are approximations:
characters / 4, and every answer is given the model's mean GSM8K answer length (75 tokens weak, 105
strong), because the MMLU files contain no answers.

## How well it generalises

| Check | Result |
|---|---|
| A table of average need per subject, instead of the router | AUC 0.681; area gain 2.69 points against the router's 2.00. The router is 0.69 behind (0.29 to 1.09) |
| Ranking questions within one subject | AUC 0.552 (0.520 to 0.585) |
| Same MMLU test questions, subject never seen in training | AUC 0.571 (0.546 to 0.596), against 0.648; area gain 0.66 points (0.17 to 1.14), against 1.90 |
| Trained on MMLU, tested on all of GSM8K | AUC 0.534 (0.500 to 0.569); mean prediction 17%, actual need 29% |
| MMLU test questions with the answer options removed | AUC 0.646 (0.619 to 0.671); sent to strong 58% instead of 61% |

The first three say the same thing: the router is mainly a topic classifier. Someone who knew each
question's subject could route better with a lookup table. The router's practical advantage is that
real requests arrive without a subject label. The fifth shows that it does not lean on multiple-choice
formatting.

More data of this kind would help slowly. Validation AUC rises from 0.617 with 3,700 training
questions to 0.622 with 6,400 and 0.626 with 9,156
([figure](../reports/router/learning_curve.png)).

## Model card

- **Model**: L2-regularised logistic regression on all-MiniLM-L6-v2 embeddings, Platt-scaled.
  Artifact: `artifacts/router/`, 5 KB.
- **Data and licence**: RouteLLM evaluation outcomes, Apache-2.0, over questions from MMLU
  and GSM8K. No rows are committed here; the download script verifies checksums.
- **Intended use**: a demonstration of learned routing, and a starting point to retrain from.
- **Limits**
  - *Exam questions, not chat.* Of ten easy everyday prompts written before looking at any score,
    seven go to the strong model, including "What is the capital of France?" (0.24) and "Hi, how are
    you?" (0.26). Nothing like them is in the training data. The error costs money, not quality, but
    on chat traffic the default threshold should not be expected to save what it saves here.
  - *One 2023 model pair.* The labels are facts about GPT-4-1106 and Mixtral-8x7B. Scores do not
    transfer to other models without retraining.
  - *Correct or not.* The label ignores style and partial credit, and it does not penalise the 5% of
    questions that only the weak model gets right.
  - *Only the first 256 tokens are read*, because the embedder truncates there.
- **Retraining on your own traffic**: sample real prompts, get an answer from both of your models for
  each, and grade both answers. Return them from `ml/router/dataset.py` as `RoutingData` (use a
  request category as the domain), run `scripts/train_router.py`, and set the threshold from the new
  cost-quality curve. Watch the live score distribution for drift, and keep a holdout running to
  check that the router still pays.
