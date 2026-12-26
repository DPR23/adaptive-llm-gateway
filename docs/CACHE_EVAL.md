# Semantic cache: how often would it serve the wrong answer?

A semantic cache answers a new question with the stored answer to a similar one. The risk is a
**false hit**: the questions look alike, but the answer is different.

**Result.** The default threshold of 0.92 holds up. On held-out pairs it served 82 of 762 true
duplicates (10.8%, 95% CI 8.5 to 13.0) and none of 762 look-alikes. Lexical guards did not improve
those results. We keep them because the embedder cannot see a changed number or a dropped "not":
without guards, 93% to 100% of questions edited that way were served at 0.92.

    python scripts/download_model.py && python scripts/download_mqp.py && python scripts/eval_cache.py

Every number here is in `reports/cache/metrics.json`, which that command regenerates.

## Data and method

Medical Question Pairs (MQP) has 1,524 patient questions. For each one, a doctor wrote a rewording
with the same answer and a similar question with a different answer. We split by source question into
halves, chose the threshold on one half (tuning) and report the other half (test). Five tuning rows
that reuse a test sentence were dropped. The guard rules were also refined on tuning pairs only.
Intervals come from 2,000 bootstrap resamples of source questions. Where no false hit was seen, the
upper end is the exact one-sided 95% binomial bound, because a bootstrap would wrongly say 0.

| Metric | Definition |
|---|---|
| Recall | duplicates served / all duplicates |
| False-accept rate | look-alikes served / all look-alikes |
| False-hit rate | look-alikes served / everything served, which is 1 - precision |

The false-hit rate is the one a user feels, and it depends on how common true duplicates are. MQP is
50% duplicates by construction, so we also compute it for an assumed duplicate rate *d*:
`(1-d) * false-accept / ((1-d) * false-accept + d * recall)`.

## Threshold

The rule: the lowest threshold that keeps the false-hit rate at or below 5% if 20% of candidate pairs
are true duplicates. Tuning gave 0.92. Test results, guards on, in percent:

| Threshold | Recall | Wrong / served | False-hit rate, d = 50% | d = 20% | d = 10% |
|---|---|---|---|---|---|
| 0.80 | 53.4 [49.9, 56.8] | 39 / 446 | 8.7 [6.3, 11.1] | 27.7 [21.2, 33.4] | 46.3 [37.7, 53.0] |
| 0.86 | 32.7 [29.3, 36.0] | 8 / 257 | 3.1 [1.2, 5.3] | 11.4 [4.6, 18.4] | 22.4 [9.7, 33.7] |
| 0.88 | 24.5 [21.4, 27.6] | 4 / 191 | 2.1 [0.5, 4.3] | 7.9 [2.0, 15.3] | 16.1 [4.3, 28.9] |
| 0.90 | 15.6 [13.0, 18.2] | 2 / 121 | 1.7 [0.0, 4.3] | 6.3 [0.0, 15.4] | 13.1 [0.0, 29.0] |
| **0.92** | 10.8 [8.5, 13.0] | 0 / 82 | 0.0 [0.0, 3.5] | 0.0 [0.0, 12.7] | 0.0 [0.0, 24.7] |

- **Zero false hits is not proof of 5%.** With 762 look-alikes the test can only rule out a
  false-accept rate above 0.4%. At d = 20% that still allows a false-hit rate of up to 12.7%.
- **The choice is noisy and depends on the assumption.** Over bootstrap resamples of the tuning half
  the same rule picks between 0.86 and 0.92. Assuming d = 30% it picks 0.87, and at 50% it picks 0.83.
- **Safety costs hits.** 0.92 misses about nine in ten of these rewordings. Lower it only after
  measuring the real duplicate rate, or where a wrong answer is cheap.

Embeddings are worth their cost: ROC AUC is 0.881 [0.866, 0.895], against 0.741 [0.720, 0.761] for a
word-overlap baseline. Under the same rule the baseline served 2.2% of duplicates, and 3 of its 20
hits were wrong.

![False-hit rate against recall for both embedders](../reports/cache/trade_off.png)

*Test half at its own 50% duplicate rate, guards off. Points mark similarity thresholds.*

## Guards

`cache/guards.py` vetoes a hit when numbers, units, negation, a listed antonym or quoted text differ.
It takes about 30 microseconds per pair on the machine used here.

**On MQP they do not help.** At 0.86 they cut recall by 1.4 points [0.7, 2.4] and changed the
false-hit rate by -0.2 points [-1.0, +0.2]. At 0.92 they cost 1 of 83 true hits, and there was no
false hit to remove. Because vetoed duplicates rank last, AUC falls to 0.847 [0.829, 0.865].

**MQP lacks the case they exist for.** Its look-alikes are different questions, not near copies. So we
edited the test half's source questions by rule and compared each one with its original:

| Edit (generated, not labelled) | Pairs | Median similarity | Served at 0.92 | With guards |
|---|---|---|---|---|
| Number doubled | 225 | 0.988 | 96% | 0% |
| Negation dropped | 93 | 0.997 | 100% | 17% |
| Antonym swapped | 230 | 0.987 | 93% | 10% |

These edits score higher than nearly every true rewording, so no threshold can stop them and still
serve rewordings. The
"with guards" column is optimistic: the edits mirror the rules, and the antonyms come from the
guards' own list. We do not know how common such edits are in real traffic.

![Share of pairs served at each threshold, without and with guards](../reports/cache/served_by_threshold.png)

**One rule changed because of the data.** The first version vetoed any difference in numbers or
negation. At 0.86 on the tuning half it lost 42 of 271 true hits to remove 2 of 7 false ones, because
people add an age or a "can't" when they reword. Now a number missing from one side, or a flipped
negation, counts only if the questions share at least half their words. That loses 5 of 271 and
removes none.

Invented examples, with measured similarity:

| Cached question | New question | Similarity | Guard |
|---|---|---|---|
| Is 5 mg of melatonin safe? | Is 50 mg of melatonin safe? | 0.952 | numbers |
| Should I take this pill with food? | Should I not take this pill with food? | 0.966 | negation |
| How do I install Redis on Ubuntu? | How do I install Redis on Fedora? | 0.889 | none |
| How much ibuprofen can an adult take in a day? | What is the daily ibuprofen limit for adults? | 0.885 | none |

The last two show the limit of the approach: the wrong match scores higher than the right one, and no
guard looks at names.

## What this does not tell you

- **Production hit rate or false-hit rate.** MQP is medical, English, single-turn and adversarial, and
  its rewordings are deliberately far from the original. Real repeats may be closer.
- **The effect of cache size.** Each new question is compared with one stored question. A real cache
  returns the best of thousands, which gives a false hit more chances.
- **Anything about the quoted-text rule.** It never fired on the tuning half.
- **Label quality.** Each label is one doctor's judgement, and the same 11 doctors wrote both halves.

To close the gap, sample served semantic hits in production, have people label them, and rerun the
threshold rule with the measured duplicate rate.
