# Does the predicted program fit its own drawing?

We held each image-generated outline and stitch list fixed. Within a group with exactly the same structural choices, we applied every distinct predicted program to every recipient. The original assignments produced **2.26 more joint successes per 500 images** than the mean over permutations, averaged across three fits. This is a small conditional association on development data. Only six groups contributed any variation to the primary statistic.

[Registered intervention](program-exchange.md) · [Projection](../scripts/exchange_programs.py) · [Independent grading](../scripts/grade_program_exchange.py) · [Assignment analysis](../scripts/analyze_program_exchange.py)

## Results

All 500 inputs remain in the denominator. There were 316 generated structures, including 64 repeated structures covering 248 drawings. Programs differed across members for at least one fit on 133 drawings. The three fits and all their donors produced 1,113 distinct recipient and program combinations. After reuse of identical archived projections, 497 new solves were needed. Every first-fit score replayed exactly.

| Fit | Drawings exposed to a different program | Original joint successes | Mean under exchange | Difference |
|---|---:|---:|---:|---:|
| 1212 | 121 | 76 | 74.60 | +1.40 |
| 1214 | 124 | 76 | 74.00 | +2.00 |
| 1215 | 125 | 78 | 74.61 | +3.39 |
| Mean across fits | 133 in union | 76.67 | 74.40 | +2.26 |

A joint success requires independent geometric verification, complete recovery of reference requests and compliance with the emitted program. The mean gain was 0.45 percentage points. Geometric verification increased from 78.59 to 80.67 and complete instruction sets from 91.51 to 94.33. Stitch-level hits increased from 8,526.90 to 8,591.33. Mean panel IoU changed from .742365 to .742911, stitch F1 from .766466 to .766905. Mean cutting failures went from 72.50 to 72.00. These secondary outcomes are descriptive. The earlier comparison against the training mode found [no reliable garment-level advantage](typed-transfer-results.md).

## How much can assignment change?

For a group of size n, let A be the integer matrix of joint successes summed over fits, with recipients in rows and donors in columns. The original total is its trace. Its expectation under a uniform permutation is the sum of all entries divided by n. The same donor assignment is used for all fits. With the programs and multiplicities held fixed, the smallest and largest totals over all assignments correspond to 71 and 78 successes per fit. These extremes use references.

Of 10,000 permutations, 270 reached or exceeded the observed total. The registered one-sided tail fraction including the observed case was .02710. For a separate exact check, assign recipients in order and count partial assignments by used donor subset and integer total. Convolve group histograms. This gives .02718. The result depends on exchangeability within these groups. A design can vary in shape and image evidence even at identical generated topology. This test does not establish causality or substitute for an independent held-out test.

[Post hoc sensitivity](../reports/exchange_sensitivity.csv) removed each of the six informative groups in turn. The groups covered just 41 drawings. The remaining total advantage ranged from 1.65 to 2.31 successes, with exact tail fractions from .01549 to .06351. Two omissions moved the tail fraction above .05. We retain image-conditioned instruction prediction for further study, with limited evidence for its effect size. The [attainable program study](program-capacity-results.md) further limits gains from selecting among the current classes.

[Full table](../reports/program_exchange.csv) · [Decision](../reports/program_exchange_decision.csv). For the average rows divide observed, minimum, maximum and the expected fraction by the seeds column. IoU and F1 are summed millionths. The sensitivity table expresses changes in millionths of a success.

## Replay

Use the [private environment](typed-links-results.md#replay) after both [additional fits](typed-repeat-results.md) and [first-fit transfer](typed-transfer-results.md). On fresh archives execute in order. For existing archives use the last two checks.

```bash
twice scripts/exchange_programs.py "${d[@]}" "$star"
twice scripts/grade_program_exchange.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/analyze_program_exchange.py "$star"
nice -n19 "$py" -B scripts/exchange_sensitivity.py "$star"
nice -n19 "$py" -B scripts/analyze_program_exchange.py "$star" --published
nice -n19 "$py" -B scripts/exchange_sensitivity.py "$star" --published
```
