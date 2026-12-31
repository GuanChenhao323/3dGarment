# S434. Training coverage improves but a single numerical choice changes little

[Protocol](receiver-vector-budget.md) · [Training](../experiments/structure/receiver_vector_budget.py) · [Scorer](../experiments/structure/grade_receiver_vector_budget.py) · [Training counts](../reports/receiver_budget_training.csv) · [Predictions](../reports/receiver_budget_scores.csv) · [Capacity](../reports/receiver_budget_capacity.csv) · [Pairs](../reports/receiver_budget_pairs.csv) · [Intervals](../reports/receiver_budget_intervals.csv) · [Decision](../reports/receiver_budget_gate.csv)

We verified all 301,662 training seams against the original labels, grouped into 181,942 panel-pair occurrences. Each label retained its median and up to fourteen other whole training vectors. All three menus had 13,933 entries. Far chose the farthest unused vector in log space. Fixed and Receiver added the vector that satisfied the most still-uncovered occurrences, requiring 3 mm agreement at every position in the bundle. Fixed used the within-label median receiving length at each position. Receiver used each training occurrence's actual receiving arc length.

Among 48,785 training occurrences whose label offered more than 15 choices, the resulting menus covered 37,072 with Far, 41,194 with Fixed and 42,109 with Receiver. We then evaluated two separate questions on the same 500 development designs.

| Method | Changed programs | Signed program | Exact boundary and program | Named program | Reference-assisted exact capacity |
|---|---:|---:|---:|---:|---:|
| Median | 0 | 119 | 78 | 77 | 129 |
| Far | 336 | 118 | 80 | 79 | 181 |
| Fixed | 348 | 120 | 81 | 79 | 202 |
| Receiver | 347 | 119 | 80 | 79 | 204 |

The predictive columns use Height's generated structure and labels. Each new method chose the retained vector with the most training hits for that label, using its fitting lengths and the actual lengths for Far. Relative to Median, Receiver gained five signed programs and lost five. Its two net gains on exact programs came from three gains and one loss. It failed the drawing gate. There were zero signed program successes on the 42 unfamiliar graphs across all four methods.

The final column allows a reference to choose a legal boundary, labels and numerical vectors with a common correspondence as in [S433](rank-observed-vectors-results.md). Receiver gained 32 and lost nine against Far (+4.6 percentage points, paired 95% interval +2.07 to +7.29). Relative to Fixed it gained six and lost four (+0.4 points, −0.84 to +1.68). The evidence favors covering frequent training requests. The added contribution from each example's actual length is uncertain. Receiver retained 75 of 140 recoveries available from the full inventory. That misses the 126 required to advance. [S435](receiver-cover-results.md) tests the per-label budget.

## Reproduction

Use the training arrays and archives from [S433](rank-observed-vectors-results.md#reproduction). The first command checks 32 training programs. The first-eight replay rebuilds the dictionaries. The subsequent runs verify their hash before use.

```bash
cmd=(experiments.structure.receiver_vector_budget "$ROOT" "$PAIRED" "$DATA")
python -B -m "${cmd[@]}" --probe
for f in "" "--published" "--full" "--full --published"; do
  python -B -m "${cmd[@]}" $f
done
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.grade_receiver_vector_budget "$ROOT" "$PAIRED" "$REFS" $f
done
```

Revisions 2b37f547 and 36ddb3f6. Prediction and grade digests `f1bb4b6b202350a7d9729d7424c9f4489a9fd1b6a0b4b2d7e0d23c532c079e08` and `0b012f725e42a1697a0bc87007ca8a732923001cbad477c6495b342025251078`.
