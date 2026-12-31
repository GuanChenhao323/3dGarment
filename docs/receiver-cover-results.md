# S435. Reallocating 13,933 numerical vectors recovers most of the available programs

[Protocol](receiver-cover.md) · [Construction](../experiments/structure/receiver_cover.py) · [Grading](../experiments/structure/grade_receiver_cover.py) · [Training costs](../reports/receiver_cover_training.csv) · [Coverage](../reports/receiver_cover_scores.csv) · [Pairs](../reports/receiver_cover_pairs.csv) · [Intervals](../reports/receiver_cover_intervals.csv) · [Grid and decision](../reports/receiver_cover_gate.csv)

The fixed 15-entry limit in [S434](receiver-vector-budget-results.md) prevented complete training coverage at 137 of the 3,207 labels. Allowing different numbers of candidates at each label raised the number of development cases with a feasible complete program from 204 to 262. The reference selects the correct free-edge layout, instruction labels and numerical values jointly in this test. The [blind experiment](receiver-joint-choice-results.md) measures what a predictor can recover.

![Comparison of reference-assisted and generated programs](../paper/receiver_capacity.svg)

## Why a minimum can be certified

For each label we sort the observed vectors and the mandatory median. The decoded coordinates were monotone in this order for every label. A receiver of length L with target ratio r admits candidate s when L times the absolute value of s/r minus one is at most the tolerance. For ease, both ratios include the offset of one. Each admissible coordinate defines an interval in the sorted list. The intersection for a whole vector is again an interval. We checked contiguity at every tolerance used and verified the 3 mm test against the previous implementation. This empirical ordering is not guaranteed for arbitrary command vectors.

Remove intervals covered by the median. Repeatedly select the smallest remaining right endpoint and discard every interval containing it. The intervals that trigger selections are disjoint. Every feasible cover requires at least one point in each, so the returned list reaches the lower bound given the mandatory median. We retained and rechecked the disjoint witnesses for both reported cover thresholds. Small synthetic tests independently enumerate every subset.

At 3 mm, 11,181 entries suffice for all 181,942 training occurrences. With 13,933 entries the smallest feasible worst error on the integer micrometre grid is 1.801 mm. This takes 13,928 entries before padding. At 1.800 mm it takes 13,939. We use the five residual entries for the largest remaining log distances. This optimum is conditional on the training pool, original label partition and mandatory medians.

| Dictionary | Entries | Scalar slots | Maximum options | Labels above 15 | Total local index bits | Training failures at 3 mm |
|---|---:|---:|---:|---:|---:|---:|
| Receiver with cap | 13,933 | 20,814 | 15 | 0 | 216,871 | 6,676 |
| Minimum at 3 mm | 11,181 | 15,572 | 62 | 137 | 233,640 | 0 |
| Minimax | 13,933 | 19,140 | 76 | 192 | 256,794 | 0 |
| Matched farthest first | 13,933 | 19,140 | 76 | 192 | 256,794 | 227 |

The local fixed-width index uses the ceiling of the base-two logarithm of each menu size. We sum it over training occurrences with the label known. It excludes label transmission and dictionary storage. The maximum grows from four to seven bits. Scalar slots count every vector position including constants. Equal entry counts therefore do not imply equal storage or search costs.

## Do training gains survive on different designs?

| Source | Receiver with cap | Minimum at 3 mm | Minimax | Matched farthest first | All observed plus median |
|---|---:|---:|---:|---:|---:|
| All 500 | 204 | 246 | 262 | 265 | 269 |
| Unseen contours, 111 | 11 | 18 | 19 | 19 | 20 |
| Unseen graphs, 42 | 0 | 0 | 2 | 2 | 2 |
| Newly reachable boundaries, 124 | 77 | 91 | 97 | 97 | 100 |
| Count-assisted, 6 | 1 | 2 | 2 | 2 | 2 |

Minimax gained 61 designs and lost three against Receiver (+11.6 percentage points, paired 95% contour interval +8.39 to +14.86). It gained one and lost four against farthest-first at the same per-label counts. Training optimality did not give better development coverage than this matched control. The allocation accounts for most of the observed difference. Minimax retained 133 of 140 additional feasible programs over the median, passing the registered 126 threshold. The two feasible programs on unfamiliar graphs are upper bounds. They require access to the target during selection.

## Reproduction

Start with [S434](receiver-vector-budget-results.md#reproduction). The training probe uses 32 designs. Keep the dictionary and certificates private.

```bash
cmd=(experiments.structure.receiver_cover "$ROOT" "$PAIRED" "$DATA")
python -B -m "${cmd[@]}" --probe
python -B -m "${cmd[@]}"
python -B -m "${cmd[@]}" --published
for f in "" "--published" "--full" "--full --published"; do
  python -B -m experiments.structure.grade_receiver_cover "$ROOT" "$PAIRED" "$REFS" $f
done
python -B -m pytest -p no:cacheprovider -q tests/test_receiver_cover.py tests/test_receiver_cover_tables.py
```

Revisions 0e31bc71 and e67918a9. Dictionary and evaluation receipts `a964d12ee189e17ce0519034f33ab4ba7a866b5163a02de41183aa9340105ae7` and `3096684f76fc1e4ce4da0e509fdcbdf8d4ec474e2c9e1c589256a6ce4a5acc8a`.
