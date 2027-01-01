# S462. A single simulated answer can repair unqueried instructions

The [preregistered development comparison](one-gather.md) changes the input to the original Height plan. A predicted edge pair can request one gather ratio. A simulated respondent declines unless the independent declaration names the same edges, gathering operation and donor. The response is a multiplier rounded to 0.01. Both availability and value are privileged information. No human participated. The result cannot be compared to an image-only generator as a model improvement.

## Where to send the answer

We found 1,186 training positions with varying ratios within an ordered label at a particular structural bundle. A pair of positions qualifies for sharing if they appeared together on at least eight training designs and always agreed in log ratio to within 1e−6. For each design the question selected the largest direct set of recipients, including itself. Original label probability and then stitch order broke ties. The query and recipients were sealed before reading the answer. The broader control uses every predicted variable gather, leaving fixed 1.10 gathers and ease untouched. See the [selection code](../experiments/structure/one_gather.py) and [independent response and scoring code](../experiments/structure/grade_one_gather.py).

Of 500 inputs, 189 had no predicted variable gather, 157 requests were declined and 154 received a value. In 129 answered cases the trained rule selected more than one recipient. The addressed command passed on 18 designs initially and on all 154 with a response after rounding. This left 136 direct repairs. The other 346 designs retained the original commands in every arm.

| Policy | Named programs | Signed order | Exact contour | Other hits gained | Other hits lost |
|---|---:|---:|---:|---:|---:|
| Height | 77 | 119 | 78 | 0 | 0 |
| Single | 77 | 119 | 78 | 0 | 0 |
| Tied | 83 | 125 | 83 | 269 | 0 |
| All | 91 | 133 | 90 | 396 | 31 |
| Constant | 76 | 117 | 77 | 14 | 26 |

Named requires all instructions to agree at the specified addresses. Signed permits a common cyclic assignment of the sewn edges with flips preserved. Exact also checks intervening free edges. Each column counts designs out of 500 except the last two, which count individual instructions outside the question. Constant supplies 1.50 to Tied recipients only when a response exists. Each row retains 211 complete sets of operation types and 201 complete directed sets at sewn resolution. No rule changes the layout. The [score table](../reports/one_gather_scores.csv) includes all subgroups.

## What changed

Only one of the 154 answered designs passed the named test initially. Correcting the selected stitch alone left 153 failing. Tied fixed six full designs and lost none (+1.2 percentage points, 95% paired interval +0.38 to +2.26). All fixed 15 and lost one (+2.8 points, +1.29 to +4.49). The [paired estimates](../reports/one_gather_pairs.csv) resample 325 contour groups. The six Tied gains came from six different groups. All still gained 12 net after removing the group contributing the largest gain.

On unqueried stitches, Tied improved 111 designs and worsened none by hit count. All improved 126 but worsened seven. Tied and All each recovered six named programs among the 111 unfamiliar contours compared with four initially. Neither recovered a complete program among the 42 unfamiliar graphs, even with 20 answers. None of those graphs had a complete set of operation types.

The [decision rule](../reports/one_gather_gate.csv) selects All for the [drawing experiment](gather-drawings.md) because it led on complete named programs and total unqueried hits. We retain Tied as a secondary comparison to track the cost of broad sharing. Identical ratios within these training examples do not establish a shared physical parameter. The named correspondence also need not agree with a geometric assignment on a generated drawing.

## Reproduction

Use the [S450 environment and run_stage](repeated-presence-results.md#reproduction) with the [S461 archives](bundle-success-results.md#reproduction). The first eight and the full 500 were replayed at both stages.

```bash
QUERY=ecc656cb49c01a8193eea8e869b32d90fdd23080ce9ac4e91949b90cf5fa6af7
run_stage experiments.structure.one_gather "$ROOT" "$PAIRED" "$DATA"
run_stage experiments.structure.grade_one_gather "$ROOT" "$PAIRED" "$REFS" "$QUERY"
python -B -m pytest -q -p no:cacheprovider tests/test_one_gather.py tests/test_grade_one_gather.py tests/test_one_gather_tables.py
```

Protocol 58fa83cd, questions d0922be4, scoring caf32844, checked aggregates 10127450. Full scoring receipt `3b3f1f2959c88446d76bd260dacc1c6afbccf930829b0ec73d7dc1110ea9cf81`.
