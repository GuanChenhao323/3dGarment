# S105. Treating a free interval as one curve retains the extra verifications

[Protocol](interval-matching.md) · [Initial matching](../reports/interval_matching.csv) · [Independent checks](../reports/interval_scores.csv) · [Paired changes](../reports/interval_contrasts.csv) · [Representation](../experiments/structure/interval_matching.py) · [Evaluation](../experiments/structure/grade_interval_matching.py)

The original geometric evaluator can change its decision when an edge is split without moving the boundary. [Removing free edges](sewn-verification-results.md) eliminates this competition but can conceal a misplaced unsewn interval. Here each side represents every maximal continuous run of unsewn edges as a piecewise curve. Free curves remain in the assignment and can take matches from sewn edges. This is a sensitivity analysis on 500 development images. No model weights, generated coordinates or signed instructions changed.

## What changed before solving?

| Representation for matching | Geometry complete | Gained / lost | Program complete | Gained / lost |
|---|---:|---:|---:|---:|
| Original edges | 141 | 0 / 0 | 126 | 0 / 0 |
| Resample free edges separately | 141 | 0 / 0 | 126 | 0 / 0 |
| Whole runs on generated side | 139 | 4 / 6 | 127 | 2 / 1 |
| Whole runs on target side | 146 | 7 / 2 | 134 | 8 / 0 |
| Whole runs on both sides | 152 | 11 / 0 | 138 | 12 / 0 |
| Both sides, denser polyline | 152 | 11 / 0 | 138 | 12 / 0 |

Each row keeps all 500 inputs and uses the original geometric panel assignment. Rejections and incompatible sewn endpoint counts cannot give a complete match. The remaining 180 Geometry and 174 Program drawings went through edge assignment. The map-change counts apply to those drawings only. Merging both sides changed the sewn-endpoint maps for 14 Geometry and 16 Program drawings. Sampling each constituent curve at 257 instead of 129 points before computing the 16 comparison points changed none of these maps. This is a numerical check at one refinement, without a guarantee for arbitrary subdivisions, centroids or curve parameterizations.

All 23 additional complete matches preserved signed cyclic order and the presence of intervening free intervals. The Program input with two extra intervals in [S104](free-intervals-results.md) did not pass. None of the 111 unfamiliar contours achieved a complete match. Resampling alone failed to recover any complete case. The weaker and mixed results of changing only the generated side do not support inserting this change in the generator to claim a better score.

## What changed after solving?

On the original solved coordinates, all five newly verified Geometry Procedure outputs and all eight newly verified Program Emitted outputs from S103 verified again. Neither primary pipeline lost a previous verification. Independent verifications were 84 for Emitted and 81 for Geometry Procedure, with 14 paired gains and 11 losses. Joint successes were 72 and 67, with 12 gains and seven losses. The [original scores](paired8-results.md) remain 76 versus 76 and 64 versus 63. On identical Program drawings the verification advantage over lookup remained five gains and two losses. The movement budget and the geometry do not explain the difference between evaluators.

The result meets the criterion for reporting this secondary check. The representation uses knowledge of which target edges are sewn. This information comes from the reference during evaluation and never goes to a generator. A separate generator intervention is required to improve the primary endpoint. The larger obstacle from [S102](free-competition-results.md) remains at the panel level.

## Reproduction

Use the [S103 environment](sewn-verification-results.md#reproduction) and the S104 records. Omit `--published` for a fresh run. The original matcher and all sensitivity analyses are separate. The plot is constructed from analytic distances and public counts.

```bash
taskset -c 27 "$py" -B "$s/grade_interval_matching.py" "$star" "$Large/paired" "$Refs" "$Validation" "$address" --published
"$py" -B -m experiments.structure.plot_free_competition
```
