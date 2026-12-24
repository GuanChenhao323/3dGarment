# S218. Whole-design count learning improves direction totals but loses one complete program

[Training protocol](learn-gather-count.md) · [Replay](learn-gather-count-replay.md) · [Counts](../reports/learned_count_scores.csv) · [Paired changes](../reports/learned_count_pairs.csv) · [Decision](../reports/learned_count_gate.csv)

The [supplied count test](neural-gather-count-results.md) gave a ceiling of 104 directed successes on 296 separated images for this ranking. We tested an autonomous correction to the three-way reader's score for every possible number of gathers. Each training design counted once in the loss. No option could change seam order, re-rank sites, exchange donors or adjust a ratio.

## Frozen evaluation

| Count score | Correct count on 296 | Sites | Donors | Donor gains / losses | All amounts | Donors on 500 | All amounts on 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original |77|76|70|0 / 0|2|212|144|
| Context |83|81|76|10 / 4|1|218|143|
| Shifted image |83|81|77|12 / 5|1|220|144|
| Aligned image |85|82|77|14 / 7|1|220|144|

The 153 incompatible orders in the separated set and 199 overall remain in the denominators. Context uses only information derived from the predicted seam probabilities and counts. All policies have indirect access to image information in those probabilities. The shift control cycles the extra image features by one position in each split. Its training loss also decreased, so agreement between the two image branches in aggregate does not imply the same decisions.

The aligned model gained 17 correct counts and lost nine on the 296. For all donors it gained 14 and lost seven, a change of +2.36 percentage points. The paired 95% interval was [−0.68, 5.41] by image and [−0.58, 5.54] by signed order. The count difference was +2.70 points with intervals [−0.68, 6.08] and [−0.67, 6.12]. The full-population complete program total hid three gains and three losses. The separated group gained no complete programs and lost one.

Among 111 unfamiliar contours the aligned model recovered ten directed sets versus seven and five complete gather programs versus four. Among 42 new graphs, no arm recovered the count on a compatible order.

## Decision

The aligned model cleared the registered count and direction thresholds. The intervals include zero and it tied the shifted control on both directed totals. There is no basis here to attribute the gain to the aligned image. The amount threshold failed. Keep the original reader for construction. This experiment does not support a claim that improved counts produce more feasible drawings.

Training, prediction and grading receipts start with `b4265867`, `f41a8271` and `a1adc57c`. The independent scoring replay checked every baseline against S217. Run `python -B -m pytest -q -p no:cacheprovider tests/test_learned_count_reports.py` to recheck all aggregate changes and thresholds.
