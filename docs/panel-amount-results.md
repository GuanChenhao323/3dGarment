# S229. Panel-level ratios fit the requests but recover no more complete designs

[Protocol](panel-amount-training.md) · [Replay](panel-amount-replay.md) · [Whole designs](../reports/panel_amount_scores.csv) · [Paired changes](../reports/panel_amount_pairs.csv) · [Errors](../reports/panel_amount_errors.csv) · [Decision](../reports/panel_amount_gate.csv)

## What the generator could observe

The [previous upper bound](gather-call-bound-results.md) used the sewing calls in a reference program. Here the grouping used only the two anonymous panel addresses and donor direction in Original's own output. Among 2,477 predicted gathers in 500 designs, 475 belonged to a group of two or more. There were 2,165 ordered panel pairs with predicted gathers. All arms kept the same 301 compatible orders, 220 sets of gather sites and 212 fully directed sets.

For **every one of those 212 designs**, one continuous amount per observed group was compatible with the reference at 3 mm. This includes the 70 directed sets among the 296 separated designs. The calculation allows the evaluator to select an amount in the intersection of the intervals for a group. A design with no requested gathers passes vacuously. No such information went into prediction.

## Learning the values

The models saw identical labelled training requests. Edge and Panel have the same learned layers and optimization schedule. Post averages the outputs of Edge before decoding each group's median. Panel pools both hidden states and original logits during training and prediction. Only 22 of the 70 directed separated designs contained a group with multiple requests. The other 48 cannot benefit from averaging at inference. The shared training objective can still affect singletons.

| Method | Single hits / 226 | Shared hits / 148 | All hits / 374 | Design mean error (mm) | Complete / 296 | Gained / lost vs Original |
|---|---:|---:|---:|---:|---:|---:|
| Original |38|34|72|28.565|2|0 / 0|
| Edge |40|36|76|27.293|2|0 / 0|
| Post |40|37|77|27.263|2|0 / 0|
| Panel |43|37|80|27.241|2|1 / 1|

The hit columns and mean errors condition on the 70 designs with the correct directed sets. The final two columns retain all 296, including order failures. Panel and Post passed the same number of shared requests. Panel's three extra hits relative to Post were a net increase on singletons. Panel gained one and lost one whole design against each control. The paired change was 0 percentage points, with a 95% interval of −1.00 to +1.01 points after resampling the 227 distinct generated streams.

All four policies completed 144 of 500 designs, four of the 111 unfamiliar contours and none of the 42 novel graphs under this instruction test. Among the 42, just four had an order match and none matched the reference gather count. No adjustment of amounts alone can pass a missing direction or order. These measures concern requests before projection. They do not imply that a drawing is geometrically valid.

## Decision

The registered five-design improvement and superiority to both controls failed. We retain Original and end pooling trials on this representation. The grouping can express feasible values on the directed subset. Predicting those values remains difficult, particularly for the singletons that account for 183 of Panel's 294 errors. The test does not show that the source image lacks numerical evidence.

Private prediction digests `2a2746d6`, `6e1b9fe0`. Grading digests `12f1231b`, `a03c343f`.
