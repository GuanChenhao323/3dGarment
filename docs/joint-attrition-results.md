# S236. Which designs require a numerical prediction?

[Disjoint first failures](../reports/joint_attrition.csv) · [Server join](../experiments/structure/joint_attrition.py) · [Public checks](../tests/test_joint_attrition_reports.py)

This is a retrospective decomposition of the 500 development designs. It joins [S230 first proposals](count-vote-results.md), [S224 gather scores](paired-role-results.md) and [S209 reference groups](gather-separation-results.md) by rank, plan and drawing receipts. We checked that every image has the same signed-order outcome and novelty flags across the corresponding archives. The gather readers use one generated plan per image, the same signed map for grading and the same conditional amount predictions. We do not use the S230 lookup instructions. No new training, selection or projection was performed.

## What changes under a correction trained by cross entropy?

| Reference demand | Designs | Signed layout | All donors, Original | All donors, CE | All amounts, Original | All amounts, CE |
|---|---:|---:|---:|---:|---:|---:|
| No gather |162|125|116|119|116|119|
| Gather, compatible with 1.10 |42|33|26|26|26|26|
| At least one gather separated from 1.10 |296|143|70|86|2|2|
| All with gathers |338|176|96|112|28|28|
| All |500|301|212|231|144|147|

A donor pass requires the correct set of requested gathers, with the right donor for each. An amount pass also requires every predicted ratio to satisfy the S209 instruction tolerance of 3 mm at the reference receiving length. When no gather is required, success at both stages means a compatible order and no predicted gathers. There is no numerical prediction to test. The aggregate increase of three complete amount sets comes entirely from this group. Equal totals do not establish identical successful images.

Compatibility with 1.10 means that at every gather the reference and 1.10 admissible donor-length intervals overlap at the reference receiving length. This does not guarantee that issuing 1.10 passes the instruction check. The 42 designs in this row differ from the 42 novel graphs. Only two images belong to both sets.

![Cumulative gather checks](../paper/gather_attrition.svg)

## Where structure fails first

Read each row from left to right. Each image appears once, at its first failure or in the last column. The order is the declared dependency of these checks. A failure at one stage can hide other problems.

| CE on Joint first | Images | Stitch count | Panel count | Panel graph | Order or flip | Gather count | Sites | Donor | Amount | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Familiar contour |389|105|0|5|7|46|2|5|77|142|
| New contour on familiar graph |69|36|0|2|6|11|1|1|7|5|
| New graph |42|32|2|2|2|4|0|0|0|0|

Of the 111 unfamiliar contours, 16 have no gathers. All five CE successes are from these 16. Among the other 95, only 24 have the correct signed layout. Seven survive through the donor test and none through the amount test. On new graphs, 38 of 42 fail before any gather choice can count. Neither a more accurate amount reader alone nor a different choice of donor can correct these 38 drawings under fixed layout.

The two obstacles require different interventions. A generator for new graphs needs to change stitch counts and partners. To isolate the numerical question, test amount generation on layouts that support the target, and report the corresponding all-image denominator. Compare against the constant and training lookup controls on designs with a real gather. A gain from suppressing false requests on plain garments cannot establish amount recovery.

## Replay

Use the [existing server paths](sewn-spacing-replay.md) and sealed S209, S223, S224 and S230 archives. Repeat with `--published` on the module command to verify the recorded results. First eight `88c6da1a`, all 500 `85383266`.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_joint_attrition.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.joint_attrition "$star"
python -B -m pytest -q -p no:cacheprovider tests/test_joint_attrition_reports.py
```

In the CSV, `both` records a panel-count failure after a correct stitch count. `sewn` records a signed-order failure after the graph matches. `count` refers to gather count. The family and demand margins use `all`. Sum disjoint cells only. The public test recovers the earlier cumulative totals and checks every bar against those cells.
