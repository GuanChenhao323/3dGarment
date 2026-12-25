# S232. A shared interpolation weight reaches at most 313 signed orders

[Protocol](count-score-bound.md) · [Exact sweep](../experiments/structure/count_score_bound.py) · [Counts](../reports/count_score_bound.csv) · [Previous image selectors](contact-count-selector-results.md)

Each design has at most four plans. We interpolate between the original score or vote count and a learned image score. The same weight applies to all designs. No archived cost required adjustment at the original optimality tolerance.

For any two plans, the difference of the interpolated scores is affine in the weight. Unless identical, they can exchange order at most once. Evaluate every crossing exactly, including ties at isolated points, then one midpoint in every open interval. Identical lines always favor the earlier plan. The endpoints reproduce the original 301, voting 311, Direct 289 and Parts 282 signed matches on 500 images. We also count the designs that could succeed if a reference chose a separate weight on each image.

| Base | Image score | Points incl. endpoints | Best shared | Best shared with safeguards | Per-image upper bound | Most unsupported hits at ≥311 overall |
|---|---|---:|---:|---:|---:|---:|
| Original cost | Direct |918|312|None|335|1|
| Original cost | Parts |865|309|None|332|None|
| Votes | Direct |290|311|None|332|0|
| Votes | Parts |352|313|313|330|1|

Safeguards require 100 complete instruction programs, 29 unfamiliar signed orders, five novel signed orders and one signed order among the 11 that had no supporting vote. An empty feasible set is encoded as −1. Each column uses its own maximum. The per-image bound allows a different choice on each design and applies no safeguards. The 366 signed successes in the [candidate bank](count-frontier-results.md) therefore exceed even what any one of these four families can reach with individually chosen weights.

Even the unrestricted shared optimum falls below 316. No deployment weight is selected. The 313 is an upper bound for these rules on the observed designs. The independently measured voting result remains 311. Further tuning of these scalar weights cannot meet the registered target.

## Replay

Use the same server environment and sealed S231 inputs.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_count_score_bound.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.count_score_bound "$star"
python -B -m pytest -q -p no:cacheprovider tests/test_count_score_bound_reports.py
```

Append `--published` to the module command to compare the regenerated output. Checks include an isolated three-way tie, nearby distinct crossings and a comparison to exhaustive evaluation of all candidates at each point on random small examples. Pilot `de73fb7a`, full `0e1b7ab4`.
