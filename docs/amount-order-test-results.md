# S237. Most correctly directed designs admit their own monotone curve

[Plan](amount-order-test.md) · [Ranking](../reports/amount_order_pairs.csv) · [Bounds](../reports/amount_order_bounds.csv) · [Decision](../reports/amount_order_gate.csv)

## Does the frozen reader order the amounts?

We reused all 500 first proposals, including 199 with no signed map. Of the 301 compatible proposals, 176 had gathers. For the 1,028 mapped target gathers we read the median assigned to the target donor even if the model would have skipped the site. This isolates one output of the model using reference addresses and directions during analysis.

| Comparison | Plans | Images | Units | Possible pairs | Correct | Tied | Reversed | Plan mean and 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Same generated layout, stitch and donor across images |16|52|91 image pairs|515|164|13|39|66.7% [48.5, 83.1]|
| Different requests within an image |80|104|104 images|4246|1510|41|470|69.2% [61.1, 76.9]|

The last three counts partition the pairs with disjoint prediction intervals. We give ties half credit and average within unit, then within layout, then over layouts. Simply counting comparisons would give the between-image result as 78.9%, heavily weighting repeated designs. The plan interval includes 50%. Evidence for image-specific ordering is inconclusive. The within-image comparison can exploit position and garment structure alone.

## How far can calibration go?

The frozen decoder returns an integer median between 0 and 128 in removed-fraction coordinates. A new monotone function may choose any real ratio in [1.10, 3] per bin while respecting order. All bounds below use the reference. No prediction receives these curves.

| Reader on 296 separated designs | Directed | Unchanged | One shared monotone map | Monotone map per design | Unordered map per design |
|---|---:|---:|---:|---:|---:|
| Original |70|2|13|51|69|
| CE |86|2|17|61|83|

At bin b, combine all required prediction intervals by intersection. Set the value to the largest lower limit seen through b. If this exceeds the current upper limit then one earlier or tied requirement conflicts with the current one. Otherwise these values form a feasible map. Every contradiction involves at most two requirements. Removing internally contradictory designs leaves only pairwise conflicts. A maximum clique of mutually compatible designs is therefore exact for the shared bound. A greedy coloring bounds branch size during enumeration. The implementation checks every saved rational witness against every directed design and tests the search against enumeration on synthetic inputs.

The best shared mapping leaves 57 of 70 Original designs incomplete. With private maps 19 remain impossible, including one that fails on a tied bin even if ordering is dropped. The analogous CE numbers are 69, 25 and three. A flexible private curve might simply memorize a few labels. Its ceiling says nothing about learning it. The [earlier scale test](learn-amount-interval-results.md) allowed one multiplier on another reader, so these numbers do not quantify a gain over that scale.

The common calibration fails the ordering criterion. The next test asks whether a garment-specific curve can be predicted without reference ratios.

## Replay

Start from [the research environment](sewn-spacing-replay.md) and [S234 sources](donor-transition-results.md#replay). Add `--published` to the module call for sealed replay. First eight `7cb7b51a`, all 500 `84398153`. The last private record includes the two maximum subsets and their curves. Scores and interval limits are in parts per million.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_amount_order_test.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.amount_order_test "$star"
python -B -m pytest -q -p no:cacheprovider tests/test_amount_order_reports.py
```
