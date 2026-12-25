# S226. On repeated plans, the image reader exceeds the count bound by six designs

[Audit design](layout-count-bound.md) · [Code](../experiments/structure/layout_count_bound.py) · [Totals](../reports/layout_bound_counts.csv) · [Per-layout differences](../reports/layout_bound_bins.csv)

## A necessary condition that survives remapping

Fix the ordered action stream generated for each image. Let C(g,k) count images with stream g, a compatible signed sewing order and k target gathers. A predictor that sees just g has to choose the same gather count on each appearance of g. Recovering every site and donor requires getting this count right. Its total directed successes therefore satisfy

$$
H \leq \sum_g \max_k C(g,k).
$$

Every bijection preserves the number of gathers. We count them directly in the reference program before assigning individual edges. The order check comes from the earlier structural audit. The inequality holds even if interchangeable panels admit several correspondences. Randomizing the chosen mask independently of the design given the plan cannot increase the expected number above the bound.

For example, suppose four designs with compatible sewing orders share a generated plan. Three targets require two gathers and one requires four. A plan-only rule could succeed on at most three, even with all four labels available. It may succeed on fewer if their required directions disagree.

## What the reader achieved

The 67 repeated plans include 259 images. Of these, 197 have a compatible signed order. The count bound is **163**, matching the earlier [fixed-address bound](plan-matched-exchange-results.md). We learned of the six-design gap from [S224](paired-role-results.md) before specifying this audit.

| Reader | All donors correct | Net over 163 | Plans ahead / tied / behind | Gains / losses | Worst net after deleting one plan |
|---|---:|---:|---:|---:|---:|
| Original |157|−6|8 / 44 / 15|11 / 17|−8|
| CE |169|+6|12 / 43 / 12|18 / 12|+3|
| Independent |164|+1|11 / 41 / 15|18 / 17|−2|
| Paired |168|+5|12 / 45 / 10|16 / 11|+3|

No single repeated plan accounted for the CE difference. The largest contribution was three. The net difference as a share of 259 was +2.32 percentage points with a plan bootstrap interval of [−2.71, 7.12]. The inequality is deterministic on this sample. The interval describes how sensitive the observed advantage is to changing the mix of plans. The development evidence does not establish a positive difference for new plans.

| Population | Images | Count bound | CE directed hits | Net |
|---|---:|---:|---:|---:|
| Repeated |259|163|169|+6|
| Singleton |241|104|62|−42|
| All |500|267|231|−36|

A singleton permits the label-informed comparator to select the one required count whenever the sewing order is compatible. No reader exceeded the bound across the complete population. The argument only concerns instructions derived from a fixed action stream. It places no restriction on a continuous-geometry heuristic or a different planner. It gives no lower bound on the accuracy of real training lookups. All ratios and final coordinates remain separate tests.

## Replay

After [S224](paired-role-replay.md) use the [server environment](sewn-spacing-replay.md). The eight-image check precedes the complete pass. Add `--published` to verify an existing run against the aggregate tables.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_layout_count_bound.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.layout_count_bound "$star" "$paired" "$refs"
python -B -m pytest -q -p no:cacheprovider tests/test_layout_count_bound_reports.py
```

The public bins contain the number of generated plans at each signed difference from their own bound. The regression check reconstructs the total, all gain and loss counts and the smallest net difference after deleting any one generated plan. The 95% intervals resample generated plans 10,000 times, preserving all member images and recalculating the denominator.

Pilot `f51b84eb`, full `427b93c9`.
