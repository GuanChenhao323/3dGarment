# S396–397. How much can a local score change?

The [local menu](neighbor-closure-results.md) admitted 21 of 42 unfamiliar multigraphs. Joint already recovered eight. We asked whether an ideal choice of bounded scores could recover the 13 missed targets within reach. **With the tested limit of ln 2 per option, at most two of those 13 can win.** Even retaining all eight original hits, the ceiling is 10/42. The drawing gate required at least 11. This test grants access to the correct graph and independently adjustable coefficients for every design. The autonomous Local model actually achieved 7/42.

![Recoverable graph errors under three limits on changing option scores](../paper/local_score_limits.svg)

The earlier [whole-triple ceiling of ten](contact-votes-results.md) came from the absence of proposals. Here the menus contain more correct graphs, but other legal layouts always score higher for 11 of the 13 reachable misses under the specified perturbations. The two ceilings happen to coincide. Neither applies to a model with different image features, base scores, interactions, legal layouts or a larger score budget.

## What changed in the autonomous scores?

For each scoring rule we compared the best legal score in the local menu with the best legal score in that same menu under the correct anonymous multigraph. We reoptimized both choices. Only the 21 inputs with a feasible target have a finite comparison.

| Scores | Median deficit on the 13 original misses, nats | Misses reduced to a tie | Original hits lost |
|---|---:|---:|---:|
| Joint |39.844|0|0|
| Shift |42.023|0|0|
| Local |39.795|1|2|

A tie means that the correct graph can attain the winning score within 0.0001 nats. Over these 13, Local reduced seven deficits and increased six relative to Joint. Even allowing each Local adjustment to be independently attenuated or disabled left 12 of 13 unable to beat the original proposal. We therefore ruled out recovering the required three designs by selective damping on this menu.

[Plan](local-option-bounds.md) · [Implementation](../experiments/structure/option_bounds.py) · [Score deficits](../reports/option_bounds.csv) · [Paired changes](../reports/option_bounds_pairs.csv)

## Competing with all layouts

Let $S(y)$ be the sum of Joint option scores for layout $y$. Two choices in one slot can each move by at most $b$ in natural log units. Write $d(x,y)$ for the number of slots where layouts differ. For any perturbation $u$ within the box, the following bound holds.

$$
S_u(y)-S_u(x) \le S(y)-S(x)+2b\,d(x,y).
$$

For a fixed $y$, giving its selected options $+b$ and every other option $-b$ gives equality against **every** $x$ simultaneously. Therefore a target-compatible $y$ can win under some such scores exactly when the right side is nonnegative for all legal $x$. Ties are treated conservatively in the numerical test.

We start with the original Joint solution as the only rival. We ask for a target-compatible layout satisfying the inequalities collected so far. An infeasible search excludes all remaining target-compatible layouts. For a candidate we apply the favorable perturbation and solve for the strongest distinct rival without the target constraint. A strict win provides a witness. Otherwise a decisive rival supplies another inequality, linear in the binary option indicators because the rival is fixed. We retain a tolerance of 0.0001 nats, permit 2,000 nodes per solve and 64 rounds, and classify ties and search limits as unresolved. All comparisons here resolved. At most six candidate rounds were needed. A toy problem with three independent self seams checks the decision against exhaustive enumeration, including a case that passes the first comparison and loses the second.

| Bound per option | Ruled out by original | Ruled out by later rival | Can win graph | Can win signed order | Overall graph ceiling |
|---|---:|---:|---:|---:|---:|
| ln 2 |10|1|2|1|10/42|
| 2 ln 2 |6|4|3|2|11/42|
| 4 ln 2 |0|2|11|9|19/42|

The middle columns refer to the 13 original graph misses with a correct graph in the menu. The signed-order test additionally requires cyclic order and flips. Two of the 13 lack such an assignment even without any score restrictions. Among the three reachable graph misses on unfamiliar external adjacencies, none can win at either smaller budget. One can win at the largest budget, and none can win with the correct signed order. Higher budgets are sensitivity checks with privileged per-design changes. They do not predict the effect of scaling a learned classifier.

[Decision rule](all-layout-rivals.md) · [Separation algorithm](../experiments/structure/all_layout_rivals.py) · [Evaluation](../experiments/structure/check_local_competition.py) · [Counts by budget](../reports/all_layout_rivals.csv) · [Exhaustive test](../tests/test_all_layout_rivals.py)

## Replay

Use the [S394–395 archives and environment](neighbor-closure-results.md#reproduction). The first stage runs eight eligible pilot cases and the second runs four. Each pilot is part of its full population. Replace the phase loop with `--full --published` to verify existing results against the committed tables. The receipts below hash the full done.json files.

```bash
for module in option_bounds check_local_competition; do
  for phase in "" "--full"; do
    python -B -m "experiments.structure.$module" "${draw[@]}" "$REFS" $phase
  done
done
```

| Stage | SHA-256 |
|---|---|
| Best target against original | `081a05fb20aa3fccbd56c7710fc8002aad8af9efef9e6a5cbac0dc3e738f7a61` |
| All legal rivals | `93f1a04ffac0f2038450598c98388b889e72236f79658be46b6619d564ed71bc` |
