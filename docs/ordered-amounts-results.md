# Both the instruction vector and its amount matter on new graphs

[Vector protocol](ordered-bundles.md) · [Amount protocol](ordered-amounts.md) · [Discrete solver](../scripts/audit_ordered_bundles.py) · [Interval solver](../scripts/audit_ordered_amounts.py) · [Tests](../tests/test_ordered_amounts.py)

**Seven of the 42 novel designs admitted a complete program with reference-assisted selection of both roles and amounts.** Changing only one of these decisions admitted one design in each case. The original commands admitted none. All comparisons kept the twelve generated plans, stitched edge order, flips and local structural options fixed. The evaluator could choose a plan and correspondence with access to the answers. A count of seven is an opportunity for a predictor, not its measured success.

![Reference-assisted compatibility under four role and amount choices](../paper/ordered_amounts.svg)

## Which decisions can a new reader change?

| Designs | Ordered candidates exist | Original role and median | Reselect vector only | Adjust shared amount only | Reselect and adjust | Separate scalars with reselection | Global range with reselection |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 500 | 381 | 131 | 143 | 269 | 362 | 362 | 373 |
| Unseen contours, 111 | 45 | 5 | 6 | 17 | 42 | 42 | 44 |
| Novel graphs, 42 | 9 | 0 | 1 | 1 | 7 | 7 | 9 |

[Role vectors](../reports/orderedbundle_scores.csv) · [Continuous ranges](../reports/orderedamount_scores.csv) · [Original alignment](ordered-instructions-results.md). Rows overlap. The totals are distinct designs. Each cell uses one candidate and one simultaneous assignment per successful design. A different candidate or assignment can win in another cell. Neither the attainable numerical values nor an optimal vector are available at inference.

For all nine novel designs with compatible order and flips, the training bank offered a role vector with correct types and directions under at least one correspondence. The original readers found one. Independent choices on parallel stitches produced no additional complete median programs over whole vectors. The per-panel-pair shared parameter and independent changing parameters had identical complete counts for each of the twelve runs on all three cohorts. This agreement is specific to the data and tolerance. A synthetic test exhibits a conflicting pair that needs separate values.

## How the numerical interval is checked

We reuse the [archived training ranges](typed-capacity-results.md) of each observed operation vector for a specific generated panel pair and structural option. An amount is represented in ratio units, using the ratio for a gather and one plus the cap for ease. For reference amount c and receiver length L in millimetres, an accepted request r satisfies

```text
|r − c| L / c ≤ 3
c (1 − 3/L) ≤ r ≤ c (1 + 3/L)
```

After checking type and donor, intersect this interval with the permitted range. Keep a constant entry at its training value. For a shared amount, intersect the remaining intervals across every changing entry in that vector. Their training log minima, medians and maxima agree. This check admits intermediate values without sampling a grid. The global relaxation removes the local training bounds but retains the 1.1 gather class. At the larger gather class's lower limit it is optimistic.

For each rooted cyclic correspondence, the solver takes the weakest agreement across the stitches of one vector before choosing among vectors. It then takes the weakest agreement across panel pairs. The resulting component scores enter a bottleneck assignment. The result exactly reproduces the discrete median and direction checks. It does not constrain panel geometry, vertex motion, cutting, editing or assembly.

## Research decision

The preregistered branch favors predicting the vector jointly with its amount. Neither a new amount-only predictor nor a larger set of per-stitch parameters addresses the main deficit on the novel subset. A stand-alone reader also cannot correct the 33 designs lacking an ordered candidate. A blind test must keep the same designs and plan budget, compare against the previous role and numerical readers on the same generated addresses, and include every missed structure in the overall denominator. Verify any gains independently on drawings before making manufacturing claims.

## Replay

After [ordered alignment](ordered-instructions-results.md) and the [archived training range fit](bundle-axis.md), use the [environment](typed-links-results.md#replay). For new analysis directories run the pilot and full pass in order.

```bash
twice scripts/audit_ordered_bundles.py "$star" "$paired" "$refs"
twice scripts/audit_ordered_amounts.py "$star" "$paired" "$refs" "${d[1]}"
```

For existing results use these checks instead.

```bash
nice -n19 "$py" -B scripts/audit_ordered_instructions.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/audit_ordered_bundles.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/audit_ordered_amounts.py "$star" "$paired" "$refs" "${d[1]}" --published
```

The [figure script](../scripts/plot_ordered_amounts.py) uses only the published aggregates.
