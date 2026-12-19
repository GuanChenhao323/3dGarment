# Which reference seams survived generation and solving?

[Protocol](shared-targets.md) · [Evaluation code](../scripts/shared_targets.py) · [Original paired study](paired8-results.md) · [Target sets](../reports/shared_inventory.csv) · [Local outcomes](../reports/shared_seams.csv) · [Paired contrasts](../reports/shared_contrasts.csv)

In the 500-image development study, Program with emitted operations and Geometry with a training lookup each verified 76 designs. That tie tells us little about the sewing requests they recovered elsewhere. We paired both generators by **reference seam on the same design**, including targets neither generator found.

![Reference matches and contributions to the difference in local passes](../paper/shared_targets.svg)

Only 588 of 2,592 gathers were initially matched by both models (22.7%). For equality the fraction was 5,554 of 10,585 (52.5%). Among 2,463 gathers whose ratio differs from 1.1, neither matched 1,507. Missing a target can reflect a rejected drawing, missing panels, a different boundary partition, the choice of stitch partner or a failure of geometric assignment. The [capacity study](paired-stitch-reach-results.md) separates some of these cases.

## What counts as a local success?

For each initially matched request the independent evaluator transfers the original operation to the generated edges, preserving the specified donor. We check its directed residual after projection at 3 mm tolerance. We then require the same generated stitch to map to the same two reference edges in the same order after independent rematching. This is the stable length column. A local pass also requires the proposed type and donor, the numerical [instruction test](rule-recovery.md) on the reference receiver, and compliance with that proposed instruction on the resulting drawing. Missing matches score zero. This test does not evaluate flips, extra stitches, cutting feasibility or the rest of the design.

| Drawing and operation source | Initial matches | Raw length | Projected length | Stable length | Local pass |
|---|---:|---:|---:|---:|---:|
| Geometry Equal (H) | 7,823 | 6,419 | 6,687 | 6,215 | 5,733 |
| Geometry Procedure (G) | 7,823 | 6,419 | 6,641 | 6,245 | 6,071 |
| Program Equal (Q) | 7,632 | 6,333 | 6,544 | 6,061 | 5,645 |
| Program Procedure (P) | 7,632 | 6,333 | 6,575 | 6,134 | 5,950 |
| Program Emitted (E) | 7,632 | 6,333 | 6,525 | 6,048 | 5,840 |

The denominator is 14,266 in each row. E corrected 328 previously excessive directed residuals and introduced 136. The [older checker](paired-policy-disagreement.md) counted 332 repairs and 140 new failures using its pass-or-warning criterion. Those counts measure different transitions. Among E's 6,525 length passes, 477 lost their ordered assignment. The local test rejects those assignments even if the post-solve matcher finds another plausible seam.

## Why restricting to complete designs changes the sign

On the 6,520 common targets E gained 264 local passes and lost 388 against G. The difference was −1.90 percentage points (95% design bootstrap interval −3.33 to −0.49). E recovered 667 further passes on targets exclusive to Program while G recovered 774 on targets exclusive to Geometry. All 14,266 targets together gave −1.62 points (−3.42 to 0.17). The first interval conditions on shared matches. The latter includes variation in coverage between designs.

Restricting to the 113 designs fully matched by **both generators** leaves 1,666 requests. E gained 57 and lost 23 stable length passes against G, but under the full local criterion the counts were 37 gains and 33 losses (+0.24 points, −1.37 to 1.77). The subset conceals a net deficit of 128 local passes on the remaining common targets. Completeness uses the reference and cannot choose a generator at inference.

On identical Program drawings E gained 195 local passes over equality and lost 110 to Procedure. The latter difference divides into −41 equality, −80 ease and +11 gathering. A gather gain and a decline in total recovery can coexist. This prompted the [same-donor value exchange](agreed-gather-values.md). All intervals use 10,000 whole-design resamples and are descriptive after exploratory comparisons.

## Can we keep the gather gain while protecting ease?

[Exchange protocol](agreed-gather-values.md) · [Blind projection](../scripts/project_agreed_values.py) · [Independent grading](../scripts/grade_agreed_values.py)

Where only P passed on an ease target, E's losing instruction was wrong in all 92 instances. Of 12 E-only ease passes, P's instruction was wrong in eight. Among all 520 initially matched targets where both readers requested gathering on the same donor, E alone passed 11 and P alone passed two. Agreement identifies what the models predicted and does not guarantee the target is actually a gather. [Transition reasons](../reports/agreed_reasons.csv).

We took P's instructions and replaced the multiplier only when E requested gathering on the same donor. This exchange (X) uses both readers on the same Program drawing and supplies a command for every stitch. No grading data entered these decisions. On 230 designs, 1,336 multipliers changed. The solver reused identical projections and computed 161 new ones. Only 410 changes had initial reference matches, including 299 nonmodal gathers, 60 equalities and 51 ease seams.

| On 500 images | P | E | X |
|---|---:|---:|---:|
| Correct local passes / 14,266 | 5,950 | 5,840 | 5,953 |
| Correct local nonmodal gathers / 2,463 | 8 | 20 | 18 |
| T2 | 104 | 108 | 105 |
| Verified designs | 73 | 76 | 73 |
| Joint designs | 58 | 64 | 59 |
| Cut failures | 30 | 38 | 29 |
| Checker repairs / new failures | 296 / 59 | 332 / 140 | 296 / 55 |
| Mean panel IoU | .6719 | .6712 | .6722 |
| Mean stitch F1 | .6097 | .6105 | .6109 |

All three include 32 rejections and 11 additional no-match designs. No solve failed. X met the specified screen against P, but the net gain of three local passes came from 124 gains and 121 losses. More designs lost than gained (38 versus 31). The difference was +0.021 percentage points (95% design bootstrap interval −0.355 to 0.391). On nonmodal gathers six designs gained and two lost, a total of 12 new passes and two losses (+0.406 points, 0.000 to 0.912). The screen provides no basis to claim a general improvement. [Design totals](../reports/agreed_outcomes.csv) · [Local counts](../reports/agreed_local.csv) · [Paired changes](../reports/agreed_pairs.csv) · [Resampling](../reports/agreed_uncertainty.csv).

## What changed on those requests?

The [attribution check](agreed-transitions.md) found that **instruction accuracy decreased** on the nonmodal gathers. X gained 14 correct requests and lost 19, falling from 37 to 32. Among the 12 additional local passes, seven corrected a wrong instruction. Three already had a correct instruction but missed the fixed directed length. Two had an unchanged request and switched through rematching. Both losses involved a newly incorrect instruction. Thus a net increase in local passes did not imply more accurate overall estimation of gather amounts.

On equality targets the aggregate loss of seven hides 112 gains and 119 losses. Every one had an unchanged command. Among these transitions 18 gains and 13 losses involved a failing directed length on the original map. The other 94 gains and 106 losses involved a different assignment despite a satisfactory directed length on the original map. [Paired attribution](../reports/agreed_transitions.csv).

## Are the switches local changes in the seam itself?

In the [assignment sensitivity check](agreed-rematching.md) the 200 switches occurred on 56 designs. **199 involved a changed panel assignment.** Only one involved an edge rematch with both panel partners preserved. On 12 switches the coordinates of all incident panels were unchanged between the two projections within 1e−8 mm. Changing other panels can alter the global assignment. In 130 of 200 cases the losing drawing still matched that unordered target pair at some stitch. This does not establish that the replacement stitch satisfied the target.

We constrained the losing drawing's assignment to preserve the incident panel matches and minimized the same total centered Chamfer cost again. Among the 199 panel switches, 41 alternative assignments tied the optimum within 1e−8 mm. The additional cost was at most 0.1 mm in 141 cases and at most 1 mm in 186. Its median was 0.01414 mm. These are changes in the sum of panel assignment costs, never a bound on the distance between sewing curves. They do not establish that the alternatives are equivalent. [Costs and retention](../reports/agreed_rematching.csv).

**Decision.** Retain the original independent evaluator and the registered 2,000-input study unchanged. The exchange passed the exploratory screen, yet its apparent benefit is small and unstable and its numerical instruction accuracy fell. Before adapting the solver to this signal, test whether competing geometric assignments preserve the type, donor and local sewing neighborhood. Assignment ties alone cannot justify giving credit. These results do not warrant substituting the exchange for the original model.

## Reproduction

Use the [sealed 8B validation and lookup inputs](paired8-transfer-results.md#reproduction) and the [same shell variables](discordant-assembly-results.md#reproduction). Set `CUDA_VISIBLE_DEVICES=""` and use a single CPU thread. The first command creates the per-design crosswalk on the server. The second uses only the archived Program drawings and training lookup at decision time. It checks provenance using validation file hashes. The grading command requires the sealed value exchange and only then reads reference declarations for grading.

```bash
twice() {
    nice -n19 "$py" -B "$@" --first
    nice -n19 "$py" -B "$@"
}
twice scripts/shared_targets.py "$val" "$addr" "$refs" "$star"
twice scripts/project_agreed_values.py "$val" "$addr/inputs/generated" "$star"
twice scripts/grade_agreed_values.py "$val" "$addr" "$refs" "$star"
nice -n19 "$py" -B scripts/agreed_uncertainty.py "$star"
nice -n19 "$py" -B scripts/agreed_transitions.py "$star"
twice scripts/agreed_rematching.py "$val" "$addr" "$refs" "$star"
```

On an existing study, run all the commands except `project_agreed_values.py` once each with `--published` to recompute tables from the sealed per-design traces. Skip the projection command. Use `python -B scripts/plot_shared_targets.py` to redraw the figure. The [daily log](../reports/daily/2026-12-20.md) records the receipts. All raw records stay on the server.
