# More attainable sewing orders than correct whole proposals

The [blind exchange comparison](plan-exchange-results.md) tests how many of the available orders survive selection without the reference.

[Registered comparison](option-ratio.md) · [Generator](../scripts/propose_option_ratio.py) · [Evaluation](../scripts/grade_option_ratio.py) · [Coverage](../reports/optratio_counts.csv) · [Paired changes](../reports/optratio_pairs.csv) · [Decision](../reports/optratio_gate.csv)

## Identical first choice and a fixed list budget

A coordinated change may affect several panels and links. A sum of local penalties charges every change, even when the address constraints require them to occur together. We kept the same original image model and the first feasible plan on 500 development images. We then asked how to spend three further proposals. Every candidate had to satisfy the address equations and differ from all earlier plans in panel presence or link multiplicity.

* **Sum** reuses the three next lowest-cost proposals from the original decoder.
* **Base** divides excess cost over the first plan by the number of group choices changed from that plan.
* **New** divides the same excess cost by the number of choices absent from all preceding plans. This includes an absent panel or absent link when every earlier proposal kept it. Recombining only earlier choices earns no credit and is disallowed in this search.

Base and New use an identical second proposal. [Fractional optimization](option-ratio.md) repeats a linear integer solve, updating the trade-off to the ratio of the current solution. We checked the last residual, recompiled every plan and checked the original scores. The 500 lists were sealed before grading. During the scoring pilot we found that an old record includes three instruction scores in addition to the seven structural scores. Replaying the earlier grader verified all 2,000 archived development proposals. We verified the full field set and compared every structural score against its original value. The current comparison ends before instruction selection.

A whole hit means at least one complete proposal has the required cyclic sewing order and flips. A pooled hit allows the evaluator to combine local options from any proposal on the same image subject to feasibility, with the [original correspondence search](option-distance-results.md). Different endpoints may be attained by different candidates. We count all images, including short lists. Both scores require the reference to pick a solution. Neither is an autonomous garment pass rate.

![Alternative choices and signed-order coverage](../paper/option_ratio.svg)

## Choice coverage and whole structures

| Set | Rule | Both counts | Panel graph | Ordered | Exact contour | Pooled order | New choices |
|---|---|---:|---:|---:|---:|---:|---:|
| All 500 | Sum | 393 | 375 | 350 | 209 | 363 | 4,842 |
| | Base | 419 | 400 | 370 | 222 | 380 | 9,159 |
| | New | 402 | 381 | 356 | 211 | 404 | 13,907 |
| 111 unseen contours | Sum | 63 | 54 | 39 | 10 | 41 | 1,417 |
| | Base | 70 | 59 | 42 | 11 | 46 | 2,468 |
| | New | 65 | 57 | 42 | 10 | 53 | 3,529 |
| 42 new graphs | Sum | 19 | 14 | 8 | 5 | 10 | 626 |
| | Base | 22 | 16 | 10 | 5 | 12 | 976 |
| | New | 18 | 13 | 9 | 4 | 14 | 1,355 |

All three methods returned four distinct profiles on every image. There were no exhausted lists or solver limits. Base recorded 6,379 fractional-search subproblems and New recorded 6,705. Their first search is shared, so these are separate accounting totals. Sum reused frozen predictions. Output counts are matched, computation is not. New choices count additional group options per image summed over that set. Exact contour checks discrete structure including free edges, without checking coordinates.

Against Sum, New gained 17 and lost 11 whole orders across 500 images (+1.2 percentage points, 95% interval from resampling contour groups −0.88 to +3.25). For pooled orders the gain was 43 with two losses (+8.2 points, +5.65 to +11.06). The latter difference estimates what a reference-assisted search can attain. On new graphs the whole-order gains and losses were three and two, and the pooled gains and losses were six and two. The corresponding intervals of −7.14 to +11.90 and −2.38 to +21.43 points include zero. All intervals are descriptive on reused development inputs.

New missed the registered minimum whole-order gain of three on new graphs and lost to Base there. We do not advance New to instruction selection. Four additional pooled orders on new graphs triggered the following diagnostic.

## Which proposals have to be combined?

[Protocol](ratio-assembly.md) · [Audit](../scripts/audit_ratio_assembly.py) · [Component and subset counts](../reports/ratiojoin_counts.csv) · [Decision](../reports/ratiojoin_gate.csv)

For each pool with a correct order available only through mixing, we evaluated all six pairs, four triples and the full set using the original integer program. Each positive witness was compiled and checked independently. With two parents, if the assignment changes which group supplies an edge, both decisions in that address equation must change together. We checked this condition on every two-parent witness and enumerated all single connected switches in both directions. A switch can affect several panels and stitches. Other global feasibility limits still apply.

| New, pooled but missing from all four | Gaps | Two suffice | Need three | Two suffice including the first | One switch from any plan | One switch from the first |
|---|---:|---:|---:|---:|---:|---:|
| All | 48 | 43 | 5 | 9 | 42 | 7 |
| Unseen contours | 11 | 9 | 2 | 5 | 8 | 5 |
| New graphs | 5 | 4 | 1 | 1 | 3 | 1 |

Of the 48 gaps, no proposal had both counts right in 28. Eight more had the counts but missed incidence. Twelve had correct incidence yet missed the signed order. The corresponding split on five new graphs was three, one and one. Across 500 designs, 26 of the 48 gaps were also absent from Sum's pooled options. The subsets overlap.

On the five new graphs, one can be recovered with one switch from the first plan. Two need a different starting plan for a single switch. The fourth two-parent case needs multiple switches and the remaining case needs three parents. No four-parent combination is necessary. Neither the first-plan intervention nor the three-parent intervention reached its threshold. A two-parent decoder forced to use the first plan loses access to **34 of the 43** two-parent opportunities across all designs. This is a limitation on which plans can be combined, independent of their subsequent scores. These figures do not tell the decoder which combination to choose.

## Reproduction

Use the research host paths and single-thread settings from [the original list experiment](length-before-links-results.md). Keep the [distance](option-distance-results.md) and [instruction](seam-probability-results.md) archives. To generate new lists with the identical fit, run the pilot, the resumable prediction driver and both grading stages. The driver reuses the pilot once its inputs and record hashes agree. Use the commands with `--published` plus the plot command and the tests to verify existing archives and redraw the figure.

```bash
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_option_ratio.py tests/test_option_distance.py tests/test_ratio_assembly.py
"${cpu[@]}" scripts/propose_option_ratio.py "${d[@]}" "$star" --first
"${cpu[@]}" scripts/resume_option_ratio.py "${d[@]}" "$star"
"${cpu[@]}" scripts/grade_option_ratio.py "$star" "$paired" "$refs" --first
"${cpu[@]}" scripts/grade_option_ratio.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/grade_option_ratio.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/audit_ratio_assembly.py "$star" "$paired" "$refs" --first
"${cpu[@]}" scripts/audit_ratio_assembly.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/audit_ratio_assembly.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/plot_option_ratio.py
```
