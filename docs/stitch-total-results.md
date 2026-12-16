# Does one stitch total recover a sewing pattern?

We kept the Joint image scores fixed and [changed one equality in the decoder](stitch-total.md). The frozen validation set has 500 designs. Exact here means an isomorphism of the cyclic panel boundaries and oriented stitch graph including free edges. It does not test coordinates or instruction accuracy. All four methods returned 500 valid plans.

| Source of the plan | Correct stitch total | Panel graph | Oriented order | Exact | Exact on 111 unseen contours | Exact on 62 new orders |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 327 | 316 | 301 | 177 | 6 | 4 |
| Degree | 338 | 328 | 319 | 186 | 6 | 4 |
| Joint constrained by Degree total | 338 | 325 | 313 | 186 | 9 | 4 |
| Joint constrained by reference total | 500 | 416 | 385 | 228 | 9 | 4 |

**Decision.** Forecast changed 81 designs. Against Joint it gained 14 and lost five exact matches (+1.8 points, design bootstrap 95% interval +0.2 to +3.4, two-sided exact paired p = .064). Against Degree it gained nine and lost nine (−1.6 to +1.6 points). The tie fails the prespecified requirement to exceed both. We did not advance it to drawing or claim an improvement over Degree. The additional model also increases inference cost.

**What the reference intervention means.** On the 173 incorrect counts it recovered 100 panel graphs, 84 oriented orders and 51 exact boundaries. On the 327 already correct totals it preserved the original plans by construction. The aggregate change therefore estimates the number recoverable under this particular optimization with privileged information. Of 62 new orders, 47 had incorrect totals. Fixing them regained 14 panel graphs and six oriented orders, yet no additional exact boundaries. On 34 previously unseen panel graphs from the earlier 388 images, the gains were nine, five and zero. These groups overlap. The outcome failed the second condition for pursuing a learned total alone.

[Structural scores](../reports/stitch_total_scores.csv) · [Paired changes](../reports/stitch_total_pairs.csv)

## Which errors require different panel boundaries?

For each Reference plan we ignored panel names, allowed cyclic shifts without reversing direction, and compared multisets. The tests successively require the same panel count, sewn endpoint counts per panel, joint pairs of sewn endpoint count and total edge count, and binary words of occupied positions. A self-seam occupies two positions. A failure is invariant under rewiring at fixed occupied positions. Passing all tests allows arbitrary rewiring in principle. It does not guarantee the learned vocabulary contains the required partners.

| Subset with corrected stitch totals | Designs | Same panel count | Same degrees | Same degrees and sizes | Same occupied words | Actual exact |
|---|---:|---:|---:|---:|---:|---:|
| All | 173 | 144 | 102 | 65 | 64 | 51 |
| Unseen contours | 68 | 47 | 25 | 11 | 10 | 3 |
| New orders | 47 | 33 | 15 | 7 | 7 | 0 |
| New panel graphs | 27 | 19 | 9 | 3 | 3 | 0 |

Of 47 corrected new orders, 14 still had the wrong panel count, 18 more had incompatible degrees and eight more failed the combined degree and size test. Changing partners alone can reach at most seven. Across all 173 corrections only one design first failed at occupied positions. The actual counts in the last column describe the constrained decoder before any hypothetical rewiring. [All strata and unchanged plans](../reports/stitch_total_masks.csv).

## Are identical subdivisions necessary for verification?

We then returned to the **original, image-only Joint plans with Free drawings**. We joined their independent scores to the same hierarchy of first mismatches. No reference-constrained drawings enter this analysis.

| First mismatch | Designs | Complete | Verified | All instructions | Joint success |
|---|---:|---:|---:|---:|---:|
| Number of panels | 91 | 0 | 0 | 0 | 0 |
| Degrees | 93 | 0 | 0 | 0 | 0 |
| Degrees paired with sizes | 131 | 61 | 36 | 13 | 12 |
| Occupied words | 0 | 0 | 0 | 0 | 0 |
| Signed pairing after matching words | 8 | 5 | 3 | 2 | 2 |
| No mismatch | 177 | 118 | 76 | 46 | 46 |

In the third row all 131 designs matched the panel multigraph and 124 matched oriented sewing order. Thirty-six passed verification despite their structural difference. Conversely 101 of the 177 exact graphs failed verification. This [descriptive comparison](../reports/boundary_outcomes.csv) rules out treating exact subdivision recovery as either necessary or sufficient for independent verification. It does not show the effect of changing a particular subdivision. A useful next test should preserve the existing panel graph and vary the free boundary intervals, then measure actual verification, instruction recovery and fidelity.

[PatternGSL](https://arxiv.org/html/2606.24564v1) explicitly represents panel edges and stitch topology and checks decoded patterns. [SewFusion](https://arxiv.org/html/2609.23548v1) exposes the continuous generator to predicted topology in training. These studies motivate distinguishing discrete choices from the robustness of the drawing model. Our count intervention isolates a single discrete input. Neither study provides a numerical control for this experiment.

## Reproduction

Use the frozen CPU environment in [reproduction](../paper/reproduction.md). Set `archive` to the projected bundle archive with fit digest starting 17661f7e, `root` to its conditional study, `paired` to the private paired data directory and `refs` to the frozen v2 length validation file. Use the same four feature and backbone paths as the conditional study. Each run checks the existing manifests. To regenerate in a clean environment, produce the original conditional and degree plans and grades first. The final outcome join also requires the bounded drawing archive.

```bash
run=(nice -n19 "$py" -B)
plan=(scripts/constrain_stitch_total.py "$features" "$data" "$serial" "$plain" "$archive" "$root")
for phase in first all
do
  flags=()
  if [ "$phase" = first ]; then flags=(--first); fi
  "${run[@]}" "${plan[@]}" "${flags[@]}"
  "${run[@]}" "${plan[@]}" "${flags[@]}" --paired "$paired" --refs "$refs"
done
"${run[@]}" scripts/check_stitch_total.py "$root"
for audit in audit_total_masks audit_boundary_outcomes
do
  "${run[@]}" "scripts/$audit.py" "$root" "$paired" "$refs" --first
  "${run[@]}" "scripts/$audit.py" "$root" "$paired" "$refs" --published
done
```
