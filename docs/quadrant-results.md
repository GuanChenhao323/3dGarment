# More available sewing graphs than correct blind selections

Changing how one image reaches the planner exposed additional panel graphs. Blind recombination recovered few of those opportunities. Neither the [regional comparison](quadrant-plans.md) nor the [subsequent pooling test](quadrant-pool.md) met its adoption criteria. Retain the original Joint control. These studies compare structures before continuous drawing, garment-specific instructions or projection. All 500 development designs stay in every overall comparison. No reserved input was opened.

## Fixed-width visual evidence

The input is a single render. The [frozen tower](frozen-vision.md) supplied four 2,560-dimensional quadrant averages. Mixed projects the concatenation to 1,440 dimensions. Local and Principal both use a common 360-dimensional map separately for each quadrant. Local uses Gaussian weights. Principal takes the leading directions of the pooled, standardized training regions. They explained 96.92% of the variance of those training regions. Each input is standardized again over training images before classification.

We reused the original Mixed checkpoint and predictions, then fitted two new models with the same 1,217,066 parameters each, 10,000 training designs, 18 epoch orders, seed 1212, training menus and solver limits. Both pilots used 128 training designs over two epochs. We verified every Mixed result against its saved independent evaluation. Each subsequent full evaluation reproduced its 16 pilot ranks.

| Representation | Both counts | Panel multigraph | Cyclic order with flips | Exact signed contour | Graph on 111 unseen contours | Graph on 42 novel graphs |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 325 | 316 | 301 | 177 | 37 | 6 |
| Local | 337 | 325 | 307 | 184 | 35 | 5 |
| Principal | 318 | 313 | 302 | 194 | 26 | 4 |

Principal gained 41 graphs and lost 44 against Mixed. The difference was −0.6 percentage points with a paired design 95% interval [−4.2, +3.0] and a 325-group interval [−4.14, +3.03]. It gained 47 signed contours and lost 30, +3.4 points [0, +6.8] by design. Preserving most feature variance did not guarantee better graph recognition. The exact contour check compares structure including free edges, without checking coordinates.

The [original correspondence audit](neutral-correspondence-results.md) separated 175 designs with incorrect counts, nine with incorrect degrees, 135 with geometric assignment problems and 181 complete matches. Principal recovered a correct graph on 39 of the 175 and two of the nine. It lost 36 of the 135 and eight of the 181. Local alone recovered two graphs among 31 novel targets missed by [all nine earlier proposals](local-recombination-results.md). Principal recovered one other such graph.

[Scores](../reports/quadrant_scores.csv) · [Paired changes](../reports/quadrant_pairs.csv) · [Adoption test](../reports/quadrant_gate.csv)

## Distinguishing unavailable choices from selection errors

After scoring we kept the top two local options per panel and panel pair, including absence, plus the option actually selected. For each failed graph an integer feasibility check used the target graph and allowed arbitrary panel relabeling. Every positive result replayed through the action parser and graph comparison. All checks resolved. In the union row the first column counts designs with at least one successful complete proposal. The other columns allow mixing choices across models.

| Source | Graph present in whole output | Additional graphs possible | Total attainable | Excluded by menu | Attainable on 42 novel graphs |
|---|---:|---:|---:|---:|---:|
| Mixed | 316 | 57 | 373 | 127 | 9 |
| Local | 325 | 48 | 373 | 127 | 11 |
| Principal | 313 | 38 | 351 | 149 | 6 |
| Union | 378 | 59 | 437 | 63 | 21 |

The [diagnostic](../reports/quadrant_cover.csv) uses reference answers. Of the 59 extra opportunities, 54 occurred among the 175 designs whose original counts were wrong, and five among the nine with wrong degrees. Half of the 42 novel graphs remained impossible within the combined menu. Even a perfect ranking of the three whole proposals could only reach nine of those 42.

## Can blind scores recover the 59?

The [second protocol](quadrant-pool.md) was registered after the diagnostic. The decoder reads only the three sets of predicted logits and selections and the training vocabulary. Within each structural decision we normalize the full distribution before restricting the menu. Mixture uses the arithmetic mean of probabilities and Product their geometric mean. For each, we compare choosing one complete original plan with a new constrained assignment at exactly the same costs.

| Decision | Graph / 500 | Oriented / 500 | Exact / 500 | Graph / 42 novel | Graph / 59 extra | Graph gain / loss vs whole |
|---|---:|---:|---:|---:|---:|---:|
| Mixture whole | 326 | 312 | 195 | 5 | 0 | — |
| Mixture recombined | 325 | 315 | 193 | 6 | 3 | 4 / 5 |
| Product whole | 328 | 314 | 196 | 5 | 0 | — |
| Product recombined | 331 | 323 | 201 | 6 | 5 | 8 / 5 |

Mixture produced 81 assignments distinct from all three input plans. Its primary graph difference was −0.2 points [−1.4, +1.0] by design and [−1.40, +1.00] by contour group. On the 378 with a correct original plan it fell from 326 to 322. Product produced 93 distinct assignments, gaining 0.6 points [−0.8, +2.0] overall. Both missed all 31 previously uncovered novel graphs even though three were present in these models' complete proposals. All methods returned 500 valid structures.

[Blind results](../reports/pool_scores.csv) · [Paired intervals](../reports/pool_pairs.csv) · [Decision](../reports/pool_gate.csv)

A single seed, repeated development use and a shared training vocabulary limit inference. These outcomes do not establish an effect of predicting drafting relations. Further changes to these aggregation weights on this split would obscure that question. The [earlier allocation test](cone-allocation-results.md) also showed the cost of committing to incorrect ease predictions. The next question is whether the [bundle-conditioned Typed reader](typed-transfer-results.md) can guide the same early construction without those losses. Compare with the exact same reader applied late and with common geometric controls.

## Replay

Use the [original private environment](typed-links-results.md#replay) with the frozen tower, Joint, repeated coverage, second-choice and ordered-radius archives in place. Run the generation commands on fresh output paths. All scores, weights, witnesses and individual identifiers remain on the research server. Published checks recompute the aggregates from hashed per-design archives.

```bash
twice scripts/train_quadrant_plans.py "${d[@]}" "$paired" "$v/features" "$star"
twice scripts/decode_quadrant_plans.py "${d[@]}" "$v/features" "$star"
twice scripts/grade_quadrant_plans.py "$star" "$paired" "$refs"
twice scripts/cover_quadrant_plans.py "$star" "$paired" "$refs"
twice scripts/pool_quadrant_plans.py "$star"
twice scripts/grade_quadrant_pool.py "$star" "$paired" "$refs"
for file in grade_quadrant_plans cover_quadrant_plans grade_quadrant_pool
do
  nice -n19 "$py" -B "scripts/$file.py" "$star" "$paired" "$refs" --published
done
```

For a public consistency check use `python -B -m pytest -q -p no:cacheprovider tests/test_published_quadrants.py`.
