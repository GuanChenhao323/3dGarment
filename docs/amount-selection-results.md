# Predicting numerical seam requests on generated drawings

The image model recovered 25 additional requests in aggregate, but lost three complete programs and three joint successes relative to Median. **Keep the original baseline.** The [registered decision](amount-selection.md) rejected replacement. Frequency had the highest observed joint count. Its paired interval also includes zero. All comparisons use the same 500 development images. The reserved test remains sealed.

## What changed

We retained the generated [Joint Free drawings and partners](typed-transfer-results.md), the first Typed model's operation types and directions, and its original median as one of up to 15 candidates. Training uses 10,000 processed examples. Among 77,669 numerical targets, 66,702 had multiple choices. Image and its within-address permutation control each had 1,244,096 trainable parameters and 16,424 candidate scores across 2,004 variable addresses. They shared initialization, empirical priors and 18 epoch orders. Frequency maximized individual training hits, accounting for the receiver length and the 3 mm tolerance.

On the generated drawings, 572 ease limits and 2,376 gather ratios could change. We executed 1,039 new drawing and program combinations with the same 10 mm L1 displacement bound, reusing identical solutions only on the same drawing. Predictions were sealed before independent grading. All 500 reached the solver in every arm. The initial correspondence matched 10,138 of 14,266 reference seams and covered all seams on 181 designs. Errors in the remaining drawings stay in the denominator.

| Amount policy | Matched requests correct | Entire program | T2 | Strict | Verified | Own rules met | Joint | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Median | 8,594 | 94 | 112 | 85 | 80 | 147 | 76 | 72 | .742927 | .767457 |
| Frequency | 8,634 | 97 | 112 | 85 | 82 | 146 | 78 | 72 | .742399 | .767815 |
| Image | 8,619 | 91 | 111 | 84 | 80 | 143 | 73 | 73 | .742535 | .771826 |
| Shuffle | 8,602 | 89 | 110 | 83 | 80 | 132 | 73 | 72 | .741935 | .768230 |

Joint requires independent geometric verification including stable rematching and cutting, a complete set of correct requests and satisfaction of the emitted instructions. Image versus Median gained one joint success and lost four. The difference was −0.6 percentage points with a paired design bootstrap 95% interval of [−1.6, +0.2] and a 325-group signed-contour interval of [−1.68, +0.37]. Frequency gained five and lost three, +0.4 points [−0.6, +1.6] by design. It reduced mean IoU. All four policies scored zero joint successes on the 111 unseen signed contours. Only six of those drawings had complete initial matches.

[Scores and failures](../reports/number_scores.csv) · [Paired intervals](../reports/number_pairs.csv) · [Adoption checks](../reports/number_gate.csv) · [Transfers](../reports/number_transfers.csv)

## Where gains stopped

Image gained 96 matched requests and lost 71. Only 26 of the gains and 14 of the losses were on drawings where all requests were expressible with the selected types. Within that set Image gained two complete programs and lost five. One gain and four losses carried through to joint execution. Frequency recovered five joint successes among the [18 formerly excluded privileged successes](program-capacity-results.md), Image one. The remaining changes across the full set offset part or all of those gains.

Using reference answers after the fact, picking among all four first choices could cover 101 complete programs even with independent selection at every seam. Thirteen of the 114 [attainable programs](amount-resolution-results.md) still need other values. Allowing the reference to select from the first three ranked values per address covered 101 for Frequency, 97 for Image and 96 for Shuffle. These are upper bounds before solving.

[Field changes](../reports/number_fields.csv) · [Independent program checks](../reports/number_programs.csv) · [Reference-assisted ranks](../reports/number_ranks.csv)

### Where the numerical changes occurred

We joined every drawing to the earlier [correspondence diagnosis](neutral-correspondence-results.md) by hash after grading. Of 319 incomplete matches, 91 had different panel counts, 84 a different stitch count after matching panel counts, and nine a different panel degree profile. Of the other 135, completing the assignment would raise panel cost for 106 or edge cost for 28. One had a tie. The counts partition the first obstruction. They do not identify causes of model errors.

| Initial condition | Designs | Image changes vs Median | Requests gained | Requests lost | Net change in repaired geometric violations | Joint change |
|---|---:|---:|---:|---:|---:|---:|
| Incomplete matches | 319 | 2,206 | 65 | 46 | −49 | 0 |
| Complete, program unavailable | 67 | 239 | 5 | 11 | +10 | 0 |
| Complete, program attainable | 114 | 105 | 26 | 14 | +8 | −3 |

In particular, 19 of the net 25 additional numerical hits occurred on designs ineligible for joint success under the original matching. Even on the 114 attainable designs, additional hits and repairs coincided with fewer complete successes. [Stratified counts](../reports/number_obstructions.csv) use the original assignment without a new solver or reclassification. Reproduce after the ordered-radius audit with `scripts/number_obstructions.py "$star" --published`.

## Simultaneous training hits

We next [registered a common-support comparison](coincident-amounts.md). A group of numerical addresses shares training examples. Each example accepts a set of values per address. Intersecting their hit masks counts designs satisfied simultaneously. An exact search maximizes this count, breaking ties by marginal coverage and median proximity. We compared it with separate optima on the identical training subsets and unrestricted Frequency. All choices were sealed before scoring.

There were 541 singleton and 511 multi-address group occurrences. Simultaneous optimization strictly increased training coverage in 333 groups across 234 generated designs. On development drawings it changed 1,427 selections across 279 designs versus Frequency, adding 32 correct requests and losing 41. All three methods recovered exactly the same 97 programs, including five among the 18 previously excluded designs. The [screen](../reports/number_screen.csv) therefore stopped before additional projections. [Counts](../reports/number_coincident.csv)

## Sensitivity to invalid outlines

The mean centroid-aligned Chamfer distance increased from 16.884 to 22.987 mm for Image, while medians were 14.534 and 14.563 mm. [Replay of the extreme cases](../reports/number_tail.csv) found one Image distance above a metre. One panel was already self-intersecting. Its absolute signed area fell from 673 to 263 parts per million of its bounding box area. The largest absolute centroid coordinate rose from 19.53 to 49.62 m with only 2.5 mm peak vertex displacement. A 55.29 m aligned panel error dominated the mean over 18 pairs. We retain this failed drawing and its original score. The metric is sensitive to signed-area cancellation on invalid outlines.

## Replay

Use the [private environment and twice function](typed-links-results.md#replay) after [amount resolution](amount-resolution-results.md#replay). On fresh output paths run the following commands in order. Study hashes identify the archived inputs. The last four checks and the diagnostic tail replay can operate on completed archives.

```bash
twice scripts/train_amount_selector.py "${d[@]}" "$paired" "$star"
twice scripts/apply_amount_selector.py "${d[@]}" "$star"
twice scripts/grade_amount_selector.py "$star" "$paired" "$refs"
twice scripts/audit_amount_selector.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/summarize_amount_selector.py "$star"
twice scripts/rank_amount_selector.py "$star"
twice scripts/coincident_amounts.py "$f/data" "$paired" "$star"
twice scripts/grade_coincident_amounts.py "$star"
nice -n19 "$py" -B scripts/check_number_tail.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/audit_amount_selector.py "$star" "$paired" "$refs" --published
for file in summarize_amount_selector rank_amount_selector grade_coincident_amounts
do
  nice -n19 "$py" -B "scripts/$file.py" "$star" --published
done
```

The public [cross-table tests](../tests/test_published_numbers.py) need only Python and pytest. The training and geometric checks require the server archives. The next priority is the 319 drawings without complete initial correspondence. Numerical interventions alone cannot recover them under frozen matching.
