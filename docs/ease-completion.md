# Recovering the allowance on an ease seam

An ease instruction allows the donor edge to be longer by up to a declared fraction of the receiving edge. If both edges happen to be equal today, their geometry can pass even when the system has lost that permission. In the [instruction audit](rule-recovery.md), this accounted for all 57 discrepancies between geometric verification and full instruction recovery for Separate.

## Intervention

We keep the generated image-conditioned boundary and stitch sequence, initial closed drawing, and all predicted gathers of each reader. We [learn a lookup](../scripts/add_ease_instructions.py) for each remaining stitch from 10,000 training patterns. Each training opening votes for equality or ease on one of the two sides. We skip training gathers. We normalize the side to opening order, take a majority vote with ties resolved in the order equality, first side, second side, and use the median log of one plus the cap for the winning side. We convert this quantity back to a fractional bound. Storing the opposite endpoint first in the output flips the encoded donor index.

The first key combines the complete anonymous action sequence and the opening position. If there are no eligible training observations, we use the [local cyclic masks and adjacent joins](action-lookup.md). Missing local keys give equality. At inference the lookup sees the generated action sequence. It has no access to the reference layout, lengths, image identity or source component code.

We compare four policies per reader in the [same grading pass](../scripts/grade_added_ease.py).

* Original retains the earlier drawing, solution and declarations.
* Attach replaces some equality declarations by directed ease and keeps the earlier solution. Only the instruction scores can change.
* Execute takes the same updated declarations and reruns the shared-length solver from the original closed drawing with the same 10 mm vertex L1 budget. It does not get a second displacement allowance.
* Fixed cap holds the Attach solution and ease sides fixed and assigns a 5% upper bound. This only tests the information in the cap.

This intervention takes place after closure. The earlier closure may already have shortened a donor. A bound allows equality, so execution need not reconstruct fullness that was lost upstream. All 500 validation images, including the 15 rejected generations, stay in the denominator. Joint success means a nonempty complete match with all instructions correct at the 3 mm threshold, together with the original geometry, cut, stability and T2 checks. The stricter joint exact count additionally requires the correct contour graph.

## Does the source of training labels matter?

The [controlled comparison](../scripts/compare_ease_labels.py) fixes the solved drawing and gather decisions of each reader. Both lookups see identical training action sequences. They receive either procedural declarations or [labels estimated from training geometry](../scripts/prepare_anonymous.py). The latter uses equality for a length difference of at most 1 mm. For larger differences it treats a long-to-short ratio below 1.10 as ease, using the measured excess fraction as the cap. At or above 1.10 the label is gather. Thus the source also changes which training seams are excluded as gathers. The readout stage never sees validation declarations. All program-source predictions are checked against the separately archived Attach outputs.

A false ease call is a predicted ease on a stitch without a matched reference ease, including unmatched predictions. Side errors are counted separately among type matches. Plain errors count matched equality requests given a different type. These definitions have different denominators.

| Frozen reader | Joint, measured training | Joint, program training | Gains | Losses | Program minus measured, percentage points and 95% interval |
|---|---:|---:|---:|---:|---:|
| Separate | 60 | 86 | 28 | 2 | 5.2 [3.2, 7.4] |
| Backoff | 62 | 86 | 27 | 3 | 4.8 [2.8, 7.0] |
| Coupled | 60 | 85 | 27 | 2 | 5.0 [3.0, 7.2] |
| Measured | 59 | 81 | 23 | 1 | 4.4 [2.6, 6.4] |

For Separate, 642 of 1,089 true ease seams have a matching address. Measured training predicts 1,320 ease seams. It gets 413 types, 353 donors and 311 caps within tolerance. Program training predicts 745 and gets 447 types, 377 donors and 331 caps within tolerance. False ease calls fall from 907 to 298. Of the 498 additional correct instructions across all types, 478 come from preventing plain-seam errors and 20 from recovering more ease requests. These extra instructions have no effect on the frozen geometry.

On 111 targets with training-unseen contour graphs, program training gives three joint successes versus zero under measured training. Only one also recovers the target graph. Ease hits within tolerance fall from 35 to 33. The effect on all images does not establish generalization of allowance prediction to novel structures.

The [source counts](../reports/ease_labels.csv) and [paired changes](../reports/ease_labels_pairs.csv) use a design-level bootstrap with 10,000 resamples and seed 1212. These exploratory comparisons condition on the trained models. The four readers share inputs and are not independent replications.

## Could a more conservative geometric threshold close the gap?

We examined the high number of false ease calls after seeing the source comparison. On Separate, we then [swept an extra minimum ratio](../scripts/sweep_ease_minimum.py) over the original geometry-derived training labels. An existing ease label becomes plain if the inferred excess is below the selected minimum, from 0% through 10% at one-point increments. The last setting returns every candidate to equality. The 1 mm test and original gather labels stay fixed. Each threshold changes the votes and the pool used to estimate the median cap. The reader, drawing and original solver output remain unchanged.

| Training labels | Predicted ease | Correct type | Also correct side | Also within 3 mm | Joint / 500 | Joint with exact graph |
|---|---:|---:|---:|---:|---:|---:|
| Measured, 0% extra minimum | 1,320 | 413 | 353 | 311 | 60 | 44 |
| Measured, 4% extra minimum | 736 | 324 | 300 | 285 | 69 | 52 |
| Measured, 10% extra minimum | 0 | 0 | 0 | 0 | 54 | 46 |
| Program | 745 | 447 | 377 | 331 | 86 | 65 |

![Two outcomes across eleven geometric cutoffs on the same 500 images](../paper/ease_sweep.svg)

The [complete sweep](../reports/ease_thresholds.csv) gives its largest joint count at 4%, selected retrospectively on these validation images. The program lookup makes only nine more ease calls than this comparator. It gets 46 more allowance hits and 223 more correct instructions overall. Relative to that comparator, joint success improves on 20 designs and worsens on three. The [paired contrasts](../reports/ease_threshold_pairs.csv) are exploratory. On 111 unseen targets the best geometric joint count is two versus three from program labels.

We [resample entire target graphs](../scripts/cluster_ease_sweep.py) uniformly with replacement, keeping all designs in a selected group together. In each of 10,000 draws we reselect the highest scoring geometric threshold for that metric and divide the difference in counts by the number of sampled designs. On 325 exact contour graphs, ten groups contribute a positive net change in joint success against 4% and one contributes a negative change. The largest positive contribution is four designs. Dropping any one group and reselecting the cutoff leaves a gap of at least 13 designs. With 267 graphs after merging free-edge runs, the corresponding minimum is 12.

The [95% bootstrap ranges](../reports/ease_clusters.csv) for the difference in joint success are 1.09 to 5.92 percentage points by exact graph and 0.93 to 5.87 points by merged graph. The gain in correct ease instructions alone is less stable. The best measured cutoff for this metric is 0%, and one graph accounts for 16 of the 20 net hits. Its exact-graph bootstrap range is −.013 to .113 hits per design. The strongest result concerns whole instructions, particularly avoiding spurious ease calls. There is insufficient evidence for more accurate cap prediction across structures. These analyses do not adjust for earlier methods explored on the development set.

## Does execution change the result?

| Separate policy | All rules recovered | Verified geometry | Both | T2 | Mean IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 54 | 111 | 54 | 179 | .701204 | .712701 |
| Attach | 87 | 111 | 86 | 179 | .701204 | .712701 |
| Execute | 87 | 111 | 86 | 178 | .701203 | .712733 |
| Fixed cap | 80 | 111 | 79 | 179 | .701204 | .712701 |

The [full results](../reports/added_ease.csv) include the other three readers. Attach gains 34 joint successes and loses two relative to Original. Compared with Fixed cap it gains seven and loses none. Each of the four readers retains the same verified and joint success sets after execution. Separate has 969 directed failures on 9,015 initially matched stitches both before and after re-solving. Execution loses one T2 pass on the same incompletely matched design in all four readers. [Reconstructing the failed checks](../scripts/check_ease_t2_loss.py) identifies two unmatched stitches evaluated under the equality default in each case. Their intended relation is unknown. The loss remains in the T2 totals.

The [changes by design](../reports/added_ease_pairs.csv) support a gain in transmitted information at fixed geometry. They give no evidence of improved geometric verification from this late intervention. The remaining question is whether the allowance helps when it becomes active in a subsequent design change. The registered 8B pipeline keeps its original solver.

## Reproduction

Use [rule recovery](rule-recovery.md#reproduction) and the original [graph inventory](structural-closure.md#did-the-generator-recover-new-structures). Keep the seven roots in that order. P contains the original generated sequences, L/blind the archived lookup, and N the inventory results. Choose fresh EaseRun, LabelRun and Sweep home directories on the server. The run_both helper runs the first eight before the full 500. Only the grading commands receive reference files.

```bash
set -euo pipefail
run_both scripts/add_ease_instructions.py "${args[1]}" "$P" "$F/draw" "$G/draw" "$C/draw" "$L/blind" "$EaseRun/blind"
run_both scripts/grade_added_ease.py "$PAIR" "$REF" "${roots[@]}" "$Recover" "$EaseRun/blind" "$EaseRun/grade"
run_both scripts/compare_ease_labels.py prepare "${args[1]}" "$P" "$L/blind" "$LabelRun/blind"
run_both scripts/compare_ease_labels.py grade "$PAIR" "$REF" "${roots[@]}" "$EaseRun/blind" "$LabelRun/blind" "$LabelRun/grade"
run_both scripts/sweep_ease_minimum.py prepare "${args[1]}" "$P" "$L/blind" "$Sweep/blind"
run_both scripts/sweep_ease_minimum.py grade "$PAIR" "$REF" "${roots[@]}" "$LabelRun/blind" "$LabelRun/grade" "$Sweep/blind" "$Sweep/grade"
"${py[@]}" scripts/cluster_ease_sweep.py "$Sweep/grade" "$N" | cmp reports/ease_clusters.csv -
"${py[@]}" scripts/check_ease_t2_loss.py "$PAIR" "$REF" "$EaseRun/grade" "$EaseRun/blind" "${roots[@]}"
cmp reports/added_ease.csv "$EaseRun/grade/all/ease.csv"
cmp reports/added_ease_pairs.csv "$EaseRun/grade/all/contrasts.csv"
cmp reports/ease_labels.csv "$LabelRun/grade/all/labels.csv"
cmp reports/ease_labels_pairs.csv "$LabelRun/grade/all/labels_pairs.csv"
cmp reports/ease_thresholds.csv "$Sweep/grade/all/thresholds.csv"
cmp reports/ease_threshold_pairs.csv "$Sweep/grade/all/threshold_pairs.csv"
python -B scripts/plot_ease_sweep.py
```
