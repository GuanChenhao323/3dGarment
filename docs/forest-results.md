# Coordinating operations and amounts on generated sewing graphs

[Role protocol](bundle-forest.md) · [Amount protocol](forest-amount.md) · [Drawing protocol](forest-drawings.md) · [Previous capacity study](typed-capacity-results.md)

The image model draws on a local vocabulary of panel options and selects a compatible graph. Several instructions can apply to the very same pair of stitched panels. In the training set, for example, a sleeve connection can require equality, ease or gathering. Treating every occurrence as an independent prediction discards information shared with the rest of the garment. We tested dependence at two stages, first when selecting the type and donor, then when assigning amounts. Both interventions are development comparisons on the same 500 images, with three matched initializations. These images have already informed model choices.

## Which operations go together?

The [decoder](../scripts/predict_bundle_forest.py) learns 630 positive associations from 10,000 training patterns. It extracts an acyclic subset among the currently generated connections and uses exact tree inference to combine the image scores with evidence for the co-occurrence of two vectors of instructions. Every image's original independent choices were reproduced. We also checked the optimizer against enumeration on trees with at most 256 assignments.

We first ask whether all operations agree under **some** matching of the stitched panel graphs and parallel edges. This optimistic check ignores the geometry, panel order and stitch flips. It can eliminate impossible programs before drawing, but cannot certify a match or a valid cut. Each entry below counts whole programs in 500 designs. Read each row in seed order 1212, 1214, 1215.

| Role decision | Type and donor | Within 3 mm with median amounts | At original named addresses within 3 mm |
|---|---|---|---|
| Independent image | 205 / 211 / 206 | 117 / 115 / 115 | 72 / 70 / 69 |
| Forest with image | 209 / 211 / 218 | 118 / 117 / 118 | 72 / 72 / 69 |
| Forest with next image's logits | 122 / 128 / 123 | 93 / 97 / 95 | 59 / 59 / 57 |
| Forest with training frequencies | 172 / 169 / 178 | 116 / 112 / 116 | 71 / 68 / 69 |

The generated graph is always held fixed within a seed. The mean gain in whole-program direction feasibility was 1.07 percentage points (95% contour bootstrap interval −0.25 to +2.32). The largest gain was in the third fit. The cost was **162, 162 and 104 fewer correctly directed or equal seams** at the original named addresses. That amounts to −0.285 correct requests per image (interval −0.402 to −0.184). The 111 previously unseen signed contours gained 3, 0 and 0 whole direction-compatible programs. Across the 42 novel multigraphs, neither predicted policy recovered a whole program by direction in any fit.

The forest changes decisions on 128, 137 and 140 images. An additional retrospective diagnostic let the reference choose any operation vector at a node incident to a selected link, without changing any other choices. It could reach 290, 296 and 299 programs by direction out of 294, 302 and 306 with all options open. This is a limit on *where* the decoder can intervene. It gives no credit to its actual choices.

[Scores](../reports/forestgrade_scores.csv) · [Opportunity](../reports/forestgrade_bounds.csv) · [Changes](../reports/forestgrade_pairs.csv) · [Intervals](../reports/forestgrade_mean.csv)

## Can the two amounts work on the same garment?

The [numerical decoder](../scripts/predict_forest_amount.py) uses the same forest roles for all policies below. On each eligible link, it counts training garments where **both** proposals would pass every numerical request in their respective bundles. Product uses the same training garments but multiplies the marginal frequencies of the two events. Local drops all links and uses all observations for each single bundle. These are controlled comparisons of the objective. The reference is never used to choose an amount. Image retrieves nearest training features for these frequency estimates, and Shift changes only the query image.

| Policy | Whole program under relaxed matching | Whole program at named addresses | Correct numerical requests at named addresses |
|---|---|---|---|
| Median | 118 / 117 / 118 | 72 / 72 / 69 | 557 / 573 / 535 |
| Local | 119 / 117 / 119 | 73 / 73 / 72 | 572 / 593 / 540 |
| Product | 118 / 117 / 119 | 73 / 73 / 72 | 583 / 592 / 545 |
| Pair | 122 / 120 / 122 | 74 / 73 / 73 | 583 / 583 / 541 |
| Image | 118 / 120 / 121 | 73 / 73 / 72 | 559 / 560 / 539 |
| Shift | 121 / 117 / 120 | 75 / 74 / 74 | 544 / 548 / 529 |

Pair gained 9, 7 and 8 whole feasible programs and lost 5, 4 and 4 against Median. The average difference of +0.73 points has a contour interval of −0.49 to +2.00 points. Relative to Local and Product it gained +0.60 (+0.07 to +1.31) and +0.67 (+0.13 to +1.38) points. We averaged seeds within each image before 10,000 paired bootstrap resamples of images or of 325 signed contour groups. The intervals are exploratory, conditional on these fits, with no correction for repeated analyses.

A [follow-up count of distinct designs](../reports/forestimpact_overlap.csv) shows how little independent support is behind these differences. The nine gains against Local came from **four designs**, and ten gains against Product from **five**. Neither contrast had a loss or a gain on unseen contours. At the original named addresses, the gain over Product comes from one design in two fits. Pair actually lost 2, 6 and 14 local numerical hits against Median on the unseen contours. Claims of improved generalization would be premature. Image did not beat Pair or consistently separate from Shift.

[Scores](../reports/forestnum_scores.csv) · [Opportunities](../reports/forestnum_bounds.csv) · [Changes](../reports/forestnum_pairs.csv) · [Intervals](../reports/forestnum_mean.csv) · [Overlap code](../scripts/audit_forest_changes.py)

## Interpretation and the drawing test

Pair crossed the predeclared threshold for a drawing comparison. The relaxed assignment can count a success that the geometric matcher cannot realize. In the [drawing experiment](forest-drawings.md), Typed and Marginal each supply their own graph. The predictor sees the image. The reference checker sees the targets only after drawings and solutions are sealed. The previous [instruction transfer experiment](typed-transfer-results.md) used the first fit and another planner's drawings.

[PatternGSL](https://arxiv.org/abs/2606.24564) predicts a structured garment specification including stitch topology. [Suzuki et al.](https://arxiv.org/html/2612.24894v1#S6) report that sizing garment parts to the same height still leaves discrepancies on curved seams. These are reasons to check the numerical meaning of a connection separately from both existence of a stitch and global scale. [SemDraft](https://arxiv.org/html/2610.21579v1#S3.SS4) studies edit search between two patterns under a fixed execution budget. Here the decisions are sewing instructions given an image, and the same-graph contrasts hold candidate amounts, input drawing and projection budget fixed.

## Reproduction

Use the private [Typed paths and twice function](typed-links-results.md#replay) and completed [axis study](typed-capacity-results.md#replay). Use one CPU thread. Prediction needs training annotations and sealed outputs only. The scorers require the separate references. The draw command takes the three additional trained models shown below.

```bash
twice scripts/predict_bundle_forest.py "${d[@]}" "$paired" "$star"
twice scripts/grade_bundle_forest.py "$star" "$paired" "$refs"
twice scripts/predict_forest_amount.py "${d[@]}" "$paired" "$star"
twice scripts/grade_forest_amount.py "$star" "$paired" "$refs"
twice scripts/audit_forest_changes.py "$star"
transfer="$v/plain_fb1ddfe/transfer_e1629c4"
receiver="$transfer/vertex_d795ce8/receiver_7aedf34"
prefix="$receiver/inverse_4ea3e58/prefix_7cc0a1b6/address_855d7633/plan_9a7eafd1"
pool="$prefix/check_78a3613/order_89582e3/assign_d5dd1276/parts_1e4b200b/blind_c33a0efc/verify_41557e29/pool_8aca902a"
twice scripts/draw_forest_programs.py "${d[@]}" "$transfer/full/relations" "$receiver/full" "$pool/vectors_81af82e1/full" "$star"
twice scripts/grade_forest_programs.py "$star" "$paired" "$refs"
twice scripts/summarize_forest_programs.py "$star"
"$py" -B -m pytest -q -p no:cacheprovider tests/test_bundle_forest.py tests/test_typed_capacity.py tests/test_typed_links.py
```

Use the first five commands once with `nice -n19 "$py" -B` replacing `twice` and add `--published` to replay training, decisions and published tables. Their pilot and full seals start with b2477705 / dffb6a2f, b852ea22 / f3c8e8da, 10ef0877 / db9132f6, 850b0454 / ad39e127 and d5346ed7 / 197207c9. Drawing and verification resume completed rows by default. Add `--replay` to regenerate and compare every stored row. A raw draft has no program. Its instruction-specific zeros in the CSV are placeholders and excluded from program comparisons.
