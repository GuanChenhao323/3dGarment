# What joint training can express on its own generated graphs

[Finite vocabulary plan](typed-program-capacity.md) · [Continuous parameter plan](bundle-axis.md) · [Nine runs](../reports/typedbound_counts.csv) · [Paired transitions](../reports/typedbound_pairs.csv) · [Mean differences](../reports/typedbound_mean.csv)

We reused three initialization seeds of the [matched training experiment](typed-repeat-results.md). Each model sees a garment render. It predicts named panel slots, boundary masks and paired sewing edges. These local options are restricted to the training vocabulary, even though their combinations can be new. For each chosen connection between two panels, a bundle assigns one command to every parallel stitch in that connection. We count a program as possible if it can recover all reference instructions under the [relaxed assignment](program-relabeling-results.md). This is a necessary condition for joint success. It does not establish that a geometric assignment exists or that the drawing passes any physical check.

![Mean counts across fits for structural and program compatibility](../paper/bundle_axis.svg)

## The fixed vocabulary

Typed supervises each bundle with the true vector of roles and directions, distinguishing 1.1 gathers from larger ones. Shuffled permutes training vectors within a structural option, preserving the joint vector distribution within that option. Marginal trains only the pooled structural classes. We use its training mode per generated option as the geometry-only control. The class predicted within a Marginal option has no direct supervision. All three use the same numbers of classes, inputs, training orders, epochs and structural search.

For each panel map and each pair of panels, evaluate the assignment of stitches under each allowed training vector. The lowest cost gives the best possible selection. An even looser test lets each individual slot choose a different vector before the stitch assignment. Neither choice is available to a blind model. We checked every named-address score against its archive.

| Seed | Typed prediction | Marginal graph with mode | Shuffled prediction | Typed graph with mode | Any vector on Typed graph | Independent slots |
|---|---:|---:|---:|---:|---:|---:|
| 1212 | 117 | 109 | 100 | 110 | 129 | 129 |
| 1214 | 115 | 107 | 98 | 106 | 125 | 125 |
| 1215 | 115 | 105 | 98 | 110 | 127 | 127 |

On the same 500 designs, average feasibility under Typed exceeded Marginal with mode by 1.73 percentage points (95% contour bootstrap interval +0.46 to +3.10), Shuffled by 3.40 points (+1.79 to +5.15) and the mode on the very same Typed graph by 1.40 points (+0.20 to +2.68). The first two comparisons change both graph and operation. The third isolates operation choice. At fixed named addresses the same Typed predictions recovered only 72, 70 and 69 full programs, respectively. We averaged paired outcomes within a design before 10,000 resamples of designs or 325 oriented contour groups, seed 1212. The intervals are exploratory and conditional on these three fits.

On the 111 unseen signed contours the net difference against Marginal with mode was zero. Typed predicted feasible commands on 5, 4 and 3 designs. The best full-vector selections allowed 6, 5 and 5. Even independent choice by slot added none. But ignoring amount while checking type and direction allowed 27, 26 and 28. This motivated replacing a single number per role and slot.

## A scalar shared among parallel stitches

[Fit](../scripts/fit_bundle_axis.py) · [Blind prediction](../scripts/predict_bundle_axis.py) · [Source audit](../scripts/audit_shared_amounts.py)

We group training occurrences by named panel pair, structural option and full vector of coarse operation types including direction. We encode a gather as log ratio and ease as log of one plus the cap. Across 301,662 training stitches the 3,207 groups reproduce the original medians. Of the 1,361 groups with variation, 1,014 had a single stitch and 16 had one changing number among multiple stitches. In **331 groups several amounts varied**.

We [rechecked the source programs](../reports/sharedamount_training.csv) after observing that one principal direction captured all variation to the reported precision. In all 7,266 occurrences of those 331 groups, the changing entries of a given occurrence had identical log values. This covers 21,192 changing entries among 21,196 stitches. A shared value would replace 21,192 individual entries with 7,266 parameters in these groups, given the grouping and masks. This is a count of values, without the cost of encoding which slots share a value.

In [500 development programs](../reports/sharedamount_validation.csv), all 387 corresponding occurrences spanning 152 designs had that same equality property. We used the slot masks learned from training. Of 8,359 development bundles, 22 in 14 designs had unseen group keys. The check makes no prediction for those keys or for other corpora. Equal values do not by themselves identify the source lines or establish a universal drafting rule.

We centered the log amounts in each group and fitted a principal direction. Axis fits ridge regression from the frozen Joint planner's 192 hidden features, projects the predicted amounts onto that direction and clips to the observed training range. Full leaves the regression in the original coordinates. Both use the same penalty of 192 with an unpenalized intercept. On groups with exactly repeated varying entries the projected and independent regressions need not differ. The resulting scores were identical. Shift replaces only the amount input with the next image's feature, wrapping at the end.

## Expressibility versus prediction

[Conditional coverage](../reports/axisgrade_bounds.csv) · [Predictions](../reports/axisgrade_scores.csv) · [Changes](../reports/axisgrade_pairs.csv) · [Paired intervals](../reports/axisgrade_mean.csv)

The grid includes the median and 33 equally spaced positions over the observed scalar range. A reference can choose the position separately for each panel pair, but its stitches move together. A successful choice demonstrates expressibility. Failure on a discrete grid cannot rule out an intermediate value.

| 111 training-unseen contours | 1212 | 1214 | 1215 |
|---|---:|---:|---:|
| Compatible stitched graph | 29 | 26 | 29 |
| Any training roles and directions, ignoring amount | 27 | 26 | 28 |
| Any training role vector with median amounts | 6 | 5 | 5 |
| Any training role vector with shared grid | 21 | 19 | 20 |
| Predicted roles with shared grid | 10 | 8 | 7 |
| Predicted roles with median | 5 | 4 | 3 |
| Predicted roles with Axis | 5 | 4 | 3 |

The grid with free choice of roles recovers 15 of 21, 14 of 21 and 15 of 23 previously missing programs below the direction ceiling. The fixed-role grid reaches every direction-compatible prediction in this stratum but cannot fix a wrong role. On 42 novel multigraphs, free choice plus grid admits only 1, 2 and 2 designs. All three fixed-role versions admit zero.

Across all 500, the reference-selected grid allowed 262, 267 and 271 designs, compared with 129, 125 and 127 using training medians. Holding predicted roles fixed lowered grid coverage to 193, 197 and 193. Actual Axis predictions reached **113, 113 and 112**, compared with 117, 115 and 115 using medians. The mean change was −0.60 points (95% contour interval −1.64 to +0.43). Against Shift the net difference was zero (−0.61 to +0.53). Axis lost 15, 24 and 12 numerical passes net against Median at correctly named, directed sites. There is no evidence here that the visual readout can select the right amount.

**Decision.** Keep a shared continuous parameter as a candidate representation. Do not advance the tested image regressor to geometry. For unseen contours the remaining difference between free and fixed roles is larger than the attainable gain from better number selection under fixed roles. The next intervention should isolate which role decisions must change and whether there are useful image cues for them. No new test images were opened.

## Replay

Use the private inputs and setup from [Typed](typed-links-results.md#replay), including the [repeated fits](typed-repeat-results.md#reproduction). The original first phase uses 16 development images for prediction and scoring, 128 training images for the fit. Retain a single CPU thread. The predictor never reads the evaluation references. Only the scorer uses the reference-selected grid.

```bash
twice scripts/typed_capacity.py "$star" "$paired" "$refs"
twice scripts/fit_bundle_axis.py "${d[@]}" "$paired" "$star"
twice scripts/predict_bundle_axis.py "${d[@]}" "$star"
twice scripts/grade_bundle_axis.py "$star" "$paired" "$refs"
twice scripts/audit_shared_amounts.py "$paired" "$star"
python -B scripts/plot_bundle_axis.py
```

On existing records run each command once with `nice -n19 "$py" -B` in place of `twice` and add `--published` to check the fit, replay predictions and recompute the tables. The pilot/full receipts begin with `3ad45898` / `1e44a503` for finite coverage, `1a674a17` / `ee456d0a` for training, `ebe96f6d` / `36cc628f` for predictions, `e5f17ce5` / `b7d15e11` for grading and `319875a4` / `16a57139` for the source audit.
