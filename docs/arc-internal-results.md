# What information about gather amounts generalizes?

A model can use an image to distinguish which gather is stronger while missing the numerical tolerance on nearly every complete design. We [froze an internal comparison](arc-internal.md) after the [earlier interval predictors](arc-target-results.md) showed a large training to development gap. We then [examined the resolution](internal-separation.md) of those same predictions. All inputs in this study come from the original training pool. The networks are newly initialized, but these data have been used previously. The results are exploratory.

## Internal split

We separated 10,000 unique design IDs into 8,000 for fitting, 1,000 for epoch selection and 1,000 for checking. We found no exact duplicate among the 10,000 pooled image descriptors. The three partitions contained 37,311, 4,633 and 4,720 directed gather groups. Normalization and the 514 multiplier actions used only fitting records. The fixed image features pool darkness, contrast and gradient directions over 12 × 12 cells. The networks have the same architecture, batch order, training budget and size supervision. Each receives relative panel features derived from the correct contours and supplied gather directions. This diagnostic does not generate a drawing.

**Mass** maximizes the sum of predicted probability over all acceptable actions. **Hit** fits the binary success of each action under the same 3 mm tolerance, so several actions can have high probabilities. The network returns the action with the largest logit. **Mask** removes images or spatial cells during training. **Dark** always receives zero image features. A separate shift control exchanges image descriptors between designs at evaluation.

A design passes only if all groups pass, including groups with the common 1.1 multiplier. The primary subset contains at least one other multiplier. These are the [results at selected epochs](../reports/arcinner_check.csv). The last column lets the evaluator choose from eight actions per group and is diagnostic only.

| Model | Epoch | Fit / 5,204 | Selection / 638 | Check / 646 | Mean fraction of correct groups on check | Top-eight ceiling / 646 |
|---|---:|---:|---:|---:|---:|---:|
| Mass Full | 16 | 2,864 | 28 | 31 | 18.36% | 147 |
| Mass Mask | 16 | 1,365 | 27 | 37 | 20.80% | 157 |
| Mass Dark | 8 | 250 | 36 | 30 | 18.76% | 159 |
| Hit Full | 8 | 456 | 30 | 29 | 18.30% | 59 |
| Hit Mask | 8 | 323 | 34 | 27 | 18.50% | 57 |
| Hit Dark | 8 | 208 | 27 | 28 | 17.82% | 52 |

The primary Hit Mask comparison with Mass Full gained 12 designs and lost 16, a difference of −4 [−14, 6]. No image model cleared the paired threshold against both Dark and shifted inputs. Mass Dark won on the selection partition. Mass Mask had the highest observed check count, but the advantage over Mass Dark was uncertain at +7 [−5, 20]. We retain the original choice and report all arms. The grid admitted a correct solution on all 646 designs.

The large Mass Full discrepancy persisted on this split, with 55.0% complete successes on fitted designs and 4.8% on check. Masking brought the fitting rate down to 26.2%. Its paired change in check accuracy by group, averaging fractions per design, was +2.44 percentage points [0.30, 4.63] relative to Mass Full. For Hit, error in calibrating the chosen action, weighted by group over ten probability bins, was 0.0846 for Full, 0.0361 for Mask and 0.0188 for Dark. Better calibration did not translate into more complete programs.

[Selection history](../reports/arcinner_history.csv) · [Paired effects](../reports/arcinner_effects.csv) · [Calibration](../reports/arcinner_calibration.csv) · [Decision](../reports/arcinner_gate.csv)

## What the image does tell us

On the same 646 designs the mean of the worst receiver error per design was 54.00 mm for Mass Full and 66.70 mm for Mass Dark. The paired reduction was 12.70 mm [7.62, 17.64]. With a coarse diagnostic that allows every multiplier to be within a factor of 1.25, 355 designs passed with images and 287 without. At 3 mm the counts were 31 and 30. We retain the 3 mm criterion for program recovery.

We paired distinct check designs sharing an ordered pair of panel names and contact count. We required disjoint acceptable intervals, then computed a maximum matching separately for three multiplier separations. Each design appears at most once per stratum. Both designs have an existing prediction and we measure whether the order agrees with their reference multipliers. Ties receive half credit.

| Larger divided by smaller | Pairs | Mass Full | Mass Dark | Mass Full shifted | Full minus Dark, percentage points |
|---|---:|---:|---:|---:|---:|
| Up to 1.10 | 315 | 57.9% | 52.9% | 51.4% | +5.1 [−1.9, 11.9] |
| Above 1.10 to 1.25 | 318 | 67.1% | 61.6% | 54.2% | +5.5 [−0.9, 11.9] |
| Above 1.25 | 315 | 72.7% | 64.1% | 56.5% | +8.6 [1.6, 15.2] |

Only the widest stratum gave a positive lower bound against both controls on this ordering measure for Mass Full. In a distinct test of which target each prediction was nearer in log space, Mass Full did not clear both comparisons in any stratum. All intervals use 10,000 paired percentile resamples with seed 1212, resampling entire designs or matched pairs as appropriate. They are unadjusted and conditional on this split and training seed. Different designs may appear across strata. The resolution test is post hoc and does not establish an intrinsic limit of image-based prediction.

[Accuracy by tolerance](../reports/arcres_widths.csv) · [Matched pairs](../reports/arcres_pairs.csv) · [Paired differences in native units](../reports/arcres_effects.csv)

## Implication for the generator

We stopped tuning the pooled descriptor. Two distinct approaches to richer conditioning are relevant. [Multi-Part Sewing Pattern Generation](https://arxiv.org/abs/2612.24894) specifies a target component by caption and maps image and part features into a pattern representation. [DressWild](https://arxiv.org/abs/2602.16502) normalizes pose and conditions on pose-aware garment features. Their tasks differ from recovering the amount on a specific generated interface. To test an alternative visual input fairly, retain the split and expose exactly the same panel information to the image and no-image models. First establish how often correct roles and amounts can matter under the [original geometry and projection budget](shape-map-results.md).

## Reproduction

Use the paths, environment and frozen training bank from [the previous experiment](arc-target-results.md#reproduction). Pilot and full runs write in the server account. The checks reload saved checkpoints, repeat prediction and reconstruct the assignment pairs. The internal experiment does not open the original development or primary images.

```bash
twice scripts/fit_internal_arcs.py "${args[0]}" "$paired" "$star"
twice scripts/grade_internal_arcs.py "${args[0]}" "$star"
twice scripts/check_arc_resolution.py "$paired" "$star"
nice -n19 "$py" -B scripts/grade_internal_arcs.py "${args[0]}" "$star" --published
nice -n19 "$py" -B scripts/check_arc_resolution.py "$paired" "$star" --published
```
