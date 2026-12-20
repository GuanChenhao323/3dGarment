# A smaller projected seam error can accompany a worse instruction

On the same **48** eligible development designs with nonmodal gathers, choosing among eight predicted multipliers using generated arc lengths lowered the median worst mismatch from **41.76 to 14.73 mm**. Of 176 directed panel pairs, 58 then met the internal 3 mm check, up from 26. The number meeting the independent target fell from 36 to 28. The selector changed only instructions. These pre-solve results leave the benefit of executing a correctly predicted instruction open.

![Length selection and independent instruction recovery on the same designs](../paper/arc_targets.svg)

All comparisons start with the 500 development inputs and frozen [Geometry outputs, Shape directions and Contour ease](gather-vector-results.md). The 26 failed generations remain in whole-program denominators. A sewn success requires a single consistent cyclic assignment for all instructions. Full boundary matching additionally preserves unsewn positions. There were 132 designs with at least one consistent role and ease assignment, 65 of which had gathers. Among 303 designs with any target multiplier differing from 1.1 by more than 0.000001, 48 had the required assignment. This repeatedly inspected development set cannot supply a confirmatory T2 result.

## Geometry intervention

We [separated size and relative length](gather-arc-factors.md) using the geometric mean and ratio of the two summed arc lengths per directed panel pair. In the 45 eligible Contour failures, the earlier retrieval test placed a compatible training garment in the first ten under every allowed assignment on two designs. Supplying reference size raised this to three, supplying reference ratio to six and supplying both to fifteen. The difference between the partial interventions was +3 [−1, 7] with four gains and one loss. Neither factor alone met the five-design preference threshold. The first-ranked comparison favored ratio by one design. No zero lengths required fallback.

[Rank counts](../reports/arcfactor_rank.csv) · [Paired effects](../reports/arcfactor_delta.csv)

Replacing part of the generated log ratio with its target counterpart gave the following [direct instruction counts](../reports/arcfactor_direct.csv), without training or retrieving a multiplier. We lower-bound the predicted multiplier at 1.1. The same assignment supplies the reference arcs and checks the instruction.

| Fraction of log error removed | 0% | 25% | 50% | 75% | 90% | 100% |
|---|---:|---:|---:|---:|---:|---:|
| At least one assignment, out of 500 | 84 | 84 | 86 | 90 | 97 | 131 |
| Every assignment, out of 500 | 84 | 84 | 85 | 89 | 94 | 131 |
| Recovered among the original 45 failures, any | 0 | 0 | 1 | 5 | 10 | 44 |

Only the 0% column is deployable. Even the exact arc ratio missed one eligible design. The controlling quantity in scoring is the declared multiplier.

## Learning nominal arc targets

The [second-stage model](learn-arc-targets.md) predicts a nominal geometric mean s and a multiplier t for each directed gather group. The implied totals are s√t and s/√t. Only t becomes a sewing instruction. The existing 8B generation is unchanged. The predictor uses image features and averages of dimensionless Shape channels on the two sides. Neither measured arc lengths nor previous numeric commands are passed as input. Panel names identify group membership and are excluded from feature vectors.

All four networks train on 46,664 groups from 10,000 programs, using identical initialization, batches and 16 epochs. The common action set has 513 log-spaced values and one additional value for training coverage. Regression estimates the expected log multiplier. Point maximizes the likelihood of one nearest action. Interval maximizes the sum of probabilities over every action meeting the 3 mm condition on all contacts of the training group. Dark uses Interval with zero image inputs. Shift is a test-time image swap on Interval.

| Method | Sewn / 500 | Full boundary / 500 | Nonmodal sewn / 303 | Correct pairs / 210 |
|---|---:|---:|---:|---:|
| Contour | 87 | 60 | 3 | 66 |
| Image ridge | 88 | 61 | 4 | 72 |
| Regression | 70 | 44 | 0 | 19 |
| Point | 86 | 60 | 2 | 71 |
| Interval | 86 | 60 | 2 | 70 |
| Dark | 86 | 60 | 2 | 70 |
| Shift | 85 | 59 | 2 | 60 |

Interval improved on Regression by 16 [9, 24]. It gained two and lost three against Contour, a change of −1 [−5, 3]. It gained and lost one against Point and agreed with Dark on every sewn verdict. The [execution threshold](../reports/archead_gate.csv) was missed. On the 65 eligible designs with gathers, mean absolute log-ratio error fell from 0.15245 on generated arcs to 0.07711 for Interval. Errors are averaged over groups, admissible assignments and then designs. All 65 admitted correct grid values under every correspondence. Only 19 passed with the predicted values.

[Counts](../reports/archead_totals.csv) · [Design differences](../reports/archead_effects.csv) · [Geometric errors](../reports/archead_errors.csv)

## Supplying the correct outlines

As a [separate diagnostic](arc-target-transfer.md), we gave the frozen predictors correct relative contours, partners and directions while withholding numeric commands and absolute lengths. We compared the first 500 training records to the full development set. On nonmodal designs the first Interval choice passed every group on 169/324 training designs (52.2%) and 10/303 development designs (3.3%). These are different cohorts. Dark recovered 16/303, with an Interval difference of −6 [−14, 1]. This gap warrants a test of generalization before making the grid finer.

On the same 48 eligible nonmodal designs the first choice passed exactly the same two designs on generated and supplied inputs. A target-aware choice among the first eight values per group on supplied outlines could recover 13/48, an increase of 11 [6, 17]. The supplied test uses fixed identity while the generated test permits any consistent assignment. Equal totals do not establish that coordinates are irrelevant.

[Conditional counts](../reports/arcsupply_hits.csv) · [Paired comparisons](../reports/arcsupply_pairs.csv)

## Selection on actual generated contours

Following the [projected lengths in GarmentCode](https://github.com/maria-korosteleva/GarmentCode/blob/main/pygarment/garmentcode/interface.py#L1055-L1072), each contact with donor length D and receiver length R has residual |D/t − R|. The [selector](select-arc-targets.md) takes the first of eight actions with every residual at most 3 mm. If none qualifies it minimizes the maximum residual. The independent reference applies the proposed t to the target receiver and checks against the original drafting request.

The eight Interval actions admitted 11/48 complete successes on generated contours if the grader selected values. The first action recovered two. The selector lost both and gained none. On all 500 it recovered 84 sewn and 58 full-boundary programs, a sewn difference of −2 [−5, 0] versus the first action and −3 [−7, 0] versus Contour. Always minimizing the worst residual and checking group totals also gave 84 sewn successes. We did not proceed to solving.

A post hoc check [matched the same 48 designs](../reports/arcpaired_summary.csv) across decisions. Worst mismatch decreased on 44. Of 15 designs with additional groups passing the internal check, 12 kept the same number of correct groups and three lost correct groups. [None gained](../reports/arcpaired_changes.csv). These observations concern the selection rule on fixed drawings. They do not establish that a lower residual always conflicts with intended construction.

[All decisions](../reports/arcpick_totals.csv) · [Paired effects](../reports/arcpick_effects.csv) · [Candidate ceilings](../reports/arcpick_limits.csv)

All reported intervals are 95% paired percentile intervals from 10,000 design resamples, seed 1212. The next test should use a training-only split to compare generalization and calibration of the same amount predictors before returning to generated inputs. The comparison should include a no-image baseline given the same normalized outlines and preserve the original 500 and 2,000 partitions.

## Reproduction

Use the [earlier environment and frozen archives](gather-vector-results.md#reproduction). The first run of each command uses the pilot. Run the full stage only after it succeeds. The 500 training records in the supplied diagnostic are separate from the 500 development records. Intermediate predictions and trained weights stay in the server account.

```bash
twice scripts/audit_arc_factors.py "$paired" "$val" "$star"
twice scripts/train_arc_targets.py "${args[0]}" "$paired" "$star"
twice scripts/predict_arc_targets.py "${args[0]}" "$paired" "$val" "$star"
twice scripts/grade_arc_targets.py "$val" "$addr" "$refs" "$star"
twice scripts/audit_arc_transfer.py "${args[0]}" "$paired" "$star"
twice scripts/select_arc_targets.py "${args[0]}" "$val" "$star"
twice scripts/grade_arc_selection.py "$val" "$addr" "$refs" "$star"
twice scripts/pair_arc_residuals.py "$star"
```

To check existing archives against the aggregate reports and rebuild the figure, use the commands below. See the [dated log](../reports/daily/2026-12-20.md) for receipts and the pilot scorer correction.

```bash
nice -n19 "$py" -B scripts/audit_arc_factors.py "$paired" "$val" "$star" --published
nice -n19 "$py" -B scripts/grade_arc_targets.py "$val" "$addr" "$refs" "$star" --published
nice -n19 "$py" -B scripts/audit_arc_transfer.py "${args[0]}" "$paired" "$star" --published
nice -n19 "$py" -B scripts/grade_arc_selection.py "$val" "$addr" "$refs" "$star" --published
nice -n19 "$py" -B scripts/pair_arc_residuals.py "$star" --published
"$py" -B scripts/plot_arc_targets.py
"$py" -B -m pytest -q -p no:cacheprovider tests/test_arc_factors.py tests/test_arc_targets.py
```
