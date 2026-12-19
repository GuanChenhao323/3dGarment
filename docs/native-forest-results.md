# Do paired amounts survive the drawing and sewing checks?

**Decision.** Retain the original Typed comparator. Pair passed the [program-only screening test](forest-results.md) but missed the [drawing criteria](forest-drawings.md). On the same generated designs, its gain over independent amounts amounted to one joint success per fit. It did not outperform the forest median, and it increased cutting failures relative to original Typed in all three fits.

## From the image to the generated outline

[Generation](../scripts/draw_forest_programs.py) · [Independent verification](../scripts/grade_forest_programs.py) · [Analysis](../scripts/summarize_forest_programs.py)

We used each image model's own predicted panel masks and stitch partners, with the same frozen Free outline network. The three Typed and three Marginal fits yielded 1,227 distinct image and action-stream combinations. We retained all designs and computed 5,089 distinct combinations of input draft and request within image. Each returned a drawing or solution without a numerical rejection. This does not imply a correct garment. The 16-image pilot reproduced the Free geometry with both the original equality interface and the bypass of the linked head using explicit operation parameters.

The raw outlines are independent of the instruction intervention. The endpoint projection uses the same maximum 10 mm L1 displacement, preserving directions of stitched edges and allowing free rotation of unstitched straight edges. Equal, Mode, Original, Median, Local, Product and Pair start from identical Typed drafts within a seed. Marginal generates its own drafts, with its training mode or equalities. The frozen auxiliary features and geometry stack are shared. Declared supplies reference requests only in evaluation. The operational definition of joint success requires complete recovery of the target requests, satisfaction of the emitted instructions, and independent verification including cutting and stable correspondence. We count T2 separately because it can pass incomplete designs.

## Results

[All counts, shape and pairing scores](../reports/nativeforest_scores.csv) · [Gains and regressions](../reports/nativeforest_changes.csv) · [Paired uncertainty](../reports/nativeforest_effects.csv) · [First failures](../reports/nativeforest_stages.csv)

Each row reports counts out of the same 500 images, in seed order 1212, 1214, 1215. Original is the independent Typed decision with training medians. Median uses forest roles with the same median rule. The next three rows vary only how the amount is selected.

| Method | All requests correct | Independently verified | Joint success | Cut failures |
|---|---|---|---|---|
| Equal | 41 / 40 / 39 | 66 / 63 / 66 | 35 / 34 / 34 | 76 / 76 / 81 |
| Mode | 92 / 87 / 92 | 84 / 80 / 84 | 74 / 70 / 74 | 71 / 69 / 79 |
| Original | 95 / 91 / 97 | 77 / 73 / 82 | 74 / 72 / 78 | 70 / 69 / 75 |
| Median | 96 / 93 / 98 | 78 / 75 / 82 | 75 / 73 / 79 | 71 / 70 / 77 |
| Local | 96 / 94 / 99 | 77 / 75 / 81 | 74 / 72 / 77 | 73 / 71 / 78 |
| Product | 96 / 94 / 99 | 77 / 75 / 81 | 74 / 72 / 77 | 73 / 71 / 77 |
| Pair | 98 / 95 / 101 | 78 / 76 / 82 | 75 / 73 / 78 | 73 / 72 / 80 |
| Marginal with Mode | 92 / 88 / 86 | 81 / 81 / 82 | 72 / 72 / 72 | 70 / 67 / 70 |
| Declared (privileged) | 184 / 183 / 182 | 103 / 96 / 104 | 103 / 96 / 104 | 76 / 75 / 81 |

Pair gained three joint successes per seed against Original and lost two, two and three. Averaging within images before resampling 325 signed contour groups gives +0.13 percentage points (95% interval −0.72 to +0.91). Its average change was −0.000400 in panel IoU and −0.000833 in stitch F1. The changes were small, but both violated the adopted preservation rule. Relative to the forest Median, Pair gained three joint successes in each seed and lost three, three and four.

Against equality on the same graph Pair gained 8.20 points of joint success (interval +4.12 to +13.49). Against Mode on the same graph it gained only 0.53 (−0.48 to +1.83) and against Marginal with Mode it gained 0.67 (−0.52 to +2.06). Recovery of all instructions versus Marginal with Mode increased by 1.87 points (+0.34 to +3.64), but independent verification decreased by 0.53 points (−2.39 to +1.04). Our repeated development data do not establish an end-to-end gain over frequency controls.

## Where did the designs fail?

For Pair, 316, 317 and 318 drawings lacked a complete reference correspondence. Of the remaining 184, 183 and 182, another 86, 88 and 81 had at least one wrong instruction. Among the rest, 20, 19 and 20 failed to satisfy the emitted program. Two in each fit then failed cutting and one more failed verification. This first-failure accounting differs from counting all cutting failures, which include designs with earlier errors.

None of the Typed programs achieved joint success on the 111 unseen signed contours. Marginal with Mode achieved 1, 0 and 0. On the 42 novel multigraphs neither model supplied a single complete initial correspondence. No solver restricted to those initial matches can restore the missing coverage.

## Can a different projection account for the unseen failures?

This [post hoc diagnosis](../scripts/audit_native_radius.py) supplies the true requests on every initially complete Typed drawing. We minimized the movement radius for the hard 3 mm inequalities in the original projection's linear model, before collision, cutting or rematching checks. This model restricts edge directions and the motion of the controls. The minimum applies only to that class of adjustments.

Of 78, 85 and 76 drawings still violating at least one directed request with declarations, 78, 83 and 75 required more than 10 mm. Every one of the 4, 4 and 6 complete matches on unseen contours was outside this budget. Increasing the number of solver iterations within this same motion model cannot remove those exclusions. [Movement counts](../reports/nativebound_radius.csv)

We then allowed endpoint similarities under the same **vertex** cap. Curves can now turn and internal controls can move farther than before. Independent length intervals ruled out 2, 1 and 3 of the unseen occurrences even with this relaxation. The other eight admitted a construction with all directed errors at or below 3 mm and no cutting failures. Only two passed verification. Five failed the independent ease ratio check on 21 seams in total, and one changed assignment.

### The 3 mm residual does not imply a T2 pass

[Plan](native-ease.md) · [Implementation](../scripts/audit_native_ease.py) · [Selected outcomes](../reports/nativeease_selected.csv)

The [checker](../sewable/check/t2_seams.py) accepts an ease residual up to 1 mm directly. Larger residuals may still receive a warning, depending on the measured ratio and length deficit. We kept the checker intact and changed only the ease target in the vertex-based construction from 2.99 to 0.99 mm. Multiplying both length coefficients by 2.99 / 0.99 gives the new tolerance in the same inequalities. This requires distinct edge operands, checked before optimization. Equalities and gathers retain their original target.

All 14 fit-design occurrences from **seven distinct images** remain in the denominator. The matched subset was selected with references. No predictions were replaced when the construction failed.

| Instruction source | Uniform joint | Tighter ease joint | Distinct successful designs, uniform to tight |
|---|---|---|---|
| Original | 2 | 5 | 1 to 2 |
| Pair | 2 | 5 | 1 to 2 |
| Mode | 2 | 5 | 1 to 2 |
| Declared | 2 | 7 | 1 to 3 |

With declarations all eight constructions now passed T2, and the remaining rematching error persisted. The extra predicted successes came from only one additional design per policy, below the required two. The same improvement occurred with Mode. We retain this diagnostic and do not select a replacement solver. The first obstacle for unseen designs is still the initial correspondence. A useful next comparison must change its coverage while independently preserving shape and stitch accuracy.

## Replay and interpretation of the tables

Use the [drawing setup and command sequence](forest-results.md#reproduction). The drawing receipts start with 23ab78a6 / 40ea7318, verification with 7e032bc8 / 321baf1e, and summary with 3e070c1e / 3210eac0. The 500 drawings were sealed before full grading. In the paired tables the sign is Pair minus control. An increase in T1 failures is harmful. The first-failure column `unsolved` counts valid outputs with a wrong residual on an emitted instruction after the earlier coverage and recovery checks, independently of numerical solver status. Raw drafts have no operation scores. Radius columns about rotations cover the selected unseen subset only, including when shown on the all row. In the ease table, `full` counts the fixed input program matches including cases with no new construction. Failure item counts are summed over constructed drawings.

```bash
twice scripts/audit_native_radius.py "$star" "$paired" "$refs"
twice scripts/audit_native_ease.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/summarize_forest_programs.py "$star" --published
"$py" -B -m pytest -q -p no:cacheprovider tests/test_native_forest_tables.py
```

Use `--published` in a single run of either diagnostic to check its archived cases and published totals. The radius receipts start with c8741713 / 39394429 and ease with 876a2dc9 / 3f32825a. The first radius implementation compared in-memory objects directly with JSON arrays. We normalized replay to the serialized representation and checked every case against that first execution. The new output is under forest_radius_v2.
