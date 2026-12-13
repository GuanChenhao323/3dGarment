# Identical start and displacement budget

[Earlier comparisons](geometry-controls.md) allowed the rule to influence panel closure. Here the original image-only Plain search produces all panel vectors and stitch actions. Free closure integrates each panel independently of the rules. Every method begins at these same vertices, addresses and initial correspondences. All comparisons include the 15 generation rejections among 500 development inputs. No formal test input is used.

## Interventions

* Raw retains the independent closure. Post uses the existing equal-length projection.
* Separate uses the [signed material head](signed-feed.md) trained on local program decisions. Margin has the same predictions and uses a 2.99 mm slack target for every instruction. Separate targets zero residual on predicted gathers and 2.99 mm on equalities. These are soft objectives. All arms use the same 3 mm acceptance tolerance.
* Coupled and Measured share the joint scoring loss. Only the training labels differ. Coupled uses the declared program and Measured uses labels inferred from lengths. Threshold applies the [geometric rule](geometry-controls.md) to pre-closure lengths.
* Declared is a scoring diagnostic. It transfers reference operations to matched pairs, preserving direction, and assigns equality to unmatched predicted pairs. It uses the same projection as Separate. It does not determine any generator choice and cannot restore missing edges. It is not an optimum over all possible vertex movements.

The fixed solver constrains the L1 displacement of each vertex to at most 10 mm from its original closed position and checks the result after replay. Fixed-address errors compare the directed reference operation against the same matched pair before and after projection. Complete requires full one-to-one matching of the two stitch sets. T2 retains the original treatment of unmatched predictions. Verified additionally requires complete matching, directed success, cutting checks and stable correspondence after independent rematching. The [original protocol discussion](geometry-controls.md#why-t2-differs) explains why these criteria can disagree.

## Whole-design results

The [common-start scores](../reports/common_start.csv) recover the earlier Raw and Post outcomes exactly. Of 485 generated drawings, 180 have complete correspondence at the original coordinates. The same 8,974 reference-matched seams are checked for all methods. No relation or solver failure occurred. Replayed vertex motion never exceeded 10 mm.

| Method | Fixed seams over 3 mm | T2 | Verified | Exact and verified | Panel IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 5,835 | 0 | 0 | 0 | .7065 | .7115 |
| Post | 1,916 | 103 | 63 | 38 | .7022 | .7158 |
| Margin | 1,709 | 127 | 84 | 58 | .7044 | .7143 |
| Separate | 1,702 | 126 | 83 | 58 | .7040 | .7137 |
| Coupled | 1,719 | 126 | 83 | 58 | .7041 | .7129 |
| Measured | 1,719 | 124 | 81 | 57 | .7045 | .7122 |
| Threshold | 2,517 | 38 | 24 | 15 | .7062 | .7104 |
| Declared, diagnostic | 1,441 | 145 | 96 | 68 | .7045 | .7171 |

[Paired differences](../reports/common_start_pairs.csv) for Separate versus Post show 25 T2 gains and two losses, +4.6 percentage points (95% interval 2.8 to 6.6). Verification gains 21 and loses one, +4.0 points (2.4 to 5.8). The mean IoU difference is +.00176 (.00055 to .00299) and pair F1 changes by −.00211 (−.00838 to .00410). These intervals do not demonstrate equivalence. Among the 214 fewer fixed-seam failures, gather failures decrease by 198 and equality failures by 54, while other failures increase by 38.

Margin improves verification by one design over Separate. The matched supervision comparison, Coupled versus Measured, has two verification gains and no losses, with the same count of fixed-seam errors. This is insufficient evidence of a general advantage for the declared training labels. On 111 unseen graphs, only four drawings have complete initial correspondence. Even Declared has zero verified successes in this setting.

## Holding the requested distribution total fixed

We [replace predicted local ratios by a shared value](paired-runs.md#does-localizing-the-request-matter-on-generated-patterns) on compatible adjacent seam runs. Total requested material on each side is conserved under the specified allocation. The reference remains hidden during this intervention. The 214 distinct changed projections across arms were independently rematched. The [whole-design results](../reports/run_pool_whole.csv) count all unchanged cases and rejections as well.

| Model | T2 local / uniform | Verified local / uniform | Exact and verified local / uniform |
|---|---:|---:|---:|
| Margin | 127 / 102 | 84 / 63 | 58 / 37 |
| Separate | 126 / 101 | 83 / 62 | 58 / 37 |
| Coupled | 126 / 101 | 83 / 62 | 58 / 37 |
| Measured | 124 / 100 | 81 / 61 | 57 / 37 |

For Separate, the [local minus uniform differences](../reports/run_pool_whole_pairs.csv) are +5.0 points for T2 (3.2 to 7.0) and +4.2 points for verification (2.6 to 6.0). All 21 verification changes favor local requests. The IoU change is −.000098 (−.000169 to −.000038) and the pair F1 change is +.000160 (0 to .000480). Every interval uses 10,000 paired percentile resamples of designs with seed 1212 and is conditional on the fitted models. Development choices and repeated comparisons limit generalization.

## Where the gains occur

A [post-hoc partition](../reports/run_effect_partition.csv) uses the independent reference test from the [paired run analysis](paired-runs.md#is-a-single-local-ratio-feasible). The 64 designs containing an incompatible run have 21 verified outcomes under Separate, zero under Post and zero under uniform redistribution. All 21 also have exact contour graphs. The remaining 436 designs have 62, 63 and 62 respectively. Separate gains no verification over Post in that remainder and loses one. The 25 T2 gains and two T2 losses against Post split the same way. Measured also gains 20 verified designs in the affected group. These findings support a testable claim about preserving local allocation. The subgroup was investigated during development, so it needs independent confirmation. The primary design denominator stays fixed.

## Reproduction

Follow the [geometry control setup](geometry-controls.md#reproduction) through its independent grading step. With the same frozen inputs, set J to a fresh directory under the server home. The first command only consumes predictions. The grading command is the sole source of the Declared diagnostic.

```bash
set -e
run_both() {
  "${py[@]}" "$@" --first
  "${py[@]}" "$@"
}
run_both scripts/project_common_start.py "$H/draw" "$F/draw" "$J/blind"
run_both scripts/grade_common_start.py "$PAIR" "$REF" "$H/draw" "$F/draw" "$J/blind" "$H/grade" "$F/grade" "$G/grade" "$J/grade"
```

Run the [local material tests](paired-runs.md#reproduction) from these archives. To reproduce the last partition after the whole-design comparison, use the same D directory.

```bash
run_both scripts/partition_run_effects.py "$D/bounds" "$D/transfer" "$D/grade" "$J/grade" "$D/whole" "$D/partition"
```

The [generated-action lookup study](action-lookup.md) tests how much of this gain a structural prior can explain. It recovers all 21 additional verified designs using training declarations and the model's own generated actions.
