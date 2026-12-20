# Do the extra correct programs produce verifiable patterns?

[Transfer plan](command-transfer.md) · [Paired transitions](../reports/transfertrack_changes.csv) · [First failures](../reports/transfertrack_stages.csv) · [Effects](../reports/transfertrack_effects.csv) · [Per-fit totals](../reports/transfertrack_totals.csv)

![Transfer and independent verification](../paper/command_transfer.svg)

## What transferred

The image reader gained 28 correct sewn programs and lost five against the training mode. Of the 28 gains, **16** were also gains on the original geometric assignment and **nine** became new joint successes. Twelve lacked a complete assignment. The other seven failed their own requests after projection. Of the five losses, two lacked a complete assignment and three became joint losses. With three fixed fits this gives a net **two joint successes per 500 designs**. Four designs improved on average across fits and two regressed. The paired estimate of +0.40 percentage points has a descriptive 95% interval of −0.30 to +1.30 by contour group.

These are events from the same 500 development images under seeds 1212, 1214 and 1215. Each comparison keeps the Typed Sum panel plan, stitching, Free coordinates and original movement cap fixed. Both modes use training data for numerical values. The [cycle test](joint-command-choice-results.md) admits an order-preserving signed match across sewn edges, ignoring free edges. The [drawing test](native-forest-results.md) chooses a geometric match before scoring any operations. It also checks the solution against its own program, the reference requests, cutting checks, stable rematching and T2. The two matches are different. For example, six pairs passed the mapped instruction test under both methods despite neither passing the cycle test. An additional mapped loss occurred outside the five cyclic losses.

Independent verification worsened by 1.07 points [−3.46, +0.54]. Only **four of the nine** new joint successes were new independent passes. Five had already passed independent verification with an incorrect program. Where neither program passed the cycle test, independent verification gained four and lost 21. T2 alone gained 23 and lost 16 over the whole set. It can accept incomplete designs. Mean post-projection IoU changed by +0.00020 and pairing F1 by −0.00175.

Against Marginal Sum with mode on its own drawings, Typed Sum with emitted requests gained 1.60 points on cycles, 1.13 on mapped requests, 0.53 [−0.36, +1.57] on joint success and −0.80 [−3.01, +0.82] on verification. This comparison changes both training and the generated geometry. On the 111 unseen signed contours, neither of the two new cycle successes transferred to a mapped gain. There were no cyclic gains on the nested 42 novel multigraphs. Generated combinations remain limited by the slot menus.

Intervals use 10,000 paired bootstrap draws after averaging within image, conditional on three fits. The default resampling unit is one of 325 reference contour groups. The effects file also gives image resampling. Percentage point units apply to binary outcomes. IoU and F1 use parts per million, movement uses micrometres, and the totals table sums those quantities across each cohort.

## Can the geometry tell us which program to use?

[Decision rule](command-feasibility.md) · [Policy totals](../reports/requestgate_totals.csv) · [Paired effects](../reports/requestgate_effects.csv) · [Lost checks](../reports/requestgate_failures.csv) · [Selected rotation cases](../reports/requestgate_rotation.csv)

We evaluated two candidate programs on the same generated geometry. The ready rule switches only if the preferred candidate fails to meet its own requests within 3 mm or fails cutting and the other candidate passes both. The hard rule also requires that the original linear model cannot meet the preferred requests at 10 mm. The policy is chosen from restored predictions before opening reference scores. Both candidates have already been projected, so this intervention requires two solutions when the programs differ.

| Preference | Switches | Correct mapped requests | Joint | Verified | T2 | Cut failures |
|---|---:|---:|---:|---:|---:|---:|
| Image | 0 | 283 | 224 | 232 | 331 | 214 |
| Image, ready | 12 | 283 | 224 | 232 | 333 | 214 |
| Image, hard | 11 | 283 | 224 | 232 | 332 | 214 |
| Mode | 0 | 271 | 218 | 248 | 324 | 219 |
| Mode, ready | 48 | 274 | 221 | 255 | 346 | 218 |
| Mode, hard | 48 | 274 | 221 | 255 | 346 | 218 |

Counts pool 1,500 image and fit events, including all failures. **Neither direction passes the decision rule.** Preferring mode gained seven independent passes and three joint successes over fixed mode, yet still lost three joint successes relative to fixed image predictions. Preferring image recovered none of the 24 independent verification losses. In all 24 events, both candidates were ready. The image program produced a reference residual above 3 mm on at least one seam.

For the seven correctly mapped gains with unmet requests, all seven were outside the linear motion budget. Even allowing stitched edges to rotate, two failed independent chord interval bounds. With the [existing tight ease construction](native-ease.md), five passed cutting and the directed length check. Three passed T2 and full verification. Rotation keeps the vertex bound but may move control points farther. This subset was selected with references and supplies no policy gains.

## What did the failing instructions say?

[Event counts](../reports/checkloss_cases.csv) · [Seam counts](../reports/checkloss_seams.csv) · [Diagnostic](../scripts/audit_check_losses.py)

The 24 losses involved ten designs. Twelve events had a wrong operation type on a failing seam, three a reversed donor and nine a different numerical value with the correct type and donor. These categories are assigned per seam, then counted once per event for each category present. For these losses the counts happen to partition the events. Of the 55 affected seams, 23 reference equalities were called ease and five reference eases became gathers. Twelve ease operations had reversed direction and 15 had a different value. For those last 27 seams the successful mode used equality. Scoring a projected shape and scoring its stated program answer different questions.

For each event we minimized movement under both the failing and passing instructions together. We separately combined the failing and reference instructions. In each calculation the 10 mm cap excluded five losses. These counts alone do not certify a cuttable common solution on the remainder. In the other direction, eight verification gains came from four designs, with seven outside the two-program motion bound. These results motivate a geometry-only intervention.

## A common solution without changing what the model said

[Protocol](dual-request-projection.md) · [Projection and independent grading](../scripts/project_dual_requests.py) · [Counts](../reports/dualrequest_totals.csv) · [Paired changes](../reports/dualrequest_changes.csv) · [Support check](../scripts/check_dual_recovery.py)

Keep the image program. When it differs from mode and both original solutions are ready, give the solver both lists of linear seam constraints on the same Free drawing. Equalities, ease intervals and gather slopes are evaluated on their respective edge operands. Minimize total slack and displacement using the existing soft solver with interior targeting off. Accept only a cut-clean result satisfying both lists within 3 mm. Otherwise keep the original drawing. The duplicate control supplies the image list twice with identical budget, solver settings and acceptance logic. The eligibility bits were computed from generated outputs in the earlier readiness pass. Each trial is selected before independent grading. The number of emitted instructions, roles and amounts stays fixed.

| Projection | Tried | Accepted | Joint | Verified | T2 | Cut failures |
|---|---:|---:|---:|---:|---:|---:|
| Original image | — | — | 224 | 232 | 331 | 214 |
| Duplicated image | 54 | 54 | 219 | 227 | 314 | 214 |
| Image and mode | 54 | 45 | 224 | 246 | 339 | 214 |
| Fixed mode with its own program | — | — | 218 | 248 | 324 | 219 |

The dual projection recovered 14 independent passes and lost none versus original image. Verification rose by 0.93 points [0.00, 2.73]. Joint success and pairing F1 were unchanged. Mean IoU changed by +0.00003. Nine proposals fell back because of residuals. No numerical failures occurred. Relative to duplicate it gained 19 verified and five joint events, with F1 lower by 0.00035. **Keep this development candidate** under the registered geometry criteria. Its independent pass count still trails fixed mode by two events, with a difference of −0.13 points [−0.91, +0.64]. Comparing duplicate and dual includes any difference in fallback frequency.

The 14 recoveries were seven type errors, three direction errors and four value errors in the losing image solution. Those labels describe the original geometry's violations. No wrong instruction was rewritten. Of the ten remaining losses, five type errors triggered fallback and five value errors persisted despite satisfying both programs. The recovered events cover just **six images in two reference contour groups**. Four images improved on all fits and two on a single fit. Only one trial was eligible on the 111 unseen signed contours and none on the 42 novel multigraphs. No new joint success occurred in either stratum.

The result separates two objectives. A second plausible instruction can protect physical agreement on familiar drawings while leaving the emitted program incorrect. A stronger test needs independent contour groups and a candidate distribution available without named slots. The missing complete assignments on novel structures remain upstream of this intervention.

## Reproduction

Use the [native drawing environment](forest-results.md#reproduction) and the [command archives](joint-command-choice-results.md) from the same development split. Use a private output directory and one CPU thread. The first two analyses require both pairs of prior archives. Verification receipts are checked before linking drawings by their original plan hashes, indices, stitches and operations.

```bash
twice scripts/trace_command_transfer.py "$star" "$paired" "$refs"
twice scripts/check_request_gate.py "$star" "$paired" "$refs"
twice scripts/audit_check_losses.py "$star"
twice scripts/project_dual_requests.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/check_dual_recovery.py "$star"
"$py" -B scripts/plot_command_transfer.py
```

Here `twice` runs the 16-image pilot with `--first` and then the full command without that flag. To verify existing archives, replace each invocation of `twice` with `nice -n19 "$py" -B` and append `--published`. The four full receipts start with 6c800218, af878188, 38bb3c42 and de4fea56. In the dual tables, fixed and harmed count seams against the initial reference assignment. Their changes are per image. The two rightmost columns of the changes table always track the image baseline against mode, even for comparisons to another baseline.

The [connected fragment follow-up](fragment-cover-results.md) measures which novel sewing programs can be assembled from the training sources and tests fixed-budget source selection.
