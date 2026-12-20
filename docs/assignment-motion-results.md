# Stable correspondence and T2 can fail on different drawings

[Initial screen](assignment-prior-results.md) · [Motion protocol](assignment-motion.md) · [Motion counts](../reports/motionstudy_counts.csv) · [Distinct outputs](../reports/motionstudy_distinct.csv) · [Ease protocol](assignment-ease.md)

Only seven of 111 development designs with unseen contours had even one complete initial assignment across the five planners and four decoders. They yielded 24 distinct complete outputs. We retain the other 104 designs as failures for verification and joint success because both require complete initial matching. The solver diagnostics are exploratory and focus on the single feasible, instruction-correct design under the original planner with Combined. This is a different design from the six-panel assignment example.

## Changing the projection

The original solver penalizes seam error beyond 2.99 mm and seeks zero residual for predicted ease and gathers. Boundary uses 2.99 mm for every operation. Capped adds a motion limit of the minimum radius for the emitted 3 mm constraints plus 0.10 mm, never exceeding the original 10 mm L1 cap. When the hard model has no solution it retains the 10 mm budget. All three use the same cutting guard and independent verifier.

On the selected design the original solver achieved independent T2 and satisfied its instructions. The geometry-based panel assignment changed and three stitches were lost. The capped solution kept the initial assignment and all stitches. It still failed independent T2 on ten ease seams. Their measured excess ratios ranged from 9.76% to 14.71%. The seam-line discrepancies satisfied the absolute 3 mm limit. For ease the [checker](../sewable/check/t2_seams.py) accepts a 1 mm discrepancy or allows a warning subject to a relative limit and a deficit check. This matters particularly on short receiving edges.

| Previous solver or ablation | Peak motion (mm) | Panel assignment changes | Lost stitches | Stitch F1 | Panel IoU | T2 | Joint |
|---|---:|---|---:|---:|---:|---|---|
| Original | 10.000 | Yes | 3 | .90323 | .75903 | Pass | Fail |
| Boundary | 10.000 | Yes | 3 | .90323 | .76112 | Fail | Fail |
| Capped | 7.495 | No | 0 | 1.00000 | .76064 | Fail | Fail |

Across the 24 distinct drawings, predicted commands gave two T2 passes with the original projection and none with Boundary or Capped. The three solvers gave zero joint passes. The 24 drawings share seven inputs, so they cannot support an independent-sample estimate.

## A displacement objective with explicit ease tolerances

[Solver](../scripts/assignment_ease.py) · [Counts](../reports/easemotion_counts.csv) · [Distinct outputs](../reports/easemotion_distinct.csv)

We then imposed hard error bounds. Plain uses 2.99 mm for all commands. Reserve uses 0.99 mm for predicted ease and 2.99 mm elsewhere. First minimize the maximum L1 displacement including the curve support bounds. Then minimize total vertex L1 displacement within 0.00001 mm of that optimum and at most 10 mm. Both use the same motion domain as the earlier projection. Both return the actual previous solution on infeasibility, degeneration, a new cutting error or a missed requested tolerance. Count a fallback under the returned result. Neither solver sees reference labels or post-solve assignment. Each draw rechecks the original hard radius with the common 3 mm tolerance. This experiment tests a combination of objective and tolerances against the old method. Plain versus Reserve isolates the ease allowance.

### Why the recovered case matters

The [five-solution trace](../reports/easemotion_example.csv) replays the independent T2 checks from the same initial drawing. Each solution satisfied its own commands under the absolute 3 mm rule. The outcomes separated when the verifier also checked ease ratios and matched the final drawing from scratch.

| Method | Peak (mm) | Failed ease checks | Lost matches | IoU | Stitch F1 | Joint |
|---|---:|---:|---:|---:|---:|---|
| Original | 10.000 | 0 | 3 | .75903 | .90323 | Fail |
| Boundary | 10.000 | 8 | 3 | .76112 | .90323 | Fail |
| Capped | 7.495 | 10 | 0 | .76064 | 1.00000 | Fail |
| Plain | 7.402 | 10 | 0 | .75750 | 1.00000 | Fail |
| Reserve | 8.257 | 0 | 0 | .74894 | 1.00000 | Pass |

Relative to Plain, reserving additional accuracy on ease seams used 0.855 mm more peak displacement and reduced IoU by .00856. It preserved the panel assignment and all matched stitches. Relative to the original projection, Reserve used 1.743 mm less peak movement and lost .01010 IoU. The assignment and the instruction checks both matter. The mode control passed geometric verification but did not achieve joint success. No equality control verified this drawing.

### Scope and decision

For the primary planner and Combined decoder the joint count with predicted commands rose from zero to **one of 111** unseen contours. The recovered contour uses a panel graph seen in training. It is one design shared by four planner policies. It is unrelated to the six-panel example. There were zero successes on the 42 unseen panel graphs. In the 24 distinct complete outputs, Reserve fell back to the previous projection on 22 with predicted commands and 23 each with modal and equality commands. Neither new solver can rescue a missing partner.

The changed ease target was chosen after inspecting failures on this design, and the combined outline model had already missed its overall development gate. We retain those negative findings. This recovery demonstrates feasibility for the specific construction under a fixed assignment-independent test. It does not establish population improvement. A suitable next test holds the solver fixed on other fits, excludes this design from evidence of replication, and compares against the original solver and the common training-mode control on the same starting drawings.

## Reproduction

Use the [assignment setup](assignment-prior-results.md#reproduction) after verifying the complete-input transfer receipt. Keep the archived inputs and per-design proofs on the research server. Table columns for losses, peak movement in micrometres and failed seams are sums. Panel change counts drawings where the initial and final panel maps differ. The counts files give decoders and policies separately. The distinct files deduplicate identical compiled programs within an image prior to applying the four decoders.

```bash
twice scripts/assignment_motion.py "$star" "$paired" "$refs"
twice scripts/assignment_ease.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/trace_assignment_ease.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/assignment_motion.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/assignment_ease.py "$star" "$paired" "$refs" --published
```

For these two studies the first pass uses eight complete outputs on two images. Both full runs check the pilot hashes. Verification on saved coordinates repeats all independent assignments and checks the aggregate files byte for byte.

[Replication across planner fits](assignment-repeat-results.md) found no further recovery.
