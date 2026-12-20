# The recovered design did not repeat with other planners

[Protocol](assignment-repeat.md) · [Generation](../scripts/repeat_assignment_draw.py) · [Verification](../scripts/repeat_assignment_grade.py) · [Per-fit outcomes](../reports/assignrepeat_scores.csv) · [Unique designs](../reports/assignrepeat_unique.csv)

**The transfer criterion failed.** The [original exploratory recovery](assignment-motion-results.md) used fit 1212. The other two fits did not achieve a joint pass on the motivating image or any of the other 110 designs with unseen contours. Both fits had access to the same visual inputs, training split, coordinate models, command bank and projection methods. Only the planner weights varied. This is a development sensitivity test.

| Planner | Drawings | Complete initial match | Correct instructions | Reserve fallbacks among complete | Verified /111 | Joint /111 |
|---|---:|---:|---:|---:|---:|---:|
| 1214 | 111 | 5 | 3 | 5 | 0 | 0 |
| 1215 | 111 | 7 | 3 | 7 | 0 | 0 |

Both methods produced a different seam address list on the motivating design compared with 1212. Their initial stitch F1 values there were .949 and .915. Neither achieved complete matching. On the other 110, 17 pairs of predictions across 1214 and 1215 had identical starting geometry and emitted commands. [Exact replay audit](../reports/assignrepeat_identity.csv). The 42 designs with novel panel multigraphs had no complete initial match. A solver cannot restore the required initial correspondence in this evaluation. Under equality, training modes and predicted commands, both new methods and the original projection scored zero verified and zero joint designs on the 111. No gains or losses were hidden by aggregation.

## What prevented a test of the new solver?

The 12 complete outputs cover seven unique designs. Six outputs on three designs also had correct instructions. We [re-solved their displacement bounds](../scripts/check_repeat_limits.py) after observing all Reserve projections fell back to the original solver. The 10 mm limit remains fixed. Even with a uniform 3 mm allowance on every predicted operation, the least required peak movement ranged from 10.272 to 25.387 mm among those six. The tighter internal allowance on ease cannot explain that obstruction.

For each of the six, we then kept every geometric restriction and removed all but one seam inequality pair in turn. In five outputs, a single equality already required more than 10 mm. Across these outputs nine individual seams exceeded that limit. The remaining drawing could satisfy each seam separately within 9.692 mm yet required 10.272 mm to satisfy all of them simultaneously. These are [bounds for this deformation family](../reports/assignrepeat_limits.csv). A different coordinate generator, different starting panel proportions or different deformation family may alter them.

The immediate test for a successor is whether it can put equality lengths in range during generation while retaining the independently evaluated panel identities. Repeating the final tolerance adjustment on the same starting coordinates cannot distinguish the methods here. The first successful example remains useful as a check of the semantics of ease.

## Replay

Use the [assignment study inputs](assignment-prior-results.md#reproduction). The rank list is frozen before decoding. Only the image, archived generated program and trained models enter the new drawing stage for each rank. The reference is consulted during grading. The two initial pilots each use eight images. The grader keeps all 111 inputs per fit and runs projections only on initial complete matches, a necessary condition for verification. Its T2, self-pass, lost and fallback counts therefore concern those complete starts. All IoU and F1 columns in the scores table sum initial parts per million. Full rule concerns the original predicted instructions in each row, independent of the execution policy. The unique-design table counts hits in either fit only once.

```bash
twice scripts/repeat_assignment_draw.py "${d[@]}" "$transfer/full/relations" "$receiver/full" "$pool/vectors_81af82e1/full" "$paired" "$star"
twice scripts/repeat_assignment_grade.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/check_repeat_identity.py "$star"
nice -n19 "$py" -B scripts/check_repeat_limits.py "$star"
nice -n19 "$py" -B scripts/repeat_assignment_grade.py "$star" "$paired" "$refs" --published
nice -n19 "$py" -B scripts/check_repeat_identity.py "$star" --published
nice -n19 "$py" -B scripts/check_repeat_limits.py "$star" --published
```

The first two commands support `--replay` to reconstruct archived data. The counts of unique inputs in the limits table include the initial geometry and all three rule lists on each design. The identity table instead tests the pair of geometry and predicted operations.
