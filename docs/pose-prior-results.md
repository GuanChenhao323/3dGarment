# Placement in a matcher and in a drawing prior have different effects

[Protocol](pose-prior.md) · [Counts and fidelity](../reports/pose_prior.csv) · [Paired changes](../reports/pose_prior_changes.csv) · [Reference-assisted diagnostic](panel-pose-results.md)

For each generator the five-neighbor prior used 109,434 training panels in 33 vertex-count groups. Corrections were frozen for all 500 inputs before independent evaluation. The 26 and 32 rejections remain in all denominators. The ordinary geometric matcher was run again on every drawing. Clean requires a complete initial match, passing T2, no cutting failure and no matched directed residual over 3 mm. These results precede projection.

| Drawing | Prior | Complete | T2 | Clean | Cut failures | Matched above 3 mm | IoU | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Geometry | Raw | 141 | 80 | 59 | 15 | 1404 | .682150 | .634299 |
| Geometry | Shape | 138 | 76 | 56 | 16 | 1455 | .681955 | .631712 |
| Geometry | Pose | 137 | 66 | 51 | 16 | 1499 | .681571 | .628422 |
| Geometry | Shift | 133 | 56 | 37 | 15 | 1685 | .680350 | .612993 |
| Program | Raw | 126 | 83 | 58 | 11 | 1299 | .673921 | .617298 |
| Program | Shape | 126 | 67 | 45 | 11 | 1442 | .673720 | .618887 |
| Program | Pose | 123 | 71 | 50 | 10 | 1406 | .673883 | .610044 |
| Program | Shift | 123 | 55 | 39 | 11 | 1568 | .673052 | .597616 |

Under Pose one previously blocked Geometry output out of 34 and zero Program outputs out of 40 became complete. Neither of these subsets contained a clean result. None of the 111 unfamiliar contours completed under any prior. Versus Raw, complete correspondence gained one design and lost five on Geometry, gained one and lost four on Program. Both lost eight clean designs net. The paired 95% bootstrap intervals for the changes in clean rates are both [−3.0, −0.4] percentage points. Mean F1 fell by .005876 and .007254 before rounding the group means.

## Did the conditioning actually change anything?

In the two arms 4,538 of 4,540 and 4,513 of 4,516 panels had enough neighbors. Relative to Shape, Pose changed the five neighbors on 2,544 and 2,536 and changed the resulting coordinates on 2,365 and 2,338 panels. The rows for different and moved count panels exceeding a coordinate difference of 1e−7 mm. Pose moved 3,167 and 3,108 panels relative to Raw.

Counts above 3 mm in the table involve different sets of matches. On 7,223 Geometry seams retaining exactly the same endpoints in the target, Pose repaired 34 violations and created 174. For Program it repaired 32 and created 147 on 6,998 stable matches. These two output sets share images. Moving individual panels can break an already good pair even when mean IoU barely changes. This is evidence against the specific independent contraction tested here. It does not determine what a joint generator could do. The [advance condition](pose-prior.md) failed, so no solver run or tuning followed.

## Reproduction

Use the [8B development paths](verification-paths-results.md#reproduction). The second command requires the sealed S106 diagnostic to define the blocked subsets. The first never reads it. Use `--published` with complete private records or omit it for fresh output.

```bash
taskset -c 27 "$py" -B "$s/predict_pose_prior.py" "$star" "$Large/paired" "$Validation" --published
taskset -c 27 "$py" -B "$s/grade_pose_prior.py" "$star" "$Large/paired" "$Refs" "$Validation" --published
```
