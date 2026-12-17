# Correcting the predicted seam error changed no verification decision

We applied the [closure feedback protocol](closure-feedback.md) to the same 500 development images. Each method generated its own outlines on an image-predicted sewing graph. The five new conditions all produced 500 valid drawings with no rejected instructions or failed solves. Erase, Separate and Interval are frozen controls. The 16 pilot inputs replayed in the full run.

| Method | Complete | T2 | Strict | Verified | Joint | Own requests pass | Cut failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Feedback | 183 | 173 | 117 | 114 | 90 | 484 | 86 | .740859 | .766970 |
| Full compensation | 182 | 175 | 116 | 113 | 89 | 479 | 87 | .740657 | .764466 |
| Equality with feedback | 187 | 227 | 100 | 96 | 41 | 481 | 93 | .727200 | .768251 |
| Ease count with feedback | 187 | 164 | 112 | 109 | 63 | 483 | 85 | .742190 | .771603 |
| Separate with feedback | 184 | 181 | 118 | 115 | 60 | 485 | 85 | .740767 | .769533 |
| Erase | 183 | 173 | 117 | 114 | 90 | 476 | 84 | .741071 | .767015 |
| Separate | 184 | 181 | 118 | 115 | 60 | 475 | 80 | .740994 | .769419 |
| Interval | 184 | 160 | 112 | 97 | 91 | 476 | 83 | .741299 | .767873 |

Against Erase, Feedback gained eight self-compliant garments and lost none (+1.6 percentage points, 95% paired interval +0.6 to +2.8). T2, strict, verified and joint decisions each matched on every image. Initial assignments agreed on 411 images. Cutting failures rose by two and mean IoU fell .000212 (paired interval −.000441 to −.000016). Mean maximum displacement from Free before final projection was 29.323 mm versus 26.838 mm. Subsequent motion from each generated outline stayed within 10 mm. The final step repaired 13 independent seam failures and introduced four compared with 47 and five for Erase. The starting geometries differ.

Against equality with feedback, Feedback gained 25 verified designs and lost seven. All these transitions occurred on the same initial correspondence across arms. The difference was +3.6 percentage points (paired +1.4 to +5.8, graph −1.01 to +9.56). T2 moved in the opposite direction. With complete correspondence required, strict passes rose by 17. Without it, passes fell by 54. Among 111 unseen contours Feedback obtained ten complete matches and seven verifications. The historical subset of 34 novel graphs had no complete matches.

None of the seven contrasts passed every development criterion. End compensation with this predictor. We next check how incomplete assignments contribute to the T2 reversal while keeping all original decisions fixed.

[All scores](../reports/feedback_scores.csv) · [Paired estimates](../reports/feedback_pairs.csv) · [Graph resampling](../reports/feedback_clusters.csv) · [Assignments](../reports/feedback_matching.csv) · [Decisions](../reports/feedback_decisions.csv)

## Reproduction

Use the [original allocation inputs](cone-allocation-results.md), with single-thread numerical libraries. Generate every proposal before reading references.

```bash
draw=(nice -n19 "$py" -B scripts/draw_feedback.py "$features" "$data" "$serial" "$plain" "$root")
grade=(nice -n19 "$py" -B scripts/grade_feedback.py "$root" "$paired" "$refs")
"${draw[@]}" --first
"${draw[@]}"
"${grade[@]}" --first
"${grade[@]}"
"${grade[@]}" --published
```
