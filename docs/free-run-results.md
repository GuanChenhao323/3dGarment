# Swapping programs across free boundary subdivisions

We found 62 eligible alternative plans across 49 of 500 development images. The [protocol](free-runs.md) selects one per image from four image-only planners, using no score to break ties. The 451 other images have no such pair in this pool. In A the original Joint planner supplies the address stream. B changes only the multiplicities of consecutive free-edge symbols. Generated curves can change with the stream. The two plans preserve ordered sewn endpoints and flips, which makes an ordinal transfer possible.

In the 49 pairs the program changed on 29 designs. Of 1,446 seams, eight changed type, one changed donor at fixed type, and 74 changed amount at fixed type and donor. These categories are exclusive in that order. The 20 unchanged programs stay in both comparisons. Each swap reuses the identical pre-closure draft for that row. The geometry after closure and the independent assignment can change. All outputs were valid.

| Drawing plan | Program | Complete | Verified | Program recovered | Joint | Cut failures | Mean IoU | Pair F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | A | 14 | 9 | 5 | 4 | 13 | .712329 | .718204 |
| A | B | 14 | 9 | 5 | 4 | 13 | .712586 | .725406 |
| B | A | 13 | 7 | 5 | 4 | 14 | .709544 | .714554 |
| B | B | 13 | 7 | 5 | 4 | 14 | .710334 | .723532 |

Changing programs at a fixed drawing input produced no gain or loss in verification or joint success in either direction. Using B to redraw at a fixed program lost verification on the same two designs under either program and gained none. All four cells share the same four joint successes. With program B, relative to A on drawing A, matched stitches rose from 981 to 992 and the number over tolerance rose from 117 to 125. The stable whole-design totals therefore do not imply that individual seams were unaffected.

Neither effect reached the five-design decision threshold. We will check which instruction types the current decoder cannot express. The study does not establish general invariance to subdivision. Only 14 original drawings had complete matches, and the selected alternatives need not have the same shape.

[Screening](../reports/free_runs_summary.csv) · [Outcome counts](../reports/free_runs_scores.csv) · [Transitions](../reports/free_runs_pairs.csv)

Use the same private conditional study, original feature paths and frozen models as the Degree drawings, omitting the signed head argument because its outputs are already sealed. Use the original paired validation directory and frozen v2 length reference file. The first two stages below require only the prediction archive and weights.

```bash
cpu=(nice -n19 "$py" -B)
draw=(scripts/cross_free_runs.py "$features" "$data" "$serial" "$plain" "$relations" "$fit" "$prior" "$root")
grade=(scripts/grade_free_runs.py "$root" "$paired" "$refs")
"${cpu[@]}" "${draw[@]}" --first
"${cpu[@]}" "${draw[@]}"
"${cpu[@]}" "${grade[@]}" --first
"${cpu[@]}" "${grade[@]}"
"${cpu[@]}" "${grade[@]}" --published
```
