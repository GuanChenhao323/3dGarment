# Complete rule prediction on the same Free drawing

All ten conditions use the same 500 image-generated drawings, each with its own predicted pairing, before coupled seam closure. Each projected arm has 10 mm per vertex. The diagnostic Declared transfers the reference only at scoring time. All arms kept 500 outputs. There were no generation, operation or solver rejections. The [frozen protocol](neutral-joint.md) requires independent geometric verification as well as safeguards on cutting, program recovery and fidelity.

| Condition | T2 | Verified | Joint | Cutting failures | IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 0 | 0 | 0 | 77 | .7454 | .7691 |
| Equal | 101 | 66 | 35 | 76 | .7407 | .7688 |
| Threshold | 38 | 26 | 12 | 73 | .7452 | .7643 |
| Separate | 123 | 87 | 52 | 73 | .7428 | .7688 |
| Categorical | 114 | 80 | 76 | 71 | .7431 | .7672 |
| Interval | 113 | 80 | 75 | 70 | .7430 | .7687 |
| Measured | 89 | 64 | 51 | 72 | .7432 | .7697 |
| Histogram | 86 | 62 | 48 | 72 | .7431 | .7668 |
| Ease count | 99 | 73 | 59 | 72 | .7431 | .7655 |
| Declared, privileged | 142 | 100 | 100 | 77 | .7433 | .7687 |

[Scores](../reports/neutral_joint_scores.csv) · [Design pairs](../reports/neutral_joint_pairs.csv) · [Cluster intervals](../reports/neutral_joint_clusters.csv) · [Decision checks](../reports/neutral_joint_decisions.csv)

## What the comparisons support

* Against Equal, Interval gained 19 geometric verifications and lost five. The difference was +2.8 percentage points (95% design interval +1.0 to +4.8). One graph contributed 11 net gains. Resampling the 325 exact reference graphs gave −0.80 to +7.99 points.
* Against Ease count, Interval gained 12 and lost five (+1.4 points, design interval −0.2 to +3.0, graph interval −0.79 to +4.25). For joint success the change was +3.2 points with both intervals positive (design +1.4 to +5.2, graph +0.96 to +6.04). Requiring exact signed topology as well brings the graph lower endpoint to zero.
* Categorical and Interval each verified 80 designs, with one success unique to each. Separate verified seven more than Interval but recovered and satisfied 23 fewer complete programs. The explicit ease policy trades some geometric successes for better instruction recovery in this comparison.
* All three adoption tests failed. These results give no evidence for the extra interval loss. They do not justify replacing Separate for geometric projection. This reused development sample cannot answer the reserved paired 8B question.

## Where the pipeline fails

The unclosed drawings supplied 10,138 matched seams and 181 complete assignments. Even with reference operations only 101 designs satisfied all directed constraints at those complete addresses. One failed cutting and 100 verified. Only six of 111 unseen signed contours were complete, and none verified even with Declared. None of 34 new panel multigraphs had a complete starting match. This limits any claim of coverage. The [protected-gather experiment](joint-ease-results.md) started at a different stage with 184 complete assignments and 115 verified parents. Its counts cannot be pooled with these.

## Reproduction

Use the paths in the [fixed drawing study](joint-ease-results.md). Keep one numerical thread. Run prediction to completion before grading.

```bash
cpu=(nice -n19 "$py" -B)
predict=(scripts/project_neutral_joint.py "$features" "$data" "$serial" "$plain" "$relations" "$trained" "$histogram" "$ease_count" "$root")
grade=(scripts/grade_neutral_joint.py "$root" "$paired" "$refs")
"${cpu[@]}" "${predict[@]}" --first
"${cpu[@]}" "${predict[@]}"
"${cpu[@]}" "${grade[@]}" --first
"${cpu[@]}" "${grade[@]}"
"${cpu[@]}" "${grade[@]}" --published
"${cpu[@]}" scripts/neutral_decisions.py "$root" --published
```
