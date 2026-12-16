# Repairing cut geometry while preserving seam lengths

We applied the [rigid linkage procedure](rigid-links.md) separately to autonomous Separate drawings and the [privileged Both diagnostic](supplied-results.md). The procedure only sees the drawing, its own operations and the cutting checker. The second arm has already received the correct gather instructions. We duplicated no designs in the autonomous statistics.

| Input | Attempts | Valid | Cut failures before → after | Verified gains / losses | Maximum motion bound |
|---|---:|---:|---:|---:|---:|
| Autonomous | 500 | 485 | 63 → 36 | 1 / 0 | 8.794 mm |
| Autonomous, unseen subset | 111 | 100 | 24 → 14 | 0 / 0 | ≤ 8.794 mm |
| Supplied, selected | 181 | 181 | 10 → 4 | 6 / 0 | 7.730 mm |

The [27 autonomous corrections](../reports/links_scores.csv) include 13 designs with spikes and 19 with intersections. A design can have both. Only eight corrections have a complete fresh match. Two pass T2 and one passes whole-design verification. None of these counts for complete matching or T2 changed under repair. The one gain also has the exact contour graph. Each of the 486 pinned decisions on changed designs is unchanged. Under [fresh rematching](../reports/links_pairs.csv), the number of matched joins on those designs rises from 485 to 490 and errors from 67 to 68. Differences in mean IoU and pairing F1 over all 500 are −0.00000114 and +0.00016079. The ten unseen corrections all have incomplete fresh matches.

On the [selected diagnostic](../reports/supplied_links_scores.csv), all six corrections are verified on [rematching](../reports/supplied_links_pairs.csv), bringing verification from 163 to 169 of 181. Five also have the exact contour graph. None changes the fixed-address checks or fresh coverage. All six passed T2 before repair. Mean IoU increases by 0.00000350 and F1 is unchanged. This gain depends on privileged instructions.

The method meets the development criterion for an optional cut repair. With only one autonomous gain it supplies little evidence of improved whole-design verification. It cannot reposition a stitch on a different panel, add missing joins, change a ratio or lengthen a degenerate edge. Keep the closure comparison separate from this exploratory follow-up.

## Implementation and numerical audit

For pivot A and original next vertex B, let the distance from B to its new location be h. The rotation has cosine 1 − h²/(2 ‖B−A‖²). Try each sign of the sine. Given that new vertex and the fixed fourth vertex D, intersect circles whose radii are the lengths of the remaining two chords. This preserves all three chord lengths. Rotate each curve's control offsets by the rotation taking its own chord to its new direction. The resulting curve differs by a rigid motion. Using the same parameter on both curves makes each line or Bézier displacement a convex combination of control displacements.

The original run (2b39883c) stopped when the **downstream** projection changed a length by 0.000002081 mm on a diagnostic case. The rigid construction itself differed by about 2.5 × 10⁻¹⁴ mm. Commit 9158004f retains the original drawing if the downstream step violates the numerical contract. We reran both pilots and full arms before rematching. One privileged trial was declined, none autonomous. Each accepted curve has absolute length drift at most 0.000001 mm before and after projection.

The [cross-check](../scripts/verify_closure_arms.py) bounds pointwise L1 motion of every final curve relative to both the initial simultaneous drawing and its projection. For arcs it samples 129 shared parameter values. Let r, s be the radii, u, v the signed sweeps and d the absolute wrapped start-angle difference. The derivative of the displacement has Euclidean norm at most

    |ru − sv| + min(|ru|, |sv|) (d + |u − v|).

Adding √2 times this bound divided by 256 to the maximum sampled L1 error covers intermediate parameters. We round the worst bound upward to the next micrometre. This limits only the additional motion relative to simultaneous closure. The initial construction from Free has a different budget.

## Reproduction

Use the [simultaneous closure inputs](simultaneous-results.md) with the supply, summary and decision_grade jobs complete. The private output folders are guard, supplied_guard and their corresponding grade folders. Pair tables sum before and after over changed cases only. Their higher, lower and same counts include the entire cohort.

```bash
for group in "" --privileged; do
  for flag in --first ""; do
    python -B scripts/draw_panel_links.py "$Root" ${group} ${flag}
    python -B scripts/grade_panel_links.py "$PAIR" "$REF" "$Base" "$Root" ${group} ${flag}
  done
done
python -B scripts/verify_closure_arms.py "$Root"
```
