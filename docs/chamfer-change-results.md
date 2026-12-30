# S350. Three failed cuts account for 99.69% of the net AA distance increase

[Diagnostic plan](chamfer-change.md) · [All totals](../reports/projection_chamfer_change.csv) · [Original scores](../reports/joint_timing_scores.csv) · [Timing study](joint-command-drawings-results.md)

We kept all 500 designs. We inspected every design whose mean panel Chamfer changed in either direction by more than 10 mm during projection. We chose this threshold after observing the aggregate increase. Each triggered design reproduced both original distances to the recorded micrometre.

The table gives sums of design-level differences in mm. The last three columns partition the triggered sum. First we moved and resampled outlines in the original area-centroid frame with the initial panel assignment. We then updated area centroids with the assignment held fixed. Finally we recomputed the minimum-cost assignment.

| Population | Triggered | Total change | Triggered sum | Fixed frame | Recenter | Rematch |
|---|---:|---:|---:|---:|---:|---:|
| AA, 500 |3|+1613.947|+1608.981|+1.302|+1608.888|−1.209|
| MA, 500 |2|+148.734|+201.045|−0.148|+203.845|−2.652|
| AA, 42 unfamiliar graphs |1|+1412.764|+1407.983|+0.922|+1407.061|0|
| MA, 42 unfamiliar graphs |0|+4.611|0|0|0|0|

Every triggered output failed cutting. The three AA cases contributed +3.218 mm to the +3.228 mm mean change. The other 497 summed to +4.966 mm, with possible cancellation. One of the three accounts for nearly the entire net increase among unfamiliar graphs. These nested groups overlap.

In the triggered AA cases the largest Euclidean movement of a panel's area centroid was 22.514 m. The maximum L1 displacement at vertices and at 65 corresponding parameters per edge was 10.000 mm to the reported precision. Sampling gives no continuous guarantee. Across the panels with the largest centroid shift per triggered design, the maximum final centroid distance outside the contour bounding box was 25.154 m and the minimum absolute signed area was 0.1144% of box area. This is consistent with signed-area cancellation on invalid outlines. The centroid displacement is an alignment effect.

The diagnostic leaves every published score and the S349 decision intact. A follow-up should flag ill-conditioned alignment alongside cutting failures and test whether preserving valid outlines during initial drawing prevents the defects.

## Reproduction

Use the [S349 outputs](joint-command-drawings-results.md#reproduction). Run the following command without flags, then separately with `--published`, `--full` and `--full --published`. The pilot includes the first triggered case in addition to the standard initial batch.

```bash
python -m experiments.structure.chamfer_change "$star" "$paired" "$refs"
```

Code fe508d81 produced a2c07db1 for the pilot and fddfbac7 for all 500. The table test in c31981cd reconciles all four rows against the original sums. The CSV stores distances in micrometres and absolute signed area fractions in parts per million. Empty triggered sets use zero for all diagnostic fields.
