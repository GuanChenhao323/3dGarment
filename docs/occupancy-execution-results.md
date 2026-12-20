# From an exact instruction match to twelve matched stitches

[Exploratory follow-up](occupancy-execution.md) · [Generator](../scripts/draw_occupancy.py) · [Evaluator](../scripts/verify_occupancy.py) · [Audit](../scripts/audit_occupancy.py) · [All outcomes](../reports/occgeo_counts.csv)

**The two structural recoveries were the same program on one design.** Of the 111 development designs with unseen contours, the Global and Unary policies both recovered the same six-panel design with 20 stitches under anonymous cyclic assignment. Its multigraph had occurred in training. No other policy returned a complete instruction match including every free edge position on this subset.

The [structural test](occupancy-tree-results.md) permits a consistent renaming and a cyclic shift on each panel. The independent test assigns panels by geometry and then matches their edges. On this design, holding the initial shape-based panel assignment fixed and allowing every cyclic origin reduced the structural match level from 4 (including numerical commands) to 0 (no exact contour correspondence). Thus the panel assignment alone already precluded a full cyclic match. This observation cannot tell us which correspondence a designer would prefer. We retain the independent score.

Only 12 of 20 stitches matched geometrically. Projection corrected six initially failing seam checks without introducing another. Mean panel IoU rose from 0.565 to 0.587, while stitch F1 remained 0.600. Equality, the training mode and the predicted requests gave the same values on these measures. No method verified this design.

## Results across all 500

The table uses predicted commands on each policy's Free coordinates with a 10 mm maximum vertex displacement. Complete measures initial stitch correspondence. Verified includes independent sewing, cutting and correspondence stability checks. Joint additionally requires recovery of the intended operations and compliance with the emitted program. The last two columns measure post-projection fidelity.

| Planner | Complete | T2 | Verified | Joint | Joint gained / lost vs Base | IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 184 | 114 | 77 | 74 | 0 / 0 | .73966 | .76178 |
| Local | 183 | 113 | 76 | 73 | 0 / 1 | .73941 | .75714 |
| Shift | 184 | 110 | 76 | 73 | 0 / 1 | .74030 | .75888 |
| Global | 185 | 112 | 76 | 73 | 0 / 1 | .74077 | .76290 |
| Unary | 187 | 113 | 77 | 74 | 0 / 0 | .73868 | .76113 |

All 500 inputs produced drawings and projected outputs in each condition. Across the five policies, equality verified 65–67 and training modes verified 83–84. Under predicted commands, zero of 111 unseen contours passed independent verification in any arm. On the nested 42 novel graphs, none achieved complete initial correspondence. Global recovered three more panel multigraphs on the 111 than Base, yet gained just one complete initial assignment and no verified result there.

Keep the original planner. An informative next comparison would train the outline model to preserve the shape distinctions between panels that require different partners. To separate assignment from shape changes, retain the independent evaluator and compare against the same network with no additional loss and a control permuting the partner information. A structural improvement alone is insufficient.

## Replay

Use the [structure archive](occupancy-tree-results.md#replay), the [original drawings and verdicts](native-forest-results.md), and the variables defined in [the forest run](forest-results.md#reproduction). The draw step reads no reference verdicts. On the 16 pilot cases the Free network must regenerate the baseline geometry. Each design reuses the archived 1212 outcomes for a program identical in compiled actions, predicted operations and training modes. Each distinct alternative within that design is drawn and graded once. All five methods keep their own counts. The verification step requires the full drawing archive. Its pilot concerns scoring only.

```bash
twice scripts/draw_occupancy.py "${d[@]}" "$transfer/full/relations" "$receiver/full" "$pool/vectors_81af82e1/full" "$star"
twice scripts/verify_occupancy.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/verify_occupancy.py "$star" "$paired" "$refs" --published
```

The drawing script accepts `--replay`. In the CSV, changed counts distinct-from-Base requests or action sequences. Gains and losses compare each policy with Base under the same execution rule. Fixed and harmed count seam changes during projection. IoU and F1 are sums in parts per million. Raw leaves the coordinates untouched and has no instruction score. The shared row traces the design identified in the structural analysis. This is an exploratory check on a selected design. No sample records or drawings are distributed.

For a faster check of the saved scores and a fresh reconstruction of the shared hit, run `nice -n19 "$py" -B scripts/audit_occupancy.py "$star" "$paired" "$refs"`. This checks all 500 private score records, rebuilds the published table and redoes the raw assignment and cyclic comparison on the selected case.
