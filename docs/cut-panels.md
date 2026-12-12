# Can a second geometry head rescue cut failures?

We froze the [two equal-width vertex decoders](stitch-vertex.md#same-width-vertex-control-after-projection), their generated stitch addresses, relation predictions and three projection policies. Each decoder has its own original drawing. A 10 mm bound relative to that drawing does not guarantee the same bound relative to the other decoder.

We intervene only if the paired solution fails the panel cut check T1. Whole fallback takes the projected local drawing when it passes. Closure starts with all failed panels. For each passing predicted seam, if switching just one endpoint's panel pushes the residual above 3 mm, switching that panel requires switching its partner. We propagate these implications. If a required panel fails locally or two required substitutions together break a protected seam, the choice is infeasible. A seam within a single panel only permits switching neither or both endpoints. Every feasible set must contain the closure by induction, so no larger set can repair these conflicts. Otherwise the closure itself is the unique minimum. Bounded closure also demands a 10 mm L1 certificate relative to the original paired drawing. It uses the convex hull of line or Bézier control displacements and declines arc substitutions.

Choices are sealed before reference scoring. We keep the initial paired reference assignments for all arms and independently rematch changed outputs. The vertex column checks only vertex motion relative to the original paired geometry. All results below use program projection on 500 development designs.

| Choice | Drawings changed | Panels replaced | T1 failures | Predicted passes lost | Reference errors fixed / introduced | T2 | Verified | Outside at vertices |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Paired | 0 | 0 | 77 | 0 | 0 / 0 | 120 | 75 | 0 |
| Whole | 19 | 271 | 58 | 88 | 25 / 35 | 119 | 75 | 19 |
| Closure | 6 | 20 | 71 | 0 | 8 / 0 | 120 | 75 | 6 |
| Bounded | 0 | 0 | 77 | 0 | 0 / 0 | 120 | 75 | 0 |

Even before these choices, only seven of the 77 failures had complete initial correspondence and only one also passed the directed seam check. Of 58 designs failing with both decoders, 53 had a common failing panel. Spikes and self-intersections affected 56 and 55 designs respectively and can co-occur. Under the common budget only the equality policy admitted any substitution (one design). None of the three policies gained a verified design. We retain paired geometry and prioritize structural coverage. This test cannot rule out continuous local repairs.

See [totals](../reports/cut_panels_500.csv), [paired comparisons](../reports/cut_panels_paired_500.csv) and [failure categories](../reports/cut_panels_reasons_500.csv). Here repaired and harmed count changes relative to projected paired geometry. In the earlier projection table harmed was measured relative to the unprojected drawing. The new subset denotes failures unique to paired geometry. Overlap counts designs with at least one shared failed panel.

After the local control and full rematches, run the pilot followed by the complete cohort.

```bash
for flag in --first ""; do
  inputs=("$v/pred/full" "$v/solve" "$v/local/solve" "$v/cut")
  "${py[@]}" scripts/choose_cut_panels.py "${inputs[@]}" $flag
  "${py[@]}" scripts/score_cut_panels.py "${inputs[@]}" "$PAIR" "$REF" "$v/score/full" "$v/grade/full" "$v/local_rematch/contrast" "$v/cut_score" $flag
done
```
