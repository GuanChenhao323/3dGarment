# Can a single design value guide closure?

We replay [388 anonymous image generations](role-amount.md) on development ranks 113–500. The same action sequence, free panel predictions, edge vectors, stitch pointers, types and donor sides enter every arm. A gather amount can affect two stages. Initial closure constructs the pattern from predicted edge vectors. Projection moves each vertex at most 10 mm in L1 from that arm's own closed pattern. Displacement between initial closures is reported separately and has no such bound.

## Information and controls

The original method, a constant 1.10 and the mode of predicted amounts use only model-side information. The design hint takes the most frequent reference gather ratio after rounding half up to hundredths, choosing the smaller value on ties and 1.10 if absent. It supplies no addresses. We inject it at closure, projection or both. A negative control rotates the hint by 194 designs within the same set. An address diagnostic supplies exact amounts only where the original learned closure matched a reference gather with the correct donor. All these reference interventions are diagnostic. No arm corrects a predicted type, pairing or side.

The [registration](../reports/daily/2026-12-14.md) requires using the design hint twice to improve verification over original, shifted and projection-only, and to retain at least half the positive net gain of the address intervention. This screen guides the next development experiment.

Verification requires complete correspondence, directed errors within 3 mm, passing cut checks, stable independent rematching and a T2 pass. The model's own checks remeasure the declared operations on its solved geometry. Joint success requires verification, recovery of the entire reference rule list within tolerance and execution of the model's own operations. The fixed-map diagnostic keeps the earlier free closure's independent directions and addresses. It checks length requirements on the 122 designs with complete free correspondence. It omits cut checks and rematching.

## Results on the same designs

All rows include 17 generation rejections, 371 valid results and zero solver failures. The first three rows use only predicted information or a constant. All remaining rows use reference information.

| Input | T2 | Verified | Joint | Fixed map / 122 | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 126 | 75 | 41 | 76 | .6648 | .6713 |
| Constant | 123 | 73 | 39 | 74 | .6576 | .6630 |
| Predicted mode | 126 | 75 | 41 | 76 | .6631 | .6735 |
| Shifted hint | 109 | 62 | 31 | 63 | .6580 | .6656 |
| Closure only | 126 | 75 | 41 | 76 | .6621 | .6713 |
| Projection only | 134 | 78 | 43 | 79 | .6632 | .6708 |
| Both stages | 137 | 79 | 43 | 81 | .6627 | .6692 |
| Exact at eligible addresses | 160 | 92 | 55 | 98 | .6646 | .6677 |

The [paired contrasts](../reports/design_scalar_pairs.csv) show four verification gains without losses for the shared hint at both stages. All four remain among the 17 gains without losses with address-specific values. Thus the design hint retains only 4/17 (24%) of the net improvement. Closure alone changes no verification outcomes. Projection alone recovers three designs. The [timing interaction](../reports/design_scalar_timing.csv) is one design, or 0.26 percentage points (95% bootstrap interval 0 to 0.77). See [joint outcome counts](../reports/design_scalar_cells.csv). At both stages, 364 solutions meet their own instructions, compared with 203 when only projection receives the hint. Passing the independent test remains much rarer.

All 17 address-specific wins preserve the original correspondence and 14 also gain joint success. On [the original free map](../reports/design_scalar_trace.csv), the design hint reduces the number of violations on 87 designs and raises it on 13. Exact local values reduce violations on 93 and raise them on zero. Of the 11 designs with previously identified amount conflicts, the shared hint verifies two and local values verify nine. Both interventions fail on all six type conflicts. Neither changes the 1/76 verified designs on unseen topology. Only one unseen design has complete correspondence in each of these three arms.

There is a fidelity cost. Relative to Original, the design hint at both stages changes IoU by −.00211 (−.00352 to −.00077). The address intervention changes stitch F1 by −.00365 (−.00733 to −.00027). Stitch pointers stay fixed, but geometry can change matching. In the [full scores](../reports/design_scalar_scores.csv), the mean maximum movement between original and hinted initial closures over the full denominator is 15.789 mm. This precedes the 10 mm projection budget. The 3 mm rule check therefore cannot stand in for design preservation.

We resample paired designs 10,000 times with seed 1212 and report percentile intervals. The exact paired two-sided p-value for four wins and no losses is .125. The corresponding comparisons with local amounts against Original and against the design hint give .000015 and .000244. These exploratory comparisons omit training variability and multiplicity adjustment. The shared hint fails the registered screen. We keep local parameters and examine [which groups can share one](gather-bindings.md). The unseen-topology results point to a separate limitation in geometry and stitch generation.

## Replay

Use the five-element args array and trained checkpoints from [panel vectors](panel-vectors.md#reproduction), the original [draw and grade](role-amount.md#replay) and the [pinned controls](requests-and-coverage.md#reproduce-from-server-only-archives). Set S to a new private directory under the home directory. Run the pilot before the full set. The last stage emits only summary tables.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for mode in --first ""; do
    nice -n 19 "$PY" -B scripts/draw_design_scalar.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$S/draw" $mode
    nice -n 19 "$PY" -B scripts/grade_design_scalar.py "$PAIR" "$REF" "$Z/draw" "$Z/graded" "$X/pin" "$S/draw" "$S/grade" $mode
    nice -n 19 "$PY" -B scripts/trace_design_scalar.py "$S/grade" "$S/trace" $mode
done
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{design_scalar,design_scalar_tables}.py
```
