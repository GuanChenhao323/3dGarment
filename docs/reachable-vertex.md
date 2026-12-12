# Drawing within reach of a bounded solver

A correct graph can come with dimensions that the solver cannot reconcile. We diagnose this failure on the [factored sewing plans](port-stream.md) and change the training objective of the [paired vertex head](stitch-vertex.md).

## Privileged diagnostic

We consider all 236 of 500 generated designs whose directed sewing graph agrees after collapsing consecutive unstitched edges. For 142 exact matches we preserve every edge. For 94 additional cases we preserve the collapsed runs. For each connected component we enumerate all oriented correspondences, transfer reference declarations and use a component assignment to minimize the number of individually infeasible seams. We separately check for any assignment with a feasible shared-vertex solution. Sewn chords retain their direction and curve shape, while free straight edges can turn. The budget is 10 mm per point in L1 and the tolerance is 3 mm. Reference geometry and instructions enter only this diagnostic.

| Structural agreement | Designs | Blocked on individual seams | Blocked jointly | Feasible | Witness also passes cut |
|---|---:|---:|---:|---:|---:|
| Exact | 142 | 60 | 12 | 70 | 69 |
| Collapsed only | 94 | 36 | 8 | 50 | 50 |
| Combined | 236 | 96 | 20 | 120 | 119 |
| Unseen subset of combined | 10 | 7 | 2 | 1 | 1 |

In the [diagnostic table](../reports/port_stream_reach_236.csv), chosen feasibility uses minimum contour cost. The three clean columns evaluate existing drawings with those transferred instructions. They do not contribute to ordinary verification. Feasibility concerns the stated solver model. The cut column checks a particular minimum-radius witness, so its failure does not exclude other cuttable solutions.

The sole unseen exact match had 61 stitches. The ordinary geometry matcher assigned 52. The original drawing had 35 violations on these addresses and program projection reduced them to 21. Even granting a choice of all structurally consistent assignments, every assignment had at least 11 individually unreachable stitches. This separates assignment error from an obstacle in the drawing itself.

## Training objective

On the frozen prefix generator we change only the objective of the paired vertex head. Every head uses the same image, generated action history, neighboring edges and opposite endpoints. During training we use the original training actions and the frozen decoder's curve classes and control offsets. For a chord of L1 span D and curve length L, uniform scaling by s changes the chord by |s − 1|D. If both endpoints move by at most B in L1 then |s − 1|D ≤ 2B. The relaxed length interval is therefore [max(0, L − 2BL/D), L + 2BL/D]. Ignoring interior motion and shared vertices enlarges the feasible set. This bounds what can be corrected and cannot certify joint feasibility.

For ordered long-side interval [a₋, a₊] and short-side interval [b₋, b₊], use the maximum of zero and the following two terms before applying the 3 mm tolerance.

| Declaration | Long side too long | Short side too long |
|---|---|---|
| Equality | a₋ − b₊ | b₋ − a₊ |
| Ease with upper fraction e | a₋ / (1 + e) − b₊ | b₋ − a₊ |
| Gather with ratio r | a₋ / r − b₊ | b₋ − a₊ / r |

During training we evaluate lines and circular arcs analytically and Béziers with 12-point Gauss–Legendre quadrature. We floor D at 0.000001 mm and stop gradients through the interval half-width. The approximate quadrature and floor make this a training surrogate. The independent evaluator uses the existing curve implementation. We subtract 3 mm, clamp at zero, normalize by 120 mm, and add 0.25 times the mean smooth L1 penalty with transition 0.1 to the original position loss.

The paired control uses only position loss. Measured and program heads use B = 10 with the two training label sources. Direct uses the same program labels with B = 0 during training. All arms receive identical frozen predicted gather codes at inference, equality on all remaining stitches, and the same 10 mm solver allowance. We retain all failures. The fixed-address residual comparison uses only designs valid in every arm. Independent verification recomputes each drawing's initial assignments before projection and rematches afterward.

## Reproduction

Start with the [count](remaining-counts.md#reproduction), [vertex](stitch-vertex.md) and [factored](port-stream.md#reproduction) experiments. Set PORT to the private root of the factored study and R to a new private output directory. Use the vertex study arrays and its saved full results.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/audit_port_reach.py "$PAIR" "$PORT/draw" "$PORT/score/full" "$v/pred/full" "$v/solve" "$R/reach" $flag
done
for part in pilot full; do
  flag=()
  if [[ "$part" == pilot ]]; then flag=(--small); fi
  "${py[@]}" scripts/train_reachable_vertex.py "${train[@]}" "$R/fit/$part" "${flag[@]}"
  args=("${train[@]}" "$blind" "$v/fit/full" "$v/pred/full" "$v/solve" "$R/fit/$part" "$R/pred/$part")
  "${py[@]}" scripts/predict_reachable_vertex.py "${args[@]}" --first
  if [[ "$part" == full ]]; then "${py[@]}" scripts/predict_reachable_vertex.py "${args[@]}"; fi
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_reachable_vertex.py "$PAIR" "$REF" "$R/pred/full" "$v/pred/full" "$v/score/full" "$v/grade/full" "$R/grade" $flag
done
```
