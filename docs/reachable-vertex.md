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

## Fixed correspondence diagnostic

Freeze the original paired head's correspondences across all heads. Seven designs have none. The 493 with at least one match contribute 8,748 addresses. The 153 initially complete designs contribute 2,620. Only this diagnostic conditions on coverage. It uses privileged reference rules and asks whether any solution exists under the geometry restrictions and 10 mm budget.

| Training | Feasible among 493 | Feasible among 153 | Cuttable witness among 153 | Individually blocked designs among 153 | Joint failures only among 153 |
|---|---:|---:|---:|---:|---:|
| Original paired head | 211 | 88 | 87 | 48 | 17 |
| Measured interval | 240 | 99 | 97 | 45 | 9 |
| Program interval | 249 | 100 | 97 | 40 | 13 |
| Program direct | 300 | 109 | 106 | 37 | 7 |

[Counts](../reports/vertex_feasibility_500.csv) and [paired contrasts](../reports/vertex_feasibility_paired_500.csv) show 21 gains and zero losses for direct supervision against the original head on complete designs. The observed increase is 13.73 percentage points (paired bootstrap interval 8.50 to 19.61). The particular LP witness can fail the cut check even if another solution passes it. Independent rematching and predicted rules are required to evaluate generated garments.

For two adjacent seam inequalities, combine coefficients at shared vertices and form a convex combination of the rows. For a combined inequality c + Σ wᵢ·uᵢ ≤ 0, a positive value of c − 10 Σ ‖wᵢ‖∞ certifies infeasibility under per-vertex L1 bounds. Evaluate endpoints and changes of the active absolute component. This certificate accounts for only one of the original 17 joint failures in the complete subset. Retain global panel constraints.

## Direct supervision control

Cross direct training on measured or program targets with equal, measured and program projection policies. Training uses zero slack for both direct objectives. At inference all policies share the same movement budget. Replay the original program drawing and projection before accepting a new case.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/audit_vertex_feasibility.py "$R/pred/full" "$v/pred/full" "$v/score/full" "$R/diagnostic" $flag
done
for part in pilot full; do
  flag=()
  if [[ "$part" == pilot ]]; then flag=(--small); fi
  "${py[@]}" scripts/direct_vertex_control.py train "${train[@]}" "$R/fit/$part" "$R/control/$part" "${flag[@]}"
done
for flag in --first ""; do
  "${py[@]}" scripts/direct_vertex_control.py predict "${train[@]}" "$blind" "$v/pred/full" "$R/fit/full" "$R/pred/full" "$R/control/full" "$R/control/pred" $flag
done
```

Score each drawing before projection and independently rematch the result of each policy. Compare training targets at each fixed policy, policies at each fixed training target, and the two end-to-end combinations. Count every input in the IoU and F1 means. Chamfer is conditional on valid drawings.

```bash
for flag in --first ""; do
  "${py[@]}" scripts/grade_direct_control.py "$PAIR" "$REF" "$R/control/pred" "$R/pred/full" "$v/score/full" "$R/control/grade" $flag
done
```
