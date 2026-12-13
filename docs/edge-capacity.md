# Can new stitch partners recover a generated design?

We separate a diagnostic with reference access from an image-only prediction experiment. Both use the same 500 development inputs, including 111 target topologies unseen in training. A topology absent from training may still come from the component library.

## Fix the closed contours and grant the target connections

Use the [Equal and Separate starts](closure-cross.md), before final projection. Allow a new stitch count, new occupied edges and new partners. Each edge may be used once. The [audit](../scripts/audit_edge_capacity.py) attributes a drawing to its first obstacle in the following order.

1. Even allowing arbitrary panel correspondence, there must be enough generated panels to host every sewn target panel. Ignore unused target panels for this test.
2. Sort generated edge counts and target sewn endpoint counts separately in descending order. Pair the largest with the largest and sum the positive deficits. This minimizes the deficit because swapping two crossed assignments cannot increase it. Count both ends of self-seams. Even this relaxation leaves 243 missing edge slots across 36 designs, including seven designs short by one. A split creates capacity but need not create a usable match.
3. Restore the original independent panel assignment. Check for missing panels or insufficient capacity there, then require an actual edge match for every target endpoint. At these stages a different assignment might help.
4. If every endpoint is available, compare the stitch count, occupied edges, then unordered links. Complete here ignores flip and checks correspondence before solving. The separate exact graph test below includes flip.

[Exclusive counts per start](../reports/edge_capacity.csv) are marginal totals. Matching counts need not identify the same designs.

| First obstacle or outcome | Equal | Separate | Unseen Equal | Unseen Separate |
|---|---:|---:|---:|---:|
| Generation failed | 15 | 15 | 11 | 11 |
| Too few panels | 87 | 87 | 39 | 39 |
| Too few edge slots | 36 | 36 | 22 | 22 |
| Panel assignment | 46 | 45 | 16 | 16 |
| Edge assignment | 53 | 53 | 12 | 12 |
| Change stitch count | 28 | 27 | 5 | 5 |
| Change occupied edges | 16 | 14 | 1 | 1 |
| Change only partners | 36 | 40 | 1 | 1 |
| Already complete | 183 | 183 | 4 | 4 |

For the 80 and 81 newly coverable drawings we install the reference links and directed declarations on the matched edges. We minimize the maximum per-vertex L1 movement under the [linear closure model](closure-cross.md#exchange-the-final-instructions) with 3 mm tolerance, including curve supports. Seven and fourteen respectively fit within 10 mm. Their witnesses pass cutting. We do not infer stable rematching from this. Of the 183 already complete drawings per start, 124 and 143 fit, with 121 and 139 passing cutting.

Neither start gains a single feasible unseen drawing under these assumptions. Yet the [per-seam breakdown](../reports/edge_availability.csv) shows many opportunities to change individual links. In the 100 valid unseen Separate drawings, 1,008 target seams have both endpoints occupied by wrong partners. Another 135 have at least one idle endpoint. The other missing links lack a panel or edge match. Rejects remain in design counts but contribute no drawn seams to this breakdown.

![Unseen targets by first obstacle and by reference seam](../paper/edge_capacity.svg)

## Select a whole candidate without reference access

The [selector](../scripts/select_beam_medoid.py) reads only the Plain image beam, up to eight completions. Mean selects the highest average log probability per action. Pair and Neighbor choose the path with the highest average multiset Dice score against the other paths. For each comparison the numerator is twice the sum of the minimum counts and the denominator is the total size of the two bags. Each path votes once, even when structures repeat. Ties use Mean then beam order. Empty beams remain rejected.

Pair records cyclic occupancy from both sides of each stitch, orientation, self-connection and local continuity. Neighbor adds context at the other ends of adjacent seams. We canonicalize exchange of sides. These descriptors only select complete paths. They neither splice panels nor use target geometry.

The [structural grader](../scripts/score_beam_medoid.py) first requires correct panel and seam counts, then incidence including isolated panels, cyclic sewn order, orientation, free edge runs and finally every free subdivision. Geometry is excluded. The [paired counts](../reports/beam_medoid_structure.csv) show how strictness changes the conclusion.

| Selection | Changed | Oriented | Exact | Unseen changed | Unseen oriented | Unseen exact |
|---|---:|---:|---:|---:|---:|---:|
| Mean | 0 | 267 | 183 | 0 | 7 | 2 |
| Pair | 195 | 260 | 148 | 56 | 10 | 1 |
| Neighbor | 188 | 268 | 153 | 51 | 11 | 1 |

Neighbor gains 19 oriented matches and loses 18. It gains 14 exact structures and loses 44. Its unseen oriented gain of five against one loss triggers the [registered follow-up](../reports/daily/2026-12-14.md). We [redraw](../scripts/draw_beam_medoid.py) the changed paths with frozen Separate weights and retain the original outputs elsewhere. Each path gets its own closure and 10 mm projection budget. The [grader](../scripts/grade_beam_medoid.py) independently matches each start and rematches after solving. Mean replays SS. The comparison changes the entire generated path, including the geometry on which relation prediction operates.

## Effects on generated patterns

[Independent scores](../reports/beam_medoid_scores.csv) retain every rejection. Complete uses the initial geometric match. Verification includes directed residuals, cutting and stable rematching. Exact verified additionally requires the full reference contour graph. T2 scores generated seams including the equality fallback for unmatched output.

| Inputs and selection | Complete | Verified | Exact verified | T2 | IoU | Pair F1 | Nonmodal hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| All Mean | 183 | 111 | 78 | 179 | .701204 | .712701 | 157 |
| All Neighbor | 173 | 105 | 55 | 169 | .704087 | .701750 | 126 |
| Unseen Mean | 4 | 4 | 1 | 13 | .549958 | .488891 | 39 |
| Unseen Neighbor | 4 | 4 | 0 | 12 | .567191 | .461554 | 23 |

[Paired design differences](../reports/beam_medoid_contrasts.csv) show five verification gains and eleven losses overall, a change of −1.2 percentage points (95% paired bootstrap interval −2.8 to +0.4). Exact verification loses 23 with no gains. The unseen group exchanges one verification for another. Its IoU rises by .0172 (.0046 to .0316) while pair F1 falls by .0273 (change −.0562 to −.0010). Intervals use 10,000 resamples of designs with seed 1212. They describe development results conditional on the observed fits and follow-up decision.

The [reference stitch ledger](../reports/beam_medoid_moves.csv) includes 14,266 reference links across all 500 inputs, including those with no successful output. We intersect the initial matched reference keys between methods, then evaluate directed residuals on their respective solved drawings. Of 8,411 shared keys, 17 move inside 3 mm and nine move outside. But 604 previously matched keys disappear while only 430 appear. This makes a reduction in the total number over tolerance hard to interpret in isolation. A nonmodal hit requires an identified gather away from 1.1, the correct donor and a residual within 3 mm. Across all keys we lose 37 such hits and gain six, including 18 losses and two gains on unseen designs. Keep Mean. A subsequent generator comparison should check whether it supplies missing panels and edges while retaining local instructions.

## Replay

Use the [closure replay](closure-cross.md#replay) including the [connected graph audit](connected-panels.md#replay) and choose a fresh directory W in the server home. The selector and drawing script have no reference input. The other three commands use reference access for diagnosis or scoring. Run each pilot before its full pass. Keep the per-input records, model files and manifests on the server.

```bash
set -euo pipefail
run_both scripts/audit_edge_capacity.py "$PAIR" "$REF" "$G/draw" "$F/draw" "$U/grade" "$W/limits"
run_both scripts/select_beam_medoid.py "$P" "$W/blind"
run_both scripts/score_beam_medoid.py "$PAIR" "$REF" "$P" "$Z/base" "$W/blind" "$W/structure"
run_both scripts/draw_beam_medoid.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$P" "$W/blind" "$F/draw" "$H/draw" "$W/draw"
run_both scripts/grade_beam_medoid.py "$PAIR" "$REF" "$F/draw" "$U/grade" "$W/structure" "$W/draw" "$W/grade"
cmp reports/edge_capacity.csv "$W/limits/all/capacity.csv"
cmp reports/edge_availability.csv "$W/limits/all/composition.csv"
cmp reports/beam_medoid_structure.csv "$W/structure/all/moves.csv"
for k in scores moves contrasts; do
    cmp "reports/beam_medoid_$k.csv" "$W/grade/all/$k.csv"
done
python -B -m pytest -q -p no:cacheprovider tests/test_edge_capacity.py tests/test_beam_medoid.py tests/test_edge_capacity_tables.py
python -B scripts/plot_edge_capacity.py
```
