# How much of a recovered program required new geometry?

On the [two-drawing experiment](placement-results.md), 15 additional designs passed with predicted instructions compared with the training mode. **Eleven of those already met the predicted requests on the modal solution. Four required a different solution in this comparison.** The two experiments below use the same 500 development images. Neither contributes observations to the reserved primary test.

## S30. Jointly drawing similar panels

The [shape protocol](related-panel-shapes.md) holds the Direct drawing's topology, stitch addresses, curve tokens and commands fixed. We formed 2,395 disjoint pairs across 499 designs using similarity of predicted panels and support for the predicted slots and edge masks in training. The other design retained its original coordinates. We used the same neighborhood of up to 64 training pairs for each update. Separate used marginal covariance blocks, Joint also used the paired cross-covariance and Shuffled broke the correspondence before estimating that block.

| Drawing | Complete match | Also all requests correct | Also reachable | Cut failures | Mean panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 176 | 88 | 85 | 68 | .744599 | .752354 |
| Separate | 178 | 91 | 88 | 41 | .752664 | .748909 |
| Joint | 191 | 93 | 92 | 36 | .752569 | .767648 |
| Shuffled | 174 | 90 | 88 | 39 | .752698 | .746945 |

Reachability uses the linear 10 mm projection screen from each new drawing, before rematching and final nonlinear verification. Joint changes the starting drawing. Its largest vertex change from Direct was 401.346 mm in L1 distance. This precludes treating the update as bounded repair. Joint gained 21 complete matches and lost six relative to Direct (+3.00 percentage points, 95% contour-group interval +1.00 to +5.22). It gained eight reachable complete programs and lost one. It corrected 36 cut failures and introduced four. Against both marginal controls it added four reachable programs without losing any. Reachable programs on the 111 unfamiliar contours rose from one to three. All four methods returned zero on the 42 unfamiliar graphs.

**Decision.** Only one of the ten targeted assignment failures recovered under Joint. Separate restored one match without reaching the requested lengths. Both fell short of the required two assignments. We stopped before full solver evaluation. Comparing Direct's geometric assignment to its lowest-cost structurally compatible assignment identified 21 conflicting pairs. Five were selected. The other 16 met the distance and support criteria but an earlier pair had used at least one member. In seven of the ten designs no conflicting pair was selected. In two, selecting at least one such pair still left a panel mismatch. This diagnostic uses reference information and cannot select pairs at inference.

[Drawings](../reports/related_shapes.csv) · [Paired effects](../reports/related_shape_pairs.csv) · [Failures](../reports/related_shape_failures.csv) · [Pair coverage](../reports/related_shape_coverage.csv) · [Decision](../reports/related_shape_gate.csv)

## S31. Holding the commands fixed when evaluating execution

The [attribution protocol](placement-execution.md) uses the original S29 drawings, independently of S30. We fixed the selection made with predicted requests. Free supplied 430 drawings and Direct supplied 70. Each command list can be evaluated on either archived solution. The full program must pass independent geometry verification, match every reference instruction under the initial correspondence and satisfy the reported requests within 3 mm. Attaching a list changes only the last two requirements.

![Full programs and geometric verification for the four combinations of solution and command list](../paper/shape_execution.svg)

| Projection | Reported requests | T2 | Verified geometry | Correct list | Satisfies list | Verified full program |
|---|---|---:|---:|---:|---:|---:|
| Mode | Mode | 135 | 90 | 76 | 184 | 71 |
| Mode | Predicted | 135 | 90 | 92 | 166 | 82 |
| Predicted | Predicted | 146 | 89 | 92 | 222 | 86 |
| Predicted | Mode | 146 | 89 | 76 | 149 | 71 |

All four incremental successes failed both verification and the predicted requests on the modal projection, with four equality and ten ease violations in total. They came from four distinct contour groups. The gain was +0.80 percentage points (95% interval +0.19 to +1.68, 325 contour groups). Removing the strongest group left three gains. The gain was below the required five. If we first change projection while keeping the mode list, the joint count remains 71. The four cases therefore need both changes along these two paths. Independent geometry verification gained six and lost seven (−0.20 percentage points, interval −3.00 to +1.88). T2 gained 16 and lost five. The results do not establish improved geometric verification.

Selection already uses the predicted requests. On Free alone, execution improved on attachment by two, on Direct alone by four, and under selection by the mode by two. No verified full-program gains occurred on either unfamiliar subset. The comparator matters. With the predicted list attached throughout, unprojected drawings recovered one full program, equality projection 65, and mode projection 82. The evidence for improvement over equality does not imply the same improvement over the mode. A further test should use identical edits on identical starting coordinates and count both false approvals and lost valid edits, as in the [earlier permission study](program-ease-edit-results.md).

[Crossed counts](../reports/placement_execution.csv) · [Paired effects](../reports/placement_execution_pairs.csv) · [Attribution](../reports/placement_attribution.csv) · [Decision](../reports/placement_execution_gate.csv)

## Reproduction

Use the [server variables](heldout-choice-replay.md#commands-on-the-research-server) and complete [S29](placement-results.md#replication) including assignment costs and sealed blind choices. On fresh private output paths run each stage on the pilot before all 500. Only the second and third stages read evaluation references.

```bash
s=experiments/structure
twice() {
    "${cpu[@]}" "$@" --first
    "${cpu[@]}" "$@"
}
twice "$s/related_panel_shapes.py" "$star" "$paired"
twice "$s/grade_related_shapes.py" "$star" "$paired" "$refs"
twice "$s/placement_execution.py" "$star" "$paired" "$refs"
python -B -m experiments.structure.plot_shape_execution
```

For existing archives replace each `twice` with `"${cpu[@]}"` and append `--published`. Receipt columns give SHA-256 prefixes for the private completion records.

| Stage | Revision | Pilot | Full |
|---|---|---|---|
| Related panels | b888d5a2 | faa12386 | 2debfaf5 |
| Shape screening | 684d3feb | 51678a87 | 6ecdbf9f |
| Command attribution | 4aac46ba | dc315c03 | 0b9a1a5a |
