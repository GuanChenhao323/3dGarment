# Do predicted gather instructions control the drawing?

The [image experiment](edge-messages.md) uses the same predicted graph for each drawing model. We examine two different interventions. The first replaces all directed messages before drawing. The second changes one number in one message. In both tests the image, network weights, predicted stitch list and port ordering remain fixed.

## Removing messages

Muted uses the Program weights and the original predicted requests. It replaces the drawing input at every stitch with the equality marker. We require a separate unmodified forward pass to reproduce the original coordinates, curve types and instructions exactly. Of 388 designs, 43 have identical drawings with and without the messages. We also trained Auxiliary with the same losses and procedural supervision as Program but a constant equality marker throughout training. This control addresses the distribution shift introduced by muting a trained network. Its pilot trainer first reproduced every parameter and both epochs of the original Program pilot.

Both interventions preserve the initial [address counts](../reports/bundles_messages_counts.csv). To measure response before solving we compare the fixed Program instructions to the corresponding pair of curves using the directed 3 mm tolerance. The [counts](../reports/bundles_response_scores.csv) are about the model's own requests. They cannot establish agreement with independent construction labels.

| Predicted relation | Requests | Muted passes | Program passes | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal | 8,051 | 2,178 | 2,222 | 437 | 393 |
| Ease | 689 | 182 | 253 | 151 | 80 |
| Gather | 2,095 | 138 | 279 | 254 | 113 |
| All | 10,835 | 2,498 | 2,754 | 842 | 586 |

Messages raised the passing count on 177 designs and lowered it on 90. The mean change was +0.66 seams per design (95% [paired interval](../reports/bundles_response_pairs.csv) +0.46 to +0.86). An equal seam can change even though its own message stays constant because the decoder also aggregates neighboring edge features.

## Changing one amount

We select the first predicted gather in output stitch order on each design. There are 276 such designs. The 112 designs without a predicted gather stay in the coverage denominator. We add log(1.05) at both ports of the selected seam, after the hard role decision. This preserves the supply side and every other message. We measure the change in log(D/R) divided by log(1.05), where D and R are the actual donor and receiver arc lengths. A response of one reproduces the requested proportional increase. A response of zero leaves the ratio unchanged.

The [neural redraw](../reports/bundles_amount_edit_scores.csv) increased the ratio on 207 drawings and decreased it on 66, with three remaining within a relative change of 0.0001. Only 19 reached half the requested log change. The median response of 0.0472 corresponds to about a 0.23% ratio increase for a 5% request. Among 42 targets initially within tolerance, 29 would fail if the number changed and the drawing stayed fixed. Redrawing recovered one of those 29. Eighteen previously passing non-target requests failed across all redraws.

## Executing the edit

We separately start from the Program drawing after its initial projection. The parent receives a new 10 mm per-vertex L1 budget for one edit. This budget applies equally to two runs of the same geometric solver. Repeat uses the original requests. Edit increases the same gather ratio by 5%. We score both against the changed target and include an unchanged-parent control. This isolates the effect of editing an instruction from the effect of a second optimization. No additional edit budget enters the original generation comparison.

| Target set on the projected parent | Designs | No movement | Repeat | Edit |
| --- | ---: | ---: | ---: | ---: |
| First predicted gather | 276 | 37 | 42 | 240 |
| Previously satisfied, newly outside tolerance | 178 | 0 | 1 | 175 |

For the [model's own changed request](../reports/bundles_execute_edit_scores.csv), Edit gained 198 designs over Repeat and lost none. Only 131 designs satisfied all of their own updated requests. Both methods had 64 designs with a cut failure. The neural redraw starts from a different geometry, so the two tables cannot estimate a paired effect of neural drawing versus projection.

## Does the change agree with the independent target?

We assign the initial Program drawing to the reference with the original geometric evaluator. We then rematch the projected parent. Of 276 selected stitches, 92 had no reference counterpart, 23 were a different type, 10 had the opposite donor and 17 changed correspondence on the parent. This leaves 134 stable targets with the correct type and donor. The [counts](../reports/bundles_audit_edit_counts.csv) retain all 388 inputs.

For each stable target, we multiply the reference ratio by 1.05 independently of the model. An output must preserve that correspondence after another geometric rematch and satisfy the changed reference within 3 mm. We classify the initial predicted amount with the reference receiver and the [original tolerance](rule-recovery.md). A newly failing target was within 3 mm of its reference on the parent and outside tolerance under the changed reference before any movement.

| Eligibility on the parent | Designs | Repeat passes | Edit passes | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stable target | 134 | 13 | 51 | 45 | 7 |
| Also correct initial amount | 58 | 6 | 51 | 45 | 0 |
| Stable target, newly failing | 46 | 0 | 41 | 41 | 0 |
| Also correct initial amount | 44 | 0 | 41 | 41 | 0 |
| Also complete and stable initial pairing | 26 | 0 | 26 | 26 | 0 |

The [paired audit](../reports/bundles_audit_edit_scores.csv) estimates an improvement of 28.36 percentage points on the 134 stable targets (95% interval 18.66 to 38.06). All seven losses occurred among the 76 targets with an inaccurate initial amount. Multiplying an incorrect value by the requested factor preserves the relative parameter error. The intervals condition on the selected subset. The 41 recovered targets account for 41 of 388 prompts under this address selection rule. This ratio describes coverage and recovery together.

On the last row, 13 edited designs retained complete correspondence, met every independent directed residual and had no cut failure. This is a separate geometry diagnostic without the original T2 check. It cannot replace the whole-design verification endpoint. On 34 new panel multigraphs, 11 selected targets were stable and three passed after the edit. None met the whole-design geometry diagnostic.

## Where does the edit survive?

We chose the lowest rank with a stable and complete parent assignment, a correct initial request and a newly failing target under the independent edit. These conditions depend on the parent and requested change. No edited output enters selection. Rank 116 is the first of 26 eligible designs. The [export and simulation audit](../reports/bundles_trace_edit_scores.csv) compares the same design before movement, after a second projection with unchanged instructions and after projection with the changed instruction.

| Shape | Curve residual | DXF sew-line residual | Rest-mesh residual |
| --- | ---: | ---: | ---: |
| Parent | 6.092 mm | 6.095 mm | 6.114 mm |
| Repeat | 6.092 mm | 6.095 mm | 6.114 mm |
| Edit | 2.695 mm | 2.696 mm | 2.717 mm |

Each column uses the **updated reference** ratio. The DXF reader measures layer 14 using the compiled edge boundaries. All three exports passed the line round trip and independent file audit. The XPBD mesher receives the original pattern separately. We checked the sampled rest length at the same address. The 3 mm decision survived both discretizations in this case.

We used generated placement, a procedural body, cotton, 25 mm target edge spacing, 240 frames on CPU and the same solver configuration throughout. Nonadjacent intersection counts exclude triangles sharing a vertex after virtual sewing. The native parent and edited meshes have different triangulations. To separate this effect, we [crossed the shapes and triangulations](../reports/bundles_transport_edit_scores.csv). Each boundary vertex keeps its edge and normalized arc-length location. Interior displacements minimize the sum of squared displacement differences over mesh edges with fixed boundary displacements. We checked face orientation, panel area and stitch pairs, and recomputed placement, rest lengths, masses and constraints. A native replay must reproduce the archived rest positions, faces, seam pairs and initial placement.

| Fixed triangulation | Parent final intersections | Edited final intersections | Parent mean target gap | Edited mean target gap |
| --- | ---: | ---: | ---: | ---: |
| Parent, 1,250 vertices | 8 | 23 | .541 mm | .431 mm |
| Edited, 1,244 vertices | 20 | 0 | .570 mm | .532 mm |

The direction of the change in final intersections reverses between triangulations. All four runs reached the static criterion and had no vertices inside the body at the final snapshot. The edited shape reduced the target seam gap in both comparisons. Neither a smaller target gap nor the native mesh comparison establishes a reliable reduction in cloth self-intersection. This one-design test is a sensitivity check and cannot estimate a population effect.

## Reproduction

Use the paths, CPU environment and three-model results of the [drawing study](edge-messages.md#reproduction). Run from the repository root with the same B directory and unused paths for new outputs. The final reference comparison of drawing controls needs both complete score archives. The first gather edit and its independent audit use the generated drawings and the original references without access to the primary score table.

```bash
twice() {
    local script="$1"
    shift
    nice -n 19 python -B "scripts/$script.py" "$@" --first
    nice -n 19 python -B "scripts/$script.py" "$@"
}
twice train_auxiliary_messages "${Roots[@]}" "$Pair" "$B" "$B/auxiliary"
twice draw_auxiliary_messages "${Roots[@]}" "$B" "$B/auxiliary_draw"
twice summarize_message_controls "$B" "$B/message_response" --blind
twice grade_auxiliary_messages "$Pair" "$Ref" "$B" "$B/auxiliary_scores"
twice summarize_message_controls "$B" "$B/message_pairs"
twice edit_message_amount "${Roots[@]}" "$B" "$B/amount_edit"
twice execute_message_edit "$B" "$B/execute_edit"
twice audit_message_edit "$Pair" "$Ref" "$B" "$B/audit_edit"
twice trace_message_edit "$B" "$B/trace_edit"
twice transport_message_edit "$B" "$B/transport_edit"
python -B -m pytest -q -p no:cacheprovider tests/test_{auxiliary_messages,message_edit,message_edit_tables}.py
```
