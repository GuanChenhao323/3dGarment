# Shared contours expose a gap between request recovery and verification

With the same image, connections and continuous starting coordinates, program supervision improved joint success over measured labels by 30 designs out of 500. A training mode using the same program source came within four designs. The learned reader did not meet the [replacement criteria](role-drawing.md).

![Shared drawing outcomes and paired gains](../paper/role_execution.svg)

## Whole-design outcomes

| Method | T2 | Complete and T2 | Verified | Full requests | Own requests satisfied | Joint success | IoU | Stitch F1 | Chamfer mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 0 | 0 | 0 | 41 | 0 | 0 | .7417 | .7629 | 17.963 |
| Equal | 105 | 71 | 67 | 41 | 132 | 35 | .7373 | .7660 | 17.604 |
| Separate | 126 | 91 | 87 | 59 | 158 | 51 | .7394 | .7677 | 16.938 |
| Mode | 113 | 89 | 86 | 91 | 140 | 75 | .7391 | .7703 | 16.973 |
| Shift | 109 | 83 | 78 | 89 | 131 | 74 | .7315 | .7638 | 17.545 |
| Measured | 94 | 72 | 69 | 59 | 152 | 49 | .7372 | .7658 | 16.847 |
| Program | 120 | 90 | 84 | 98 | 155 | 79 | .7331 | .7643 | 16.838 |

All counts use 500 designs. The distinction between columns matters. Separate passed verification on 87 garments, more than any other policy. Only 51 also recovered and satisfied the intended instructions. Program reached 79 joint successes, but verified three fewer designs overall. Program repaired 4,667 previously failing matched seams while introducing 76 new violations, compared with 4,534 and 108 for Measured. These seam totals omit rejected assignments. No generated output exceeded 10 mm of vertex displacement.

| Program compared with | Joint gains | Losses | Change in points | 95% by design | 95% by contour |
|---|---:|---:|---:|---:|---:|
| Measured | 30 | 0 | +6.0 | +4.0 to +8.2 | +3.02 to +9.55 |
| Mode | 4 | 0 | +0.8 | +0.2 to +1.6 | 0 to +1.78 |
| Shift | 6 | 1 | +1.0 | 0 to +2.01 | 0 to +2.27 |
| Separate | 30 | 2 | +5.6 | +3.6 to +7.8 | +3.27 to +8.33 |
| Equal | 44 | 0 | +8.8 | +6.4 to +11.4 | +4.74 to +14.14 |

Program also improved independent verification against Measured by 18 gains and three losses (+3.0 points, paired design interval +1.2 to +4.8). Against Mode it gained four and lost six. Against Separate it gained four and lost seven. Intervals use seed 1212 and 10,000 bootstrap draws, with 325 contour groups. The same development inputs informed the choice to run this experiment. The comparison does not include training-seed uncertainty.

[All scores](../reports/role_draw_scores.csv) · [Paired effects](../reports/role_draw_pairs.csv) · [Decision](../reports/role_draw_decision.csv)

## Where the additional successes came from

The [earlier comparison](boundary-role-results.md) matched names and indices. Geometric scoring can match different addresses or leave the predicted stitch without a partner. Of the 24 named advantages of Program over Measured, 12 translated to additional joint successes, six lacked a complete geometric correspondence, five failed an emitted request and one failed the remaining independent checks. The other 18 joint gains came from cases where neither reader recovered a full set using names. Of seven named gains over Mode, three survived. Two had incomplete correspondence and two failed execution. The fourth joint gain over Mode came from a design where neither passed by name.

Only 181 initial drawings matched the entire reference stitching by geometry. Of those, Program missed at least one instruction on 83, then failed to execute its own instructions on 16 of the remaining 98. Three more failed verification. The other 319 designs include five rejected Program assignments and 314 accepted with incomplete correspondence. No solver failure occurred. These are first failures in a specified order, not mutually exclusive physical causes.

Among 111 training-unseen contour graphs, seven raw drawings had complete geometric correspondence. Program reached one joint success, matching Mode and Shift. On 42 novel panel multigraphs, **none** of the raw drawings had complete correspondence. All policies therefore scored zero joint successes there. A correct graph count alone cannot establish the claimed freedom of design.

[Failure accounting](../reports/role_flow_stages.csv) · [Named and geometric outcomes](../reports/role_flow_cross.csv)

## Shared drawings

The [reader screen](boundary-role-results.md) referred to named addresses. Here we used actual geometric correspondence. A frozen structure-only image model chose the optional panels, occupied edges and connections. The frozen [Free vector decoder](panel-vectors.md) drew each of the 500 development designs. We reused 305 Free drawings where the same image and entire anonymous action stream occurred in the previous Joint, Conditional or Half experiment. The remaining 195 were new. Replaying the nine eligible pilot drawings agreed exactly with their saved outputs. All 500 drawings were accepted.

We stored one common pre-solve drawing, the rules, the response to each distinct set of operations, and the results of geometric reassessment. Identical rules on the same drawing share a solution. Including the replayed predictions, the full archive required 1,783 new distinct request solves after deduplication and cache hits. Each method could move a vertex by at most 10 mm in L1 distance. None could change connectivity. Only after sealing these predictions did scoring receive the independent references for this stage.

- **Raw** leaves the Free coordinates unchanged. The diagnostic for agreement with its own requests uses equality.
- **Equal** executes equality throughout. **Separate** is the existing learned image and geometry reader. **Mode** applies the most frequent training operation vector for each selected bundle, using program labels.
- **Program** and **Measured** use the same local role agreement constraint on fixed Latent plans. **Shift** uses Program with role evidence from another image while preserving the original plan and drawing. The five infeasible assignments for Program and Shift, and two for Measured, each score zero on successes, IoU and F1. They stay in the denominator. Chamfer distance is reported over valid outputs only.

The independent evaluator first matches the raw drawing to the target by geometry. It checks operation type, side and amount on these pairs. It also checks the final drawing after a new assignment, including cutting failures, T2 and the stability of correspondence. Verification requires complete matching, independent directed agreement, valid cutting, stable reassessment and T2. **Joint success** additionally requires recovering every reference instruction within tolerance and satisfying the emitted program. The [protocol](role-drawing.md) and [transition analysis](role-execution-flow.md) use paired designs throughout.

## What the fidelity difference measures

Program missed the allowed .005 margin for IoU against Separate, with an all-design change of −.006345. Stitch F1 changed by −.003423. A [post hoc decomposition](../reports/role_fidelity_parts.csv) isolates the contribution of the five cases where Program had no compatible assignment. With zero imputation these cases contributed −.006368 to the 500-design IoU difference. On the 495 shared outputs the average difference was +.000023 (95% paired design interval −.000971 to +.000996). These results describe the cost of rejection under the registered rule. We cannot observe geometric performance for the missing assignments. The common-output comparison does not replace the original one.

## Decision

Keep the measured reader, the program mode and Separate as distinct controls. This experiment supports using program supervision over measured labels for the tested role reader on fixed image-generated structures. It does not support replacing the existing pipeline. The difference in joint success against Mode includes zero under grouped resampling. Verification and IoU also miss the predefined requirements against Separate. The first priority for novel designs is the absence of complete matches before projection. On familiar designs, the four additional successes relative to Mode call for testing whether the image can identify continuous amounts beyond the training median. This experiment used local choices drawn from training, one seed and reused development images. It does not estimate generalization beyond the component library or replace the reserved T2 comparison.

## Replay

Use the private directories and one-thread environment in the [structure experiment](boundary-role-results.md#replay), including the completed conditional drawings and neutral Joint run. Use the first two paired commands on fresh outputs. Existing archives support the published checks. The execution check repeats all 16 pilot evaluations and checks every remaining case against its recorded parent digests, rebuilds summaries and verifies the published bytes. The transition check recomputes all 500 rows from the two sealed evaluations. See the [dated receipts](../reports/daily/2026-12-19.md).

```bash
trans="$v/plain_fb1ddfe/transfer_e1629c4"
rcv="$trans/vertex_d795ce8/receiver_7aedf34"
vectors="$rcv/inverse_4ea3e58/prefix_7cc0a1b6/address_855d7633/plan_9a7eafd1/check_78a3613/order_89582e3/assign_d5dd1276/parts_1e4b200b/blind_c33a0efc/verify_41557e29/pool_8aca902a/vectors_81af82e1"
twice scripts/draw_role_pool.py "${d[@]}" "$trans/full/relations" "$rcv/full" "$vectors/full" "$vectors/signed_a9dc136e/full" "$star"
twice scripts/verify_role_draw.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/trace_role_execution.py "$star"
"${cpu[@]}" scripts/verify_role_draw.py "$star" "$paired" "$refs" --published
"${cpu[@]}" scripts/trace_role_execution.py "$star" --published
"${cpu[@]}" scripts/role_fidelity.py "$star"
"${cpu[@]}" scripts/role_fidelity.py "$star" --published
"${cpu[@]}" scripts/plot_role_execution.py
```
