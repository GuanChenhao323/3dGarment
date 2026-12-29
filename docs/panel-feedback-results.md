# S278–279. Extra panel context improves average fidelity without recovering a new graph

[Plan](panel-feedback.md) · [Scores](../reports/panel_feedback_scores.csv) · [Paired changes](../reports/panel_feedback_changes.csv) · [Decision](../reports/panel_feedback_gate.csv) · [Reproduction](panel-feedback-replay.md)

Both corrections raised mean stitch F1 by about .018 on autonomous generation. Neither retained the one complete initial assignment of the original generator. Both failed the registered decision rule. Keep Coupled as the comparison model. The 500-image expansion was conditional on this screen.

## What changed at generation time

Each head learned displacements in units of the panel's vertex width and height. Differences of adjacent displacements adjusted the initial edge vectors before the same allocation and closure. Local saw its own pooled panel features. Neighbor replaced a repeated copy of these features with the mean of the panels across sewn edges. Both retained the same edge-level pairing and relation context and the same 14,786 trainable parameters. The image planner, initial Coupled weights, curve classes, control parameters and placements remained fixed. The supplied condition receives the true structure and declarations. The autonomous condition uses Height's own plan and image requests.

All rows cover the same 42 development designs with training-unseen panel multigraphs. Complete assignment is measured before projection. The other columns are after solving. A dash indicates that the generated layout has no guaranteed reference addresses.

| Input | Correction | Complete | Intended lengths | Also cut | Cut failures | T2 | Joint | IoU | Stitch F1 | Chamfer (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Autonomous | None | 1 | — | — | 25 | 0 | 0 | .65208 | .53576 | 20.71 |
| Autonomous | Local | 0 | — | — | 26 | 0 | 0 | .65350 | .55378 | 20.66 |
| Autonomous | Neighbor | 0 | — | — | 25 | 0 | 0 | .65391 | .55377 | 20.65 |
| Supplied | None | 5 | 36 | 17 | 25 | 7 | 3 | .70748 | .75567 | 18.03 |
| Supplied | Local | 5 | 36 | 17 | 25 | 7 | 4 | .70968 | .75885 | 17.71 |
| Supplied | Neighbor | 6 | 36 | 17 | 25 | 9 | 4 | .71066 | .76441 | 17.48 |

The two corrections under supplied plans retained the three original joint passes. Each gained one different design. Neighbor gained one and lost one relative to Local. All three methods passed the same 17 on the combined fixed-address and cut check. There were no rejections or solver failures. The new methods improved some geometry averages, yet neither increased the number of autonomous complete programs. The extra message alone has no demonstrated joint benefit.

## Which part of matching changed?

In a [post hoc replay](feedback-trace.md), we crossed the initial panel assignment with the coordinates used to match edges inside the assigned panels. Counts below are comparisons with complete correspondence, from [the crossed results](../reports/feedback_map_trace.csv). For the two autonomous losses both corrections are compared to the same original design. The two gains are on distinct supplied designs.

| Event | Original map and edges | Original map, new edges | New map, original edges | New map and edges |
|---|---:|---:|---:|---:|
| Lost autonomous assignment | 2/2 | 2/2 | 0/2 | 0/2 |
| Gained supplied joint pass | 0/2 | 0/2 | 2/2 | 2/2 |

In each comparison two panels exchanged partners in the panel assignment. Replacing the panel map sufficed to switch the correspondence outcome. The lost autonomous match already had an incorrect program, so retaining it alone would not produce a joint success. The crossing tests initial matching only. They make no claim that changing a map during scoring would make a design usable.

## Which cutting defects persist?

[Post-solve audit](../reports/feedback_cut_trace.csv). Identical keys require the same design, panel, check and vertex or edge where recorded. Intersection flags identify the panel, without distinguishing locations or numbers of crossings. Defect counts denote distinct keys. Check categories can overlap within a design.

| Layout | Correction | Failed designs | Affected panels | Defect keys | Removed / new keys vs original |
|---|---|---:|---:|---:|---:|
| Autonomous | None | 25 | 54 | 78 | — |
| Autonomous | Local | 26 | 50 | 69 | 16 / 7 |
| Autonomous | Neighbor | 25 | 47 | 66 | 15 / 3 |
| Supplied | None | 25 | 50 | 66 | — |
| Supplied | Local | 25 | 50 | 71 | 3 / 8 |
| Supplied | Neighbor | 25 | 49 | 67 | 7 / 8 |

On autonomous designs Neighbor reduced the number failing for sharp corners from 20 to 17 and for self-intersections from 17 to 15. Three still failed for clockwise orientation. Every one of the original 25 failed at least one cut check. Local also kept all 25 failures and added one.

Under supplied plans the original 66 defects comprise 37 sharp corners, 25 panel intersection flags and four clockwise panels. The 14 failing serialized references have 78 sharp corners, no intersections and no orientation failures. Only eight of the generated defects share the same check and address with a reference defect. This makes self-intersection a particularly clear target for a geometry intervention. The current trained corrections keep the predicted curve family and controls fixed. A discriminating next experiment would cross predicted and intended control parameters with predicted and intended vertices on the supplied sewing plans. This could separate an outline that already crosses as a polygon from one that crosses only when curved. The independent assignment and the 3 mm requirements must remain in the comparison.
