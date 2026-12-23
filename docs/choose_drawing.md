# S108. Can the generated sewing requests help select a drawing?

The [original comparison](verification-paths-results.md) gives a known union of 91 verified designs for Geometry with Procedure and Program with Emitted. Only 61 verify under both. This retrospective experiment uses the **same two** archived 8B outputs for every selector, including rejections. Do not use targets, grade files, reference placements or S106 maps to choose. Keep the endpoints and instructions of each existing policy, including solver failures. No tuning or new 8B calls. This tests selection at a two-generation budget. It is separate from [S107](pose-prior.md) and never uses those changes.

## Selection

A fixed choice always takes Geometry or always takes Program. Each active selector first prefers an available solved candidate over a failed one. If both fail or tie, take Geometry. The following policies rank the two solved options using only information they had at execution.

* Equal uses equality projections of both drawings.
* Lookup uses Procedure projections of both drawings.
* Mixed uses Procedure on Geometry and Emitted on Program.

For each policy choose lexicographically by fewer remaining own violations above 3 mm as a fraction of requests, then lower mean excess over 3 mm on the raw drawing, then lower maximum per-vertex L1 movement. This gives an executable rule first and favors naturally compatible drawings when both succeed. A self-consistent program can still be wrong. Keep the same rule across policies. These three selectors require two solves to choose. Crossing with a different execution policy may require one further solve.

The [S106](panel-pose-results.md) result also suggests a secondary signal for panels at different locations with similar outlines. For each pair compute D, the distance in mm between predicted 3D centers scaled by .1 plus ten times the Euclidean distance between predicted normals. Divide D by D plus centered shape Chamfer plus 3 mm. Use the maximum across pairs, with zero for single panels. Prefer lower values. The Pose selector requires just parseable geometry. The MixedPose selector breaks ties in the first criterion of Mixed with this risk before considering initial excess and movement. This score can favor simpler drawings. Report the panel count. It uses the predicted raw contours only.

## Evaluation

Seal all choices for eight inputs and then all 500 before joining to the original independent grades. Cross each selector with both Lookup and Mixed execution. This separates the effect of choosing a drawing from that of changing the instructions. Both pools pay the cost of both independent decodes. Rejects are failures with zero fidelity. Reproduce the original verification counts and union. Count complete, T2, Strict, Verified, Joint, IoU and F1 on all designs and the 111 unfamiliar contours. Report paired changes and 95% bootstrap intervals on all images and count winners on the 30 original discordances. A union is a diagnostic ceiling.

Primary contrast is Mixed versus Lookup selection, both with Mixed execution. Compare Mixed also to Equal and the two constant choices. Continue this selector only for at least five more verified designs than the better fixed choice, a positive margin over both Lookup and Equal selection on the same Mixed execution and no more than .001 average IoU or F1 loss relative to either constant choice. Report all results regardless. The known aggregates, repeated development analyses and fixed pool preclude confirmatory significance claims.
