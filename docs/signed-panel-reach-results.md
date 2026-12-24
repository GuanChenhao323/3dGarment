# What can a correct declaration repair on these panels?

[Plan](signed-panel-reach.md) · [Counts](../reports/signed_reach.csv) · [Previous fixed-coordinate bound](signed-panel-cost-results.md)

The panel-blocked drawings have correct signed sewn order under some correspondence, but the geometric panel assignment prevents all such maps. Starting at the raw drawing, we allow each vertex 10 mm L1 motion, freeze arc endpoints and keep Bézier controls fixed. Each seam first gets independent access to its endpoints. If no signed map meets all relaxed constraints, no solution exists in this endpoint model. A positive screen does not guarantee one joint solution.

| Source and initial obstacle | Drawings | Survive 10 mm | Also recover all predicted rules | Generated lengths pass | Supplied lengths pass | Supplied pass and same map |
|---|---:|---:|---:|---:|---:|---:|
| Program, panel |40|8|6|7|7|0|
| Geometry, panel |34|13|8|9|11|0|
| Program, edge |16|11|8|8|11|0|
| Geometry, edge |14|9|4|5|9|0|
| Program, complete |126|95|64|76|94|92|
| Geometry, complete |141|106|68|78|104|102|

The fourth column requires a common feasible map for the predicted labels and the relaxed **reference** lengths. The final three columns compare actual coordinates on the cheapest surviving map, chosen without regard to the predicted labels. The columns can therefore use different correspondences. Supplied uses exact target commands, then independently rematches the resulting drawing. There were no solver exceptions.

**Decision.** Even allowing any signed correspondence and supplying exact instructions, 32/40 Program and 21/34 Geometry panel obstructions have at least one unavoidable length violation. Altering the original drawing is necessary for those outputs under the stated model. Among survivors the exact solver satisfied all directed lengths on seven and eleven outputs, yet no supplied output restored complete geometric assignment. The edge-only cases show a different bottleneck. Every interval survivor met the length test under supplied requests but none regained complete assignment. Improving the numerical solver alone cannot address either set of missing correspondences.

On the originally complete Program drawings the 64 simultaneous candidates equal the observed Joint count. [Check the fixed original assignments](fixed-program-bound.md) before interpreting this as saturation. The diagnostic never contributes extra successes to the 500-image evaluation.

Replay with `python -B -m experiments.structure.signed_panel_reach "$val" "$addr" "$refs" "$star" --published`.
