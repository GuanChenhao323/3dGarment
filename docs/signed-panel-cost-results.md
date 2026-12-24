# When can an alternative correspondence explain both the drawing and the instructions?

[Plan](signed-panel-cost.md) · [Costs by restriction](../reports/signed_costs.csv) · [Limits](../reports/signed_limits.csv)

For each panel-blocked drawing, allow the reference to choose a complete mapping preserving the succession of sewn edges, stitch partners and orientation. Each restriction is optimized separately. The final two columns require one common map. The cost cap uses the increase in summed centroid-aligned panel Chamfer relative to the unconstrained assignment on the raw drawing.

| Fixed output | Panel-blocked | Signed map within 2 mm | All instructions, any cost | All residuals, any cost | Both, any cost | Both within 2 mm |
|---|---:|---:|---:|---:|---:|---:|
| Protected Program |40|19|10|7|6|1|
| Geometry Procedure |34|14|8|9|8|2|

The median excess for a signed map was 2.357 mm for Program and 2.547 mm for Geometry. One Geometry case admitted an equally cheap map, but none did when the two additional conditions were imposed. Even without a cost cap, 34 Program and 26 Geometry drawings could not jointly explain their declared requirements and final lengths. In this subset, six and eight cases met the two conditions separately, and each also had a joint map. This equality was observed after checking coherence.

Among initially complete controls, all 64 and 63 Joint outputs have simultaneous witnesses. Geometry has two additional witnesses in that group. A witness alone omits cutting, rematching and primary self-compliance. We retain the original success counts. The 2 mm cutoff is a sensitivity parameter on summed assignment cost and has no physical interpretation as a sewing tolerance.

## Computation

Fix any source port in a connected component. Each candidate target port determines its entire image by following successor and partner links. Discard inconsistent maps. Keep the cheapest local map for each admissible component pair under each restriction. Solve the assignment across components, including isolated panels. Every admissible correspondence occurs in this construction and disjoint components have additive costs. We independently reproduced the unrestricted signed minima using canonical rooted transition tables. We replayed returned maps with the original operation scorer and nonlinear length checks. The [tests](../tests/test_signed_panel_cost.py) include two incompatible preferred maps and exhaustive permutation of a synthetic five-panel case.

Length agreement limits Program more tightly, while instruction recovery is slightly more restrictive on Geometry. We avoid changing the matcher and [test whether the original endpoint budget can accommodate the reference at all](signed-panel-reach.md). This checks a different intervention from altering panel correspondence on fixed final positions.

Replay with `python -B -m experiments.structure.signed_panel_cost "$val" "$addr" "$refs" "$star" --published`.
