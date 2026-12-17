# Can a cycle constraint catch incorrect seam direction?

In the [construction audit](contour-menu-results.md), eight reversal flags disagreed on three drawings among 94 simultaneous successes. Each passed the length and program checks. Test which of those errors are detectable without the reference. This is a post hoc diagnostic and does not change any endpoint.

## An executable necessary condition under a specified assumption

Model each panel as an oriented disk whose edges follow its cyclic order. A reversal flag of one identifies opposite directions on the two rings. For an orientable assembly, choose one binary sign x per panel. On a stitch i,j with flag f, require

    x_i XOR x_j = 1 XOR f.

Parallel joins require the same sign difference. A self-seam requires reversal. Equivalently every cycle has zero XOR of right-hand sides. A traversal can assign a root sign of zero per connected component, propagate it, and reject contradictory assignments. Satisfying the equations is insufficient for valid cuts, manifold vertices, correct semantics or a successful simulation. Changing every flag incident to one panel on non-loop joins can preserve feasibility. This makes whole-panel reversal mistakes potentially invisible. Related mesh tools also test consistency of face orientation, for example [CGAL polygon mesh processing](https://doc.cgal.org/6.1.1/Polygon_mesh_processing/group__PMP__orientation__grp.html). This experiment does not assume every dataset object satisfies the disk assembly model.

## Measurements

Use all 500 Joint plans. Both drawing alternatives have the same signed topology. Audit their cycle feasibility and the independent references separately. On the 183 complete assignments of the frozen vote, also on its 119 clean and 94 simultaneous successes, transport the reference flags by the independent seam addresses. Check whether the XOR difference is a consistent panel sign change. Report wrong designs and seams, flagged errors, missed errors and false alarms. Compare the existing 3D placement endpoint heuristic and the constant reversal control on these same assignments. Report missing placements. Generated controls receive no reference data.

For all three simultaneous successes with wrong flags, triangulate the actual chosen initial drawing at 25 mm target edge length with the same mesh routine used in transfer. Compare the generated constraints with a privileged variant changing only the incorrect reversal flags to their transported values. Count changed node pairings by seam, including endpoints, verifying identical rest coordinates and triangles. Do not claim a drape outcome from rest geometry. Keep mesh errors and any unsupported mapping in the denominator.

Pursue hard cycle constraints only if all references pass and the constraint detects at least one of the three failures. If the disagreements are feasible panel sign changes, inspect placement evidence before changing assignment or solver training. If the constant control fixes them, compare its harms throughout the 183 complete drawings. The map used for diagnostics remains privileged.
