# Does the leg pass through the opening before loading?

This is an assembly diagnostic on the three [gain layouts](gain-assembly.md).
An exploratory inspection of the archived reference trajectories found the
two low free rings outside the intended legs at frame 10. Sampling a single
representative of a virtually sewn node is ambiguous while gaps are open.
The measurement below instead traces each original free hem and explicitly
bridges the two outstanding seam gaps. It tests a specific failure mechanism,
not garment quality on a random sample.

## Fixed intervention

Use exactly the prior 25 mm triangles, rest lengths, placements, procedural
body and 240-frame cotton CPU Warp configuration. Compare the archived
control to a temporary guide during the 400 substeps before gravity. Select
joins spanning front to back (every point pair straddles z=0), with both
ends below 800 mm and all horizontal coordinates within 100 mm of the
sagittal plane at initialization. Require two joins, one per side, using
the sign of the mean horizontal position. Move their x coordinates linearly
from their individual starts to ±8 mm over 200 substeps, then hold x until
frame 39 inclusive. A vertex shared across the two joins goes to zero.
Do not constrain y or z or any coordinate from frame 40. The guide overrides
the contact update, so test penetration separately. No rest length changes,
pins under gravity, reference garment measurements, or seam labels as input.
This assumes paired trouser legs, the stated axes, scale and mannequin.

## Readout and decision

For each of the two free boundary loops with mean initial height below
700 mm, use its initial side and the vertical axis at x=±100, z=0 in mm.
Trace material edges and close the two missing connections with straight
segments between the actual seam endpoints. Report absolute projected
winding one around the intended axis and zero around the other, with all
points between 90 and 900 mm high and no axis crossing on a projected
segment. Report the maximum artificial bridge length. Count a closed
threaded hem only when the above tests pass and both gaps are at most 3 mm.
The axis is a probe inside the capsule leg over that interval. This is
neither a body-surface test nor proof of an intersection-free trajectory.
Use saved frames 0, 10, 40, 60 and 239, plus the initial positions.
Report nonadjacent triangle intersections, vertices inside the analytic
body, maximum seam gap, highest vertex and static status separately.

Pilot reference layout 1, then run all three references once. Reuse the
pilot. If at least two more hems meet the closed threading check at frame
60 than in the original runs, repeat unchanged on Post, Separate and Edit
on these same layouts. Otherwise inspect the transition at release before
applying the guide to predictions. Retain all failed checks. The intervention
would need to preserve both hems through frame 239 with no inside vertex,
no nonlocal intersections, all gaps at most 3 mm and convergence for a clean
terminal result. No change to any primary 2D evaluation.
