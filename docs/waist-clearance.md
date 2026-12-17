# Testing waist clearance and vertical support after inseam routing

On the [three selected layouts](leg-routing.md), the temporary guide
improved closed threading on reference garments at frame 60 from 0/6 to
4/6 hems. All three guided references ultimately fell. This second
diagnostic concerns only the first two, which have free waistbands.
Layout 3 has an attached bodice and no such opening.

## Why the avatar matters

With the procedural torso the two vertical cylinders of radius 125 mm
centered 120 mm apart are present throughout y=960–1350 mm. A closed
waist loop staying in this band and enclosing both cylinders without
penetration must project to a path at least as long as their convex hull
perimeter, 250π + 240 ≈ 1025.4 mm. Projection cannot increase length.
Each virtual seam bridge can contribute at most 3 mm under the gap
criterion. For this bound the bridges must also stay outside the cylinders.
Check the free edge paths form one cycle via direct stitches, count bridges,
and subtract the full bridge allowance before bounding mean tensile strain
(total material extension divided by rest perimeter). A negative bound
does not imply a feasible drape. This is conditional on retaining the
waist at this level, not a lower bound on arbitrary trajectories.

The reference waist loops measured about 843 and 844 mm at rest.
For comparison, intersect the GarmentCode mean_all OBJ with the original
horizontal waist planes. Use the convex hull perimeter of the central
section, excluding arms beyond |x|=250 mm. This is a planar comparison
only. We have not established that this is the individual source avatar.
[ChatGarment](https://openaccess.thecvf.com/content/CVPR2025/papers/Bian_ChatGarment_Garment_Estimation_Generation_and_Editing_via_Large_Language_Models_CVPR_2025_paper.pdf)
attaches upper trouser and skirt edges to body vertices. We isolate just
vertical support in our own solver.

## Frozen comparison

Keep the inseam guide in every cell and retain the existing unsupported
capsule runs. Cross procedural and mean bodies with no support or sustained
support. Support is a unilateral lower bound on each free waist vertex's
y coordinate at its metadata start from the very first substep through
frame 239. There is no waist constraint on x or z. This is an external
fixture. The 400-substep inseam guide still releases in all cells.
Aim to separate falling from convergence and shape errors. Do not pool
assisted with unsupported results. Run layout 1, then both, reusing it.

Measure both bodies using common interior lines (x=±115, z=−30 mm),
checking clearance at 1 mm intervals on y=90–900. The former capsule
lines pass outside the mean lower leg. Keep actual bridge distances in
physical units. Report counts at frames 40, 60 and 239, including interior
vertices by analytic distance or libigl signed distance independently
of the solver grid, 95th percentile absolute edge strain, and waist range.
A clean terminal state requires static, closed threading on both legs, no
inside vertices, zero nonadjacent intersecting pairs and ≤3 mm maximum gap.
If the mean body gives a clean terminal state, repeat that condition for
the same layout's three generated arms. Otherwise localize the remaining
failure before drawing any conclusion on garment generation.
