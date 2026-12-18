# Waist support and closure at junctions

[Fixed support comparison](waist-motion-control.md) · [trajectory summaries](../reports/skirtcontrol_frames.csv) · [final checks](../reports/skirtcontrol_final.csv)

## Support

We ran the same design with its reference, Original (10 mm), Direct (30 mm) and a 5% gather edit of Direct. Each row below covers four drawings and two avatars. Every run reached the 240-frame cap. Each count describes conditions of a single design.

| Vertical support | Waist retained at end | Entire garment below y=0 | Static criterion met | All checks pass |
|---|---:|---:|---:|---:|
| None | 0/8 | 8/8 | 0/8 | 0/8 |
| First 60 frames | 0/8 | 8/8 | 0/8 | 0/8 |
| Continuous | 8/8 | 0/8 | 5/8 | 0/8 |

The reference waist has 896.135 mm of unsewn rest boundary. [At the average initial height](../reports/skirtcontrol_bounds.csv), the mean avatar has a convex section perimeter of 857.663 mm. Wrapping the capsule inside its constant band would require at least 13.755% extension even with two 3 mm seam gaps. Body mismatch matters for that bound. Substitution of the mean avatar still allowed the unsupported reference to fall 12.324 m in the unbounded scene. After temporary support, all eight waists passed at frame 60. By frame 80 the highest point on each was below 609 mm. The support is a lower bound on height and supplies an external reaction throughout Held.

## Two separate failures under continuous support

The [regional inspection](../reports/skirtlocal_failures.csv) uses the panels on the upper opening as the waistband. All 280 nonadjacent intersecting triangle pairs at the last frame were between triangles of the lower skirt. Of these, 21 involved a single panel. These are counts of face pairs and can include multiple pairs at one contact. The final vertex penetration count was zero in all eight, and the four mesh-avatar runs also had zero cloth versus body triangle intersections at the last frame. The reference run with temporary support on the mesh avatar had 73 such hits at frame 40. A clean final contact count cannot establish a collision-free trajectory.

The peak gap was always between band and skirt (5.802–10.769 mm). Exactly four interface pairs per run exceeded 3 mm. The [correspondence check](../reports/skirtjunction_samples.csv) found all four in the XPBD sewing constraint array. These are the four endpoints of the interface stitches, representing two material junctions involving more than two vertex copies. None is a vertex of the fixture. Every other interface pair was within 0.021 mm. The diagnostics distinguish the stitch residual from intersections elsewhere.

## Follow-up registered after localization

Test a mechanics intervention on the same eight Held cells. Keep the pose, meshes, material, collision model, steps, support and ordinary pair constraints unchanged. After 600 substeps, project the copies of each sewn material point with more than two vertices to their mass-weighted centroid after contact at every substep. Abort if any group includes a pinned or supported point. Record the largest single correction. The active constraints guarantee closure at those points, so their final gap alone cannot establish improvement. Check for a maximum gap of at most 3 mm over **all** seams. Separately count static detection, nonlocal intersections, interior vertices and body hits, absolute strain and clean garments against the original support run. Pilot the reference on the mean avatar, then run all eight with this same rule. Even a clean run under continuous support cannot show unassisted fit. If intersections persist, treat this as a numerical failure diagnostic only and return to independent 2D and conversion performance.
