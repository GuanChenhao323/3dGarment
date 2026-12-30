# S366. Which gather choices survive panel matching and motion limits?

[Protocol](gather-motion-screen.md) · [Component assignments](../reports/gather_assignment.csv) · [Isolated motion](../reports/gather_motion.csv) · [Code](../experiments/structure/gather_motion_screen.py)

We used all 500 case identifiers, with two diagnostics on prespecified subsets of the same development images. References enter both diagnostics. The first concerns S363 Joint choices on 68 designs identified by S364. The second concerns the 23 Aligned interventions in S365. The subsets overlap on nineteen designs.

## Where geometric matching breaks the correspondence

For each candidate correspondence of connected components we required that the orders of sewn edges, their pairings and orientations, and all commands agree after choosing one menu index per variable gather bundle. We accepted a component pair only if one mapping passed **all** required tests. A complete one-to-one assignment of components had to exist. The first two restrictions fix the original Chamfer panel assignment, then also its edge assignment. The movement columns allow anonymous panel matching unless marked otherwise. The counts refer to whole designs.

| S364 gather cases | Signed | Keep panels | Also keep edges | Fixed shape | Flexible controls | Keep panels and fixed shape | Keep panels and flexible controls |
|---|---:|---:|---:|---:|---:|---:|---:|
| All |68|28|22|21|32|11|16|
| Complete geometric transfer |26|22|22|10|15|7|12|
| Incomplete geometric transfer |42|6|0|11|17|4|4|

Among the 42 missing geometric matches, 36 cannot keep all panel assignments even with unrestricted reassignment of sewn edges inside each panel. Of the remaining six, none can also keep all edge matches. Four survive with those panels and the flexible movement screen. In the separate group of 26 with complete transfer, four lack a witness retaining the panel assignment. Matching all stitches in the geometric metric alone does not require a simultaneous signed and numerically correct witness.

Panel assignment here uses centroid-aligned contours. The failure does not establish whether the generated contour is deficient, whether near-interchangeable panels confuse the metric, or whether a different legal representation better fits the design. We did not rescore any output with a favorable assignment.

## What cannot be executed within the budget?

For each seam we independently bounded the two edge lengths. With fixed shape we used the [fixed-direction scale interval](../scripts/minimum_seam_radius.py). The [flexible screen](../experiments/structure/projection_barriers.py) allows independent control motion, uses a lower chord bound and does not impose closure across neighboring edges. We evaluated the smallest possible residual over each pair of intervals, retaining candidates up to 3 mm plus 0.000001 mm numerical slack. Reference and issued instructions can use different points inside these intervals. A common menu index is required across all varying entries of the same bundle. These optimistic tests can exclude solutions within the specified motion models. Passing them does not prove executability.

| Corrected Aligned designs | Count | Center passes fixed screen | Any choice passes fixed | Center passes flexible screen | Any choice passes flexible |
|---|---:|---:|---:|---:|---:|
| Actual joint passes |5|5|5|5|5|
| Actual misses |18|1|1|7|7|

Of the eighteen misses, seventeen failed the fixed-shape screen. Six had a barrier on a frozen instruction and fifteen on the reference side of a variable gather, with overlap. Under flexible controls eleven still failed, four on frozen instructions and seven on reference gathers. No additional miss was excluded solely by the candidate menu after these checks. Reopening all variable gathers, including those that already passed at the training median, increased neither count.

The next geometry comparison should separate changes to panel identity from changes to achievable seam lengths. Reuse the same generated commands and evaluate each drawing under its own independent assignment and a common initial assignment. Keep original verification as the primary outcome. A gain confined to reassignment would not demonstrate better execution.

## Reproduction

Use the [S365 reproduction](gather-menu-transfer-results.md#reproduction) and its completed transfer archive.

```bash
stages gather_motion_screen "$star" "$paired" "$refs" "$data"
run gather_motion_screen "$star" "$paired" "$refs" "$data" --full --published
python -B -m pytest -p no:cacheprovider -q tests/test_gather_motion*.py tests/test_projection_barriers.py
```

The pilot receipt starts d449d1d8 and the complete receipt starts 6b7e4b41. The checks require the published signed witness for each of the 68 designs, verify the Center command against every transferred instruction in the changed group, and reject any movement screen that excludes a measured joint pass.
