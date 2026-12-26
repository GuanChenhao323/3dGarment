# S251. Motion limits on the 85 remaining Height failures

[Plan](height-motion.md) · [Code](../experiments/structure/height_motion.py) · [Design counts](../reports/height_motion_designs.csv) · [Stitch counts](../reports/height_motion_sites.csv) · [Decision](../reports/height_motion_gate.csv)

The [reference intervention](height-interventions-results.md) supplied all 189 complete assignments with their correct instructions. The other 311 designs lack the correspondence needed for this diagnostic. Even with the complete list, 85 of the 189 failed jointly. Of those 85, **78 were outside the hard 10 mm linear screen**. Within this geometric family a more accurate optimizer could address at most seven further failures. Two of those also involve cutting or matching.

## Where the linear model runs out of movement

For every complete assignment we replayed the original controller's final lengths and solved for the smallest common L1 movement radius on the original drawing. The linear model keeps stitched directions and normalized shapes, permits free straight edges to turn and enforces closure and the 3 mm residual threshold. It omits cutting and rematching. We only evaluated larger radii as numerical diagnostics. All experiments still use the original budget.

| Minimum radius in the linear model | ≤10 mm | (10, 15] | (15, 20] | (20, 30] | >30 mm |
|---|---:|---:|---:|---:|---:|
| All complete assignments | 111 | 18 | 10 | 24 | 26 |
| Unfamiliar contours | 0 | 1 | 1 | 4 | 1 |
| New graphs | 0 | 0 | 0 | 0 | 1 |

All 189 gave finite radii. The seven complete assignments on unfamiliar contours included only one new graph. Even with exact instructions, all seven exceeded 10 mm under the current degrees of freedom.

## Why were 78 excluded?

We used the [S45 tests](projection-barriers.md) in order. An isolated failure with free motion excludes independent endpoint and Bézier control movement within the same radius, preserving edge families and control counts. The line extrema are exact, Bézier bounds use convexity of the quadrature length, and circular arcs have no finite upper bound in this relaxation. Passing the test does not guarantee feasibility.

| First exclusion or failure | All | Unfamiliar | New graphs |
|---|---:|---:|---:|
| Isolated seam even with free motion | 38 | 5 | 1 |
| Isolated seam with directions fixed only | 23 | 2 | 0 |
| Single request under panel closure | 3 | 0 | 0 |
| Multiple requests in conflict | 14 | 0 | 0 |
| Residual despite a feasible linear screen | 5 | 0 | 0 |
| Cutting | 1 | 0 | 0 |
| Rematching | 1 | 0 | 0 |
| Passed jointly | 104 | 0 | 0 |

Among the 222 gathers with the right original type and donor but an incorrect amount, 120 remained outside tolerance after supplying the exact requests and solving. Sixty already failed the isolated fixed-direction test and 32 of those failed even with free motion. On the 2,581 equality requests already classified correctly, 126 residuals remained. Twenty-two of these were impossible even under free motion. Multiple excluded stitches can occur in one design.

**Decision.** The 38 free-motion exclusions fall below the threshold of 43 for prioritizing the initial drawing. The 40 cases excluded by direction or coupling constraints outnumber the seven failures inside the screen. Test additional geometric freedom with checks on actual lengths and on the cutting failures of the previous solution. The same comparison on an [earlier planner](turning-seams-results.md) recovered two joint passes by rotating chords, with one additional cutting failure. Simply repeating that rotation test would leave the question of normalized curve shape open.

## Replay

Using the [Height environment](height-study-replay.md) with the sealed [interventions](height-intervention-replay.md), run these commands for a new archive. For verification add `--published` to the final command.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_projection_barriers.py tests/test_height_motion.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_motion "$star"
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_motion "$star" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.height_motion "$star" --full
```

Revision `81e1a245`. The first eight and full receipts start with `efaf7e595715f03a` and `e3b5b8be3dc31f9f`. The server keeps continuous minimum radii, error positions, role categories and source links for every diagnosis.
