# Missing outlines after arbitrary resegmentation

[Protocol](outline-width.md) · [Curve calculation](../experiments/structure/outline_width.py) · [Paired analysis](../experiments/structure/audit_outline_width.py) · [Exclusions](../reports/outline_width.csv) · [Intersections](../reports/outline_width_pairs.csv)

## What can the drafts supply?

For 24 of 42 unfamiliar sewing graphs both 8B generators returned a drawing and both gave the wrong panel count. For every one of those 24 designs, at least one target panel has **no** boundary within 10 mm among the panels from either draft, even allowing arbitrary rotation, translation, reflection and repeated use. After allowing a separate uniform scale for every copy, 23 of the 24 designs remain excluded. These are lower bounds on the number of impossible designs under the stated distance. We use the symmetric Hausdorff distance between boundaries in pattern space. We keep the original curves while permitting arbitrary changes to segmentation and sewing. A design-level exclusion needs just one missing outline.

The [discrete profile audit](occupancy-distance-results.md) first identified drawings with an incorrect panel count and at least one reference panel whose edge count was absent from that draft. We now restrict the exclusion test to those reference panels within each such design. The two populations below overlap. Counts indicate designs with at least one excluded target of missing size.

| Tolerance | Geometry, 24 | Program, 26 | Geometry with scaling | Program with scaling |
|---|---:|---:|---:|---:|
| 3 mm | 24 | 26 | 24 | 26 |
| 10 mm | 23 | 23 | 17 | 15 |
| 20 mm | 19 | 18 | 7 | 6 |

At 10 mm the two arms lack suitable sources for at least 79 of 90 and 86 of 101 individual missing-size panels, respectively. Scaling leaves at least 30 and 49 unmatched. The majority result with scaling is sensitive to the chosen tolerance. At 20 mm it no longer holds. These thresholds measure geometric proximity. The study imposes no endpoint-motion budget or seam tolerance on the matches.

Across all 500 designs, Geometry had 26 rejected generations. At least 457 of the remaining 474 had some unsupported target at 10 mm without scaling. Program had 32 rejections and at least 451 of 468 with an exclusion. With scaling at least 372 and 370 remained excluded. These results apply to the generated initial outlines. They do not imply that a different model could not generate a compatible panel, that the target is the only valid construction, or that a particular seam instruction caused the failure.

## Why sorting widths gives a valid rejection

The width of a boundary in unit direction $u$ is the range of its dot products with $u$. A Hausdorff error of $h$ changes either extreme by at most $h$ and hence the width by at most $2h$. The width is also the maximum dot product over pairwise point differences, so changing the angle by $a$ radians changes it by at most $D|a|$, with $D$ an upper bound on diameter. Round a rotation to the closest sampled half degree. Its error is at most $\pi/720$. Rotation by a grid step or reflection merely permutes the directions modulo a half turn. Sorting both lists preserves any componentwise uniform error bound under that permutation.

For each edge, the maximum linear interpolation error on $k$ equal parameter intervals is bounded by $M/(8k^2)$ for a bound $M$ on the norm of its second derivative. We take the maximum norm of the derivative control points for a Bézier and radius times squared sweep for an arc. Thus the sampled width is a lower bound and adding twice the interpolation tolerance gives an upper bound. The diameter bound is the diagonal of the sample box plus twice that tolerance. Floating point computations include a guard of $10^{-5}$ mm on each width. Unit tests include split Béziers, an arc and a cubic loop.

For source and target sorted width intervals $[s_-,s_+]$ and $[t_-,t_+]$ padded for angular error, an admissible positive scale $r$ requires $r s_+ \ge t_- - 2h$ and $r s_- \le t_+ + 2h$. We intersect the scale intervals across the full list and separately apply the necessary conditions obtained by rounding either orientation. Rigid matching requires that the intersection contain one. A nonempty intersection is inconclusive. For example, a rectangle and an otherwise identical outline with a deep inward notch have the same widths.

## Decision and reproduction

Both arms exceed the registered 10 mm exclusion threshold even with independent scales. We moved to [continuous shape generation](operation-contours.md). Use the same private inputs and single-thread environment as the [occupancy study](occupancy-distance-results.md#reproduction). The original S402 and S400 receipts are checked before the first eight designs and the full population. Run the following from the repository root.

```bash
for phase in "" "--published" "--full"; do
  python -B -m experiments.structure.audit_outline_width "$ROOT" "$VAL" "$ADR" "$REFS" $phase
done
```

Run with `--full --published` to reproduce all 500 cases and compare the tables. Full receipt SHA-256 is `581f0f77c291d337376dba214a858530d02a6b266b5eed08ef09f56b16a56e78`.
