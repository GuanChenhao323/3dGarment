# Close panel alternatives explain only some of the missed assignments

The [dimension study](contour-dimensions.md) examined the 177 Joint outputs with exact signed contour structure among 500 development designs. Of 49 that failed complete correspondence under all eight initial schedules, 45 were already blocked at panel assignment on the unclosed Free drawing. One was blocked at edge assignment. Three had a complete match on Free and lost it under every schedule. Free is a separate control.

## Competing assignments

The matcher centers panels, removing garment placement from this comparison. Among the 45 panel conflicts, enforcing signed structure cost at most 2 mm extra in summed centered Chamfer distance for 18 designs. Halving the boundary sampling interval from 2 to 1 mm changed none of the 45 threshold decisions. The median excess was 3.502 mm at the original spacing and 3.512 mm at finer spacing.

For each design we compared the target contours assigned to the same generated panel by the unrestricted and minimum-cost signed maps. We took the largest discrepancy across changed assignments. Only 12 designs had a maximum discrepancy within 2 mm. All 12 had a small assignment gap. At 1, 5 and 10 mm the counts were 6, 16 and 21. The median maximum difference was 11.391 mm. For the corresponding comparisons between displaced **predicted** outlines it was 15.727 mm, and no design stayed within 2 mm.

Even with an ordered reference correspondence, all 12 near-ambiguous designs failed the [endpoint relaxation](neutral-correspondence-results.md) at 10 mm. The bound preserves each predicted arc-to-chord ratio and relaxes vertex sharing. It also allows free edges to be ignored when aligning sewn boundaries. Only ten of the 45 conflicts escaped exclusion, and only eleven of the full 49. A change to the independent matcher would leave the length problem unresolved.

## Dimensions supplied by the target

The chosen signed map supplied scale factors. Panel and edge matching were recomputed freely on the transformed samples. These are diagnostic matches. This experiment neither reprojects the garment nor checks cutting or execution.

| Scaling | Complete / 177 | Gained | Lost | Complete / 49 | Recovered / 45 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Free | 118 | 0 | 0 | 3 | 0 |
| Common perimeter ratio | 122 | 6 | 2 | 4 | 2 |
| Rotated panel ratios | 109 | 5 | 14 | 4 | 2 |
| Per-panel perimeter | 129 | 14 | 3 | 7 | 6 |
| Per-panel width and height | 127 | 14 | 5 | 9 | 8 |

Both local changes improved aggregate matching. Neither reached ten recoveries in the difficult 45. We retain Free and examine seam lengths and program recovery under exact structural correspondences.

[Proximity](../reports/contour_ambiguity.csv) · [Assignments](../reports/dimension_matches.csv) · [Decision](../reports/dimension_decision.csv). Median distances in the report are in micrometres. When no assignment changes the recorded maximum is zero and the case is excluded from proximity counts.

## Replay

Use the [private paths and twice function](typed-links-results.md#replay) with the sealed [cross-generator comparison](cross-generator-results.md#replay) and [neutral audit](neutral-correspondence-results.md#reproduction).

```bash
twice scripts/contour_dimensions.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/contour_dimensions.py "$star" "$paired" "$refs" --published
```
