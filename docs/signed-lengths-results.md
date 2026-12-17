# At correct contour structure the operation type and amount both matter

We followed the [signed correspondence protocol](signed-lengths.md) on 500 development designs and kept the original independent scores. On 177 the generated contour graph matched exactly. For 49 of these, none of eight construction schedules produced a complete geometric correspondence. This subgroup was selected on failure. We gave the diagnostic an exact structural correspondence, preserving all boundary edges, cyclic order, stitch pairs and flips. No reference information entered the stored predictions.

## What happened to the 49 misses?

| Construction | Escapes endpoint exclusion | Directed lengths before projection | Directed lengths at end | Correct types | Also directions | Also amounts | Program and final lengths on one map | Also clean and self-compliant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Free with Typed labels, no projection | 11 | 0 | 0 | 28 | 27 | 9 | 0 | 0 |
| EqualStart | 9 | 7 | 9 | 28 | 27 | 9 | 9 | 8 |
| Early | 19 | 9 | 9 | 28 | 27 | 9 | 9 | 8 |
| Mode | 11 | 8 | 8 | 22 | 21 | 8 | 8 | 8 |

Each column requires the property on every relevant seam of at least one whole correspondence. The [tables](../reports/signed_lengths.csv) also report the stricter counts requiring the property for every map. A family-specific reachability check is vacuously true when the garment lacks that family. Escaping exclusion is necessary and insufficient for a feasible solve. It allows each edge to rotate while retaining its ratio of arc length to chord and relaxes vertex sharing. The 10 mm radius starts at each method's own initial drawing.

Early gained ten endpoint passes against Free and lost two. Against EqualStart it gained ten without loss. Yet both projected arms met the joint length and program condition on the same nine cases. All nine passed that condition on every signed map. In Early, 43 drawings complied with their own requests. Just nine met the directed reference lengths. Eight of the nine also passed the cutting and self-compliance checks. Zero passed independent verification on these 49. An exact structural map bypasses the original correspondence failure and cannot be used to claim extra successes.

The [first failure](../reports/signed_decision.csv) was operation family on 21 cases, direction on one more and numerical amount on 18 more. Counts describe whole designs. Several problems can coexist. No further design was lost at the step requiring final lengths on the same map as all correct instructions. The largest drop motivates checking which missing operation types are available in the frozen training dictionary.

## Check against all exact structures

On all 177, Early permitted a simultaneous map for 70 designs versus 69 for EqualStart and 65 for Mode. Requiring cutting and self-compliance left 67, 66 and 63. The official joint counts on that subset were 59, 58 and 55, respectively. The geometric and structural matchers have different admissible correspondences. Subtracting their totals would not measure individual recoveries. Early had 64 independently verified drawings versus 76 for EqualStart. The endpoint improvement on the selected failures does not establish an overall benefit.

[Paired changes](../reports/signed_pairs.csv) · [Initial dimensions](contour-dimensions-results.md) · [Independent drawing study](typed-construction-results.md)

## Replay

Use the [private paths](typed-links-results.md#replay) and the sealed contour dimensions and typed construction archives. This reads the stored solutions and runs no new optimizer.

```bash
twice scripts/signed_lengths.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/signed_lengths.py "$star" "$paired" "$refs" --published
```
