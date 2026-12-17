# Missing correspondences on unclosed Free drawings

The [diagnostic](neutral-correspondence.md) uses the original 500 image-conditioned designs. All counts below concern the neutral branch. Its independent results remain unchanged. This extends the [geometry cost audit](edge-assignment-results.md) to a different set of initial coordinates and tests whether favorable structural correspondences can resolve the remaining failures.

## First obstruction

| Outcome, in order | All | Unseen contours |
|---|---:|---:|
| Different panel count | 91 | 38 |
| Same panel count, different stitch count | 84 | 32 |
| Both counts agree, different panel degrees | 9 | 4 |
| Degrees agree, incompatible pair multiplicities | 0 | 0 |
| Complete correspondence would raise panel cost | 106 | 27 |
| At the best panel cost it would raise edge cost | 28 | 3 |
| A tied geometric assignment suffices | 1 | 1 |
| Complete initial correspondence | 181 | 6 |

No search reached the enumeration cap. The cost tests allow reassignment of edges irrespective of order. They quantify disagreement with geometric matching, without identifying which assignment is physically correct. [Partition across all strata](../reports/ordered_groups.csv).

## Can changing the correspondence rescue the output?

Among the 319 incomplete cases, 127 admit an exact cyclic correspondence after dropping free edges while preserving every partner and flip. In 107 the stitched addresses are unique. In 59 even the boundaries including all free edges agree up to cyclic relabeling. The latter two groups overlap.

For each connected component we enumerate canonical traversals, preserving the order of successive sewn edges and the stitch involution. To decide existence, match repeated components with a bipartite assignment, allowing a component pair only when at least one local traversal passes. For necessity every local traversal must pass because each pairing of components of the same type extends to a full bijection. We evaluate geometry and instruction recovery on the same traversal.

| Method on 127 initially incomplete cases | Reference geometry on some map | On every map | All instructions on some map | Joint on some map | Joint on every map |
|---|---:|---:|---:|---:|---:|
| Interval | 19 | 18 | 21 | 14 | 14 |
| Separate | 20 | 20 | 12 | 7 | 7 |
| Ease count | 17 | 16 | 14 | 10 | 10 |

Geometry here checks the directed 3 mm residual of every reference instruction. Joint includes geometry, instruction recovery, self-compliance and cutting. These diagnostic columns use reference structure and omit T2 and rematching. None counts as a new independent success. Of 181 complete original assignments, 174 designs also admitted a cyclic map and 171 of those original assignments respected one. The two tests therefore build different sets even on the same designs.

A follow-up using [the individual motion bounds](neutral-radius-results.md) found only 37 of the 127 with any map that escapes the endpoint exclusion at 10 mm. Retaining fixed directions and curve support reduces this to 36. Even within the 59 exact cases only 11 escaped endpoint exclusion. A bound that fails to exclude a design does not guarantee a feasible joint solution. On the 27 order-compatible incomplete unseen designs, just three escaped the endpoint test. [Outcomes](../reports/ordered_outcomes.csv).

**Decision.** Keep the geometric evaluator. Geometry would still fail on at least 108 of these 127 Interval drawings after the most favorable reassignment. Test whether moving allocation earlier reduces the length obstruction with the structural support held fixed.

## Reproduction

Use the sealed [neutral study](neutral-joint-results.md) and its three paths. The follow-up includes the endpoint columns. The original and extended runs agree on all previous columns of the 99 aggregate rows.

```bash
audit=(nice -n19 "$py" -B scripts/audit_neutral_order.py "$root" "$paired" "$refs")
"${audit[@]}" --first
"${audit[@]}"
"${audit[@]}" --published
```
