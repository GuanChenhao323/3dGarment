# Can new seam orders be assembled from existing panel blocks?

Our [opening guidance study](generated-context.md) left a subset of 54 development images with nonmodal gathering and sewing orders absent from the training inventory. Neither Plain nor Open selected the right oriented graph on any of these. We test whether existing action sequences contain reusable fragments. This retrieval diagnostic samples observed blocks and cannot replace a generator that can propose an arbitrary boundary.

## Reference support

A fragment spans a contiguous run of complete panels. An opening stores one orientation flip. A closure removes the live seam at its specified rank from the end of the ordered list. At a join, the pending flips must agree in list order. This permits pointers in the second block to address ports from the first. No test at the cut guarantees that the shapes or seam lengths agree. During comparison we ignore the bit recording which side of a pair was stored first.

We compared the serialized target against all 10,000 training sequences. A dynamic program finds a minimum-block decomposition, retaining prefixes from the start of a source and suffixes through its end. A complete source is allowed as a prefix or suffix. Internal blocks can come from any panel range. Each witness is rebuilt and checked. We repeated the analysis after removing all free edges. The [support table](../reports/panel_splice_support.csv) calls these serializations exact and oriented. Here they fix the panel order and boundary origins, which the later graph comparison does not.

| Target representation on 54 designs | Whole training sequence | Two blocks | More blocks | No decomposition |
|---|---:|---:|---:|---:|
| All edge positions | 0 | 21 | 8 | 25 |
| Sewn positions only | 0 | 27 | 4 | 23 |

For the combined Plain and Open lists, a splice between two paths for the same image recovered zero missing sequences in either representation. These measurements use the reference to choose sources and cuts. They only describe search possibilities.

## Blind proposals

For each of the 500 validation images, sort training images by cosine similarity in the standardized and clipped Plain input space. Keep the 32 closest distinct action sequences under the comparison above. Enumerate ordered pairs of different sources by decreasing sum of similarities, then by training index. Within each pair, try interior cuts in source order. Retain distinct compatible joins that pass the action grammar, fit the 320-action limit and do not reproduce a training sequence under the normalized comparison. Stop after 64. Score a path by the mean log probability of all its actions including termination under the frozen Plain model. The spliced paths retain the original storage bits at inference.

This search uses extra computation and a library of training sequences. A new serialization can still encode a familiar cyclic sewing graph. The [independent comparison](../reports/panel_splice_topology.csv) uses the original cyclic graph metric. Exact requires all free positions, partners and flips. Any-of-eight and any-of-64 use the reference to check coverage. Only the first choice is available without a reference.

| Generator | First exact / 500 | Any exact among 8 / 500 | First oriented / 54 | Any oriented among 8 / 54 | Any exact among 8 / 54 |
|---|---:|---:|---:|---:|---:|
| Plain | 183 | 269 | 0 | 2 | 1 |
| Open | 154 | 243 | 0 | 1 | 0 |
| Nearest training sequences | 135 | 247 | 0 | 0 | 0 |
| Splices in source order | 2 | 15 | 0 | 1 | 0 |
| Splices ranked by Plain | 3 | 18 | 0 | 2 | 1 |

Among the 54, the ranked list adds one exact graph absent from both older lists. The full pool has the same single exact hit and three oriented hits. We have no autonomous recovery on these 54. Only four exact target serializations have both required fragments at a compatible interior cut in the [32 retrieved sources](../reports/panel_splice_access.csv). None survive in the first 64. The gap from 21 to four includes the stricter interior cut requirement. Across 500 images the pool contains exact graphs for 50 images, nine beyond both original lists. We retain Plain. Forcing every proposal to have an unseen serialization penalizes designs with a familiar representation.

## Does an exact graph lead to a verified pattern?

For each pool we used the reference to locate the highest scoring exact graph and applied the frozen [Separate predictor and Late closure](signed-feed.md). These are [privileged selections](../reports/panel_splice_geometry.csv). They tell us what happens after selecting a structurally correct candidate. In the following table, complete means that independent geometry matching recovers every reference join. For the last column we replaced the predicted gather instructions with reference roles and amounts before closure and projection, only where that transfer was complete. The number of eligible interventions equals the preceding complete count.

| Candidate pool | Exact available | Complete | Verified using predicted rules | Verified after substitution |
|---|---:|---:|---:|---:|
| Ranked first 8, all 500 | 18 | 5 | 3 | 5 |
| All 64, all 500 | 50 | 28 | 17 | 27 |
| All 64, 111 unseen | 4 | 1 | 1 | 1 |
| All 64, 93 unseen nonmodal | 3 | 0 | 0 | 0 |

We also [checked the initial assignment](../reports/panel_splice_matches.csv) on each of the 50 exact selections. The baseline matches panels by centroid-aligned Chamfer cost, then transfers seam labels independently. We compared it with a placement-aware assignment along the existing weighted Hungarian search path with at most 2 mm extra **summed** shape cost, and with a graph-constrained minimum cost panel assignment. The latter uses the answer graph. We kept the independent edge correspondence test even for that assignment.

Of the 22 incompletely matched drawings, 19 had panel assignments inconsistent with every graph isomorphism. Eight of the 22 admit an equally cheap graph-compatible assignment to numerical precision, and 13 admit one within 2 mm. The placement check made four complete. Using the minimum cost graph-compatible assignment made ten complete. The remaining discrepancies include edge alignment within panels. None of these diagnostic assignments changes the official counts.

The single novel-order exact graph had 34 joins. Independent matching recovered 16, placement recovered 26 and the graph-compatible assignment recovered 34. At least 14 panel assignments must change for consistency and the minimum extra summed shape cost was 212.396 mm. Its post-projection IoU was 0.457445. This example combines structural success with weak geometry. It cannot be resolved by breaking ties in the independent matching cost.

Our next search comparison should retain the original image paths while testing whether a bounded set of additional cuts can recover previously missed designs. Geometry training also needs to distinguish interchangeable panels from panels with different seam neighborhoods. Reference graph matching remains an analysis tool.

## Reproduction

Use the environment and shell variables in [signed feed](signed-feed.md#reproduction) after [generated context](generated-context.md#reproduction). Set J to a fresh directory in the personal server home. These commands use training archives and development images only. Keep every case file and training index on the server.

```bash
set -e
mkdir -p "$J"
for size in small full; do
  flag=()
  if test "$size" = small; then flag=(--first); fi
  "${py[@]}" scripts/audit_panel_splices.py "${args[1]}" "$PAIR" "$REF" "$B/guided" "$B/structure" "$J/$size" "${flag[@]}"
  "${py[@]}" scripts/predict_panel_splices.py "${args[@]:0:4}" "$J/blind" "${flag[@]}"
done
"${py[@]}" scripts/score_panel_splices.py "${args[1]}" "$PAIR" "$REF" "$J/blind" "$B/structure" "$J/score"
for flag in --first ""; do
  "${py[@]}" scripts/trace_panel_splices.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$J/blind" "$J/score" "$PAIR" "$REF" "$J/trace" $flag
done
"${py[@]}" scripts/audit_splice_matches.py "$PAIR" "$REF" "$J/trace" "$J/audit"
python -B -m pytest -q -p no:cacheprovider tests/test_panel_splices.py tests/test_panel_splice_tables.py
```
