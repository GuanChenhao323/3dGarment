# Panel choice accounts for the 32 lost matches

[Plan](timing-assignment.md) · [Costs](../reports/timing_assignment.csv) · [Transitions](../reports/timing_assignment_pairs.csv) · [Implementation](../experiments/structure/timing_assignment.py)

In [independent rematching](timing-rematch-results.md), 32 of the 57 fixed-map gains under Full failed initial correspondence. Using the original legal correspondence for **panels only**, the ordinary geometric edge matcher recovered all 939 stitches across all 32. With unrestricted panel assignment it matched 674 of 939. This substitution uses a reference alignment. It does not improve any independent result.

| Group | Initial drawing | Complete | Panel only | Edge only | Both | Tied | Complete with supplied panel pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| All 177 | Late | 118 | 55 | 1 | 3 | 0 | 174 |
| All 177 | Full | 121 | 51 | 1 | 2 | 2 | 174 |
| 57 gains | Late | 25 | 31 | 1 | 0 | 0 | 57 |
| 57 gains | Full | 25 | 30 | 0 | 0 | 2 | 57 |
| 32 lost under Full | Late | 4 | 27 | 1 | 0 | 0 | 32 |
| 32 lost under Full | Full | 0 | 30 | 0 | 0 | 2 | 32 |

For 30 of these 32 the minimum summed panel Chamfer cost had to increase to preserve the panel multigraph. Eight increases exceeded 2 mm. On the cheapest compatible panel assignments none of the 32 required extra edge cost. Two admitted zero excess on both tests. The relaxation omits orientation and cyclic order. No search reached the enumeration limit. These costs measure disagreement between assignments. They do not measure how far a vertex must move.

In all 177 cases the supplied panel pairs yielded 3,922 of 3,927 correct matches under each initial drawing. These are aggregate totals. On the 57 gains, both initial drawings had 25 complete assignments but four designs were unique to each. Under Full, 26 of the 32 misses retained a panel-only conflict seen under Late and four acquired it despite a complete Late match.

**Decision.** Investigate how to preserve the shape differences between panels that would change the connections if swapped. Keep independent geometric matching at evaluation. The original predicted model remains the control.

From commit c2ebea6e run `experiments/structure/timing_assignment.py ROOT PAIRED REFS` on the sealed studies. Append `--published` to verify every row and both aggregate tables. Full receipt `7213046529a637e17aa7c8eb40bc31430bb710328ee8671571f1d851d13090b1`.
