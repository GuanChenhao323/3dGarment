# Correspondence separates command gains from seam damage

[Protocol](sewn-address-failures.md) · [Initial maps](../reports/slotloss_maps.csv) · [Address transitions](../reports/slotloss_levels.csv)

Recomputed both instruction streams and every lookup level on the [same drawings](sewn-address-drawings-results.md). We recovered the original per-design directed and numerical grades. Entries below compare Named → Ordinal. Newly damaged seams are initially passing matched seams that failed after projection. Correspondence is frozen before projection.

| Initial map | Designs | Correct commands | Newly damaged seams | Cutting failures | Joint successes |
|---|---:|---:|---:|---:|---:|
| Geometry complete | 141 | 1,803 → 1,813 | 35 → 35 | 0 → 0 | 63 → 66 |
| Geometry incomplete | 333 | 4,870 → 4,716 | 33 → 170 | 28 → 36 | 0 → 0 |
| Program complete | 126 | 1,575 → 1,583 | 22 → 22 | 2 → 2 | 58 → 62 |
| Program incomplete | 342 | 5,029 → 4,904 | 37 → 134 | 28 → 40 | 0 → 0 |

Another 26 and 32 designs were rejected. Of 2,274 changed instructions on incomplete Geometry drawings, 1,450 lacked a matched reference. They cannot be scored as individual recovered commands. They can still move neighboring edges in the coupled solve. A complete match is required by the joint endpoint itself. The concentration of extra damage on incomplete designs is an empirical result.

The largest net loss on Geometry is the transition from a size-specific Named hit to an Ordinal word fallback (two gains, 97 losses), then to an Ordinal key without sizes (three gains, 66 losses). After removing free edges, a binary occupancy word consists entirely of ones. It encodes degree while losing gap positions. Across all previous levels, commands with the most specific Ordinal key gained 44 and lost 26. Program had the same sign there (33 gains, 20 losses). These are local before/after counts. They do not assign blame for neighboring seam damage.

Register a [single whole-drawing fallback](sewn-address-backoff.md) using only observable training support. No access to initial reference completeness at prediction time.

Run `experiments/structure/audit_sewn_drawings.py VAL ADDRESS_ROOT ROOT PAIRED REFERENCES` first with `--first`, then without, then with `--published` to check the aggregate tables. Revision 15420d19, receipt cf8d5b88.
