# What changed when we moved length allocation earlier?

The [registered check](order-allocation.md) replays the same operations on the same image-generated stitch graphs. Of 500 inputs, 301 admit a cyclic, partner and flip preserving correspondence after skipping free edges. Each outcome requires at least one such map unless marked "every". The other 199 contribute zero in the full cohort. The comparison is descriptive because the map search has access to reference structure and selects on each outcome. [All strata and paired changes](../reports/order_mechanism.csv).

| Policy | Escape endpoint exclusion, late → early | Newly escape / newly blocked | Pass all reference lengths, late → early | Gained / lost | Gains previously blocked | Pass on every map, early | Joint, late → early |
|---|---:|---:|---:|---:|---:|---:|---:|
| Interval | 164 → 190 | 36 / 10 | 100 → 122 | 24 / 2 | 10 | 119 | 89 → 107 |
| Separate | 164 → 190 | 38 / 12 | 109 → 144 | 35 / 0 | 17 | 143 | 59 → 68 |
| Ease count | 164 → 183 | 30 / 11 | 90 → 113 | 25 / 2 | 10 | 107 | 69 → 79 |
| Erase | 164 → 188 | 36 / 12 | 100 → 142 | 42 / 0 | 16 | 137 | 89 → 107 |

Late starts at Free. Early reallocates lengths before closure. Erase uses the late Interval result as its baseline and flattens only the early ease goals to equality. Each arm then has its own 10 mm projection budget. Joint requires one map for all reference lengths and all operations, plus compliant lengths under the generated program and clean cutting. No T2 or independent rematching enters these counts.

**Mechanism.** In Interval, only 10 of the 36 designs that escaped an earlier obstruction passed the final length check. Another 14 gains came from drawings already inside the relaxed bound. Releasing that obstruction therefore explains a minority of gains in the ordered cohort. In the 127 initially incomplete cases, six of seven gains came from blocked designs, but just six of 17 newly unblocked drawings passed. In the 29 order-compatible unseen cases, Interval went from two to four length passes and from one to three joint passes.

**Tradeoff.** Early Interval recovered all instructions on 111 cases, compared with 70 for Separate. It gained 43 joint passes and lost four against Separate, yet lost 22 geometry passes and gained none. Erase preserved all 107 Interval joint successes, with exactly 20 extra length passes. The two methods use identical instructions at final projection. The [next check](ease-loss.md) localizes the violations in those 20 cases. Keep the independent [development criteria](cone-allocation.md) unchanged.

## Reproduction

Use the same paths as the [neutral audit](neutral-correspondence-results.md) after sealing cone_draw. The audit validates each operation list, graph and earlier score before aggregation.

```bash
audit=(nice -n19 "$py" -B scripts/audit_order_allocation.py "$root" "$paired" "$refs")
"${audit[@]}" --first
"${audit[@]}"
"${audit[@]}" --published
```
