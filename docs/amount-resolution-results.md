# More than one number per sewing instruction

The first tested resolution that restored at least 12 of the 18 missing privileged cases was **15 candidate values per numeric seam**. At most four bits index these alternatives once the bundle and its ordered type vector are known. This is a local code size. It excludes the dictionary, the type and side choices, and the rest of the pattern.

[Protocol](amount-resolution.md) · [Catalog and checker](../scripts/amount_resolution.py) · [Counts](../reports/amount_resolution.csv)

| Maximum candidate count | All requests recovered with frozen Typed labels / 500 | With oracle vector selection / 500 | Restored among 18 with frozen labels | Restored among 18 with oracle vectors |
|---|---:|---:|---:|---:|
| 1 | 94 | 102 | 0 | 0 |
| 3 | 105 | 114 | 6 | 7 |
| 7 | 108 | 123 | 7 | 11 |
| 15 | 114 | 131 | 9 | 13 |
| 31 | 122 | 144 | 10 | 14 |
| All observed plus median | 135 | 162 | 12 | 16 |

Each numeric entry starts at the original median log amount. Add training order statistics using the left inverse empirical distribution at successive odd dyadic quantiles, then apply the original conversion and bounds. Every opening can choose its own amount within the selected vector. The most accurate candidate for a known reference is the nearest emitted number because the independent request test scales its absolute error by a positive constant. The full vector still has to use mutually compatible types and sides. Replay the resulting instructions through the original checker. Depth zero reproduces the [original capacity](program-capacity-results.md).

Both columns **use reference answers to choose numbers**. A restored request set need not produce a verified garment after solving. Of the 100 privileged successes, 85 had an attainable program with frozen labels at depth three, up from 76. Even all observed values plus the median leave two of the 100 unavailable with oracle vectors. Next compare a learned selector with the original median on the same drawings, keeping all type and direction predictions fixed and checking both execution and fidelity. No development score here changes the reserved evaluation.

## Replay

Use the [original private environment](typed-links-results.md#replay) after [the capacity experiment](program-capacity-results.md#replay). The first command reads only the processed training records and the development archives. The second checks the saved table.

```bash
twice scripts/amount_resolution.py "$f/data" "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/amount_resolution.py "$f/data" "$star" "$paired" "$refs" --published
```
