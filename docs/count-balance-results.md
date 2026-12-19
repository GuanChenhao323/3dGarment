# More weight on uncommon garment counts did not recover novel graphs

[Training protocol](count-balance.md) · [Secondary exposure analysis](count-balance-exposure.md) · [Counts](../reports/countbal_scores.csv) · [Paired changes](../reports/countbal_effects.csv) · [Exposure](../reports/countfreq_scores.csv)

**Stop at seed 1212.** For the 42 unfamiliar graphs, Typed recovered both counts on six designs in either training condition, with three gains and three losses. It gained two graphs and lost three. The difference of −2.38 percentage points had a paired 95% image bootstrap interval of −11.90 to +7.14 points. Even among the new predictions with both totals right, two of six still had the wrong multigraph. Ordered structure and flip were correct on four designs in each condition. Neither recovered all operations on any of the 42 under one ordered correspondence. All arms produced 500 valid plans. This comparison ends before coordinate generation or projection.

| Designs | Model | Both counts | Panel graph | Order and flip | Signed contour | All ordered requests |
|---|---|---:|---:|---:|---:|---:|
| 500 | Typed | 319 → 327 | 308 → 313 | 296 → 304 | 180 → 179 | 113 → 112 |
| 500 | Marginal | 336 → 328 | 325 → 317 | 308 → 305 | 179 → 175 | 107 → 109 |
| 500 | Shuffled | 324 → 330 | 314 → 317 | 303 → 305 | 180 → 182 | 98 → 100 |
| 111 | Typed | 34 → 32 | 29 → 26 | 24 → 22 | 5 → 3 | 2 → 1 |
| 42 | Typed | 6 → 6 | 5 → 4 | 4 → 4 | 3 → 2 | 0 → 0 |
| 42 | Marginal | 9 → 6 | 8 → 5 | 7 → 4 | 3 → 3 | 0 → 0 |
| 42 | Shuffled | 7 → 8 | 6 → 6 | 5 → 5 | 2 → 3 | 0 → 0 |

Entries show unweighted → weighted training. Marginal uses the training mode for the selected structure. The 111 and 42 are nested development subsets. On 500, the five-graph increase for Typed came from 27 gains and 22 losses, with a paired image interval of −1.80 to +3.80 points. Both weighted controls attained more graph matches than weighted Typed. There is no evidence here of a structural benefit from operation supervision.

## Where did the gains come from?

Training covered 545 distinct pairs of panel count and stitch count. Of these, 143 occurred once and the largest appeared 655 times. Weights ranged from 0.235 to 6.025. We computed the same totals independently by counting panel ends and stitch openings in the 10,000 action streams, recovering the original training digest. On the 500, weighted Typed emitted count pairs from the upweighted group 141 times compared to 131 originally. Splitting instead by **target** frequency shows the limits of this shift.

| Target group | Designs | Typed, both totals | Typed, correct graph | Of these designs in 42 | Correct graph in 42 |
|---|---:|---:|---:|---:|---:|
| Absent pair | 5 | 0 → 0 | 0 → 0 | 5 | 0 → 0 |
| Higher weight | 146 | 56 → 57 | 49 → 48 | 30 | 4 → 2 |
| Lower weight | 349 | 263 → 270 | 259 → 265 | 7 | 1 → 2 |

The increase on common targets accounts for the overall net improvement. Only five of the 42 designs had a **count pair** absent from training. The other 37 had counts already observed together. Giving their group more weight cannot by itself indicate which specific pieces and seams belong to an image. Avoid further exponent selection on this development set.

## Verification

The unit-weight pilot recovered all parameters and both epoch losses exactly for all three original classifiers. The second pilot used weights computed on just those 128 designs. The full run retained the original order, optimizer, 18 epochs and exact-cover solver. The primary evaluation matched all three prior score rows by design. The clustered bootstrap uses the same archived group identifiers as the prior comparison. Intervals are descriptive on a repeatedly studied split.

Use the [Typed paths and twice helper](typed-links-results.md#replay) with [interval predictions and grades](interval-drawings-results.md#reproduction) present. The exposure check uses the training receipt below.

```bash
twice scripts/train_count_balance.py "${d[@]}" "$paired" "$star"
twice scripts/plan_count_balance.py "${d[@]}" "$star"
twice scripts/grade_count_balance.py "$star" "$paired" "$refs"
twice scripts/measure_count_exposure.py "${d[1]}" "$star" "$paired" "$refs"
```

For an existing archive use a full invocation of generation with `--replay` and both analyses with `--published`. Pilot receipts begin 79927fa5, 319a10f6, 016f96e0 and 07037b98. Full receipts begin 76884a28, 208f468d, 520424cf and 7854ad92. The public tables omit training examples, per-design predictions and weights.
